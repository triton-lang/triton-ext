// What the walk knows about a value: identity, coherence, pointer
// bookkeeping and the layout queries the handlers ask.
#include "AgpuEmitter.h"

#include "agpu/plan/BarrierPlan.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

namespace mlir::triton::applegpu::bridge {

namespace am = agpu::msl;

agpu::LaunchFacts launchFactsOf(Operation *scope) {
  agpu::LaunchFacts f;
  const auto isPointer = [](Value v) {
    return isa<triton::PointerType>(getElementTypeOrSelf(v.getType()));
  };
  scope->walk([&](Operation *op) {
    if (auto p = dyn_cast<triton::AtomicPollOp>(op)) {
      if (!p.getTimeout())
        f.blockingPoll = true;
    } else if (isa<triton::GetNumProgramsOp>(op)) {
      f.readsGridExtent = true;
    } else if (isa<triton::AtomicRMWOp, triton::AtomicCASOp>(op)) {
      if (op->getParentOfType<scf::WhileOp>() ||
          op->getParentOfType<scf::ForOp>())
        f.atomicInLoop = true;
    } else if (isa<triton::PtrToIntOp>(op)) {
      f.exposesAddresses = true;
    } else if (isa<triton::IntToPtrOp>(op)) {
      f.readsAddresses = true;
    } else if (auto load = dyn_cast<triton::LoadOp>(op)) {
      f.readsAddresses |= isPointer(load.getResult());
    } else if (auto store = dyn_cast<triton::StoreOp>(op)) {
      f.exposesAddresses |= isPointer(store.getValue());
    }
  });
  return f;
}

// A loop's region argument stands for its init operand: a pointer carried
// through `scf.for iter_args` still addresses the buffer it started from.
static Value loopInitOf(BlockArgument arg) {
  Operation *owner = arg.getOwner()->getParentOp();
  const unsigned n = arg.getArgNumber();
  if (auto f = dyn_cast_or_null<scf::ForOp>(owner))
    return (n == 0 || n - 1 >= f.getInitArgs().size()) ? Value()
                                                       : f.getInitArgs()[n - 1];
  if (auto w = dyn_cast_or_null<scf::WhileOp>(owner)) {
    if (arg.getOwner() == w.getBeforeBody())
      return n < w.getInits().size() ? w.getInits()[n] : Value();
    auto cond = w.getConditionOp();
    return (cond && n < cond.getArgs().size()) ? cond.getArgs()[n] : Value();
  }
  return Value();
}

// Collect all kernel arguments a pointer value can alias through pointer
// arithmetic, shape ops, loops, selects, and scf.if results.
llvm::SmallVector<BlockArgument, 2> traceToKernelArgs(Value root) {
  llvm::SmallVector<BlockArgument, 2> out;
  llvm::SmallVector<Value, 8> work{root};
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!v || !seen.insert(v).second)
      continue;
    if (BlockArgument arg = dyn_cast<BlockArgument>(v)) {
      if (Value init = loopInitOf(arg)) {
        work.push_back(init);
        continue;
      }
      if (!llvm::is_contained(out, arg))
        out.push_back(arg);
      continue;
    }
    Operation *def = v.getDefiningOp();
    if (!def)
      continue;
    if (auto f = dyn_cast<scf::ForOp>(def)) {
      const unsigned idx = cast<OpResult>(v).getResultNumber();
      if (idx < f.getInitArgs().size())
        work.push_back(f.getInitArgs()[idx]);
    } else if (auto w = dyn_cast<scf::WhileOp>(def)) {
      const unsigned idx = cast<OpResult>(v).getResultNumber();
      auto cond = w.getConditionOp();
      if (cond && idx < cond.getArgs().size())
        work.push_back(cond.getArgs()[idx]);
    } else if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
      const unsigned idx = cast<OpResult>(v).getResultNumber();
      if (auto y = dyn_cast_or_null<scf::YieldOp>(
              ifOp.getThenRegion().front().getTerminator());
          y && idx < y.getNumOperands())
        work.push_back(y.getOperand(idx));
      if (!ifOp.getElseRegion().empty())
        if (auto y = dyn_cast_or_null<scf::YieldOp>(
                ifOp.getElseRegion().front().getTerminator());
            y && idx < y.getNumOperands())
          work.push_back(y.getOperand(idx));
    } else if (auto sel = dyn_cast<arith::SelectOp>(def)) {
      work.push_back(sel.getTrueValue());
      work.push_back(sel.getFalseValue());
    } else if (auto ap = dyn_cast<triton::AddPtrOp>(def)) {
      work.push_back(ap.getPtr());
    } else if (auto sp = dyn_cast<triton::SplatOp>(def)) {
      work.push_back(sp.getSrc());
    } else if (auto bc = dyn_cast<triton::BitcastOp>(def)) {
      work.push_back(bc.getSrc());
    } else if (auto ed = dyn_cast<triton::ExpandDimsOp>(def)) {
      work.push_back(ed.getSrc());
    } else if (auto br = dyn_cast<triton::BroadcastOp>(def)) {
      work.push_back(br.getSrc());
    } else if (auto cvt = dyn_cast<triton::gpu::ConvertLayoutOp>(def)) {
      work.push_back(cvt.getSrc());
    } else if (auto rs = dyn_cast<triton::ReshapeOp>(def)) {
      work.push_back(rs.getSrc());
    } else if (auto tr = dyn_cast<triton::TransOp>(def)) {
      work.push_back(tr.getSrc());
    }
  }
  return out;
}

static Operation *outermostLoopOf(Operation *op) {
  Operation *outer = nullptr;
  for (Operation *p = op->getParentOp(); p; p = p->getParentOp())
    if (isa<scf::ForOp, scf::WhileOp>(p))
      outer = p;
  return outer;
}

static bool ordersDeviceMemory(Operation *op) {
  if (auto b = dyn_cast<triton::gpu::BarrierOp>(op))
    return agpu::planBarrier(static_cast<uint32_t>(b.getAddrSpace()))
        .needsDeviceFence;
  return isa<mlir::gpu::BarrierOp>(op);
}

agpu::CoherenceFacts AgpuEmitter::coherenceFactsOf(triton::FuncOp func) {
  agpu::CoherenceFacts f;
  Block &entry = func.getBody().front();
  llvm::DenseMap<Operation *, int> loopIds;

  auto record = [&](Operation *op, Value ptr, agpu::AccessKind kind,
                    bool polls) {
    for (BlockArgument base : traceToKernelArgs(ptr)) {
      if (!base || base.getOwner() != &entry)
        continue;
      agpu::BufferAccess a;
      a.buffer = (int)base.getArgNumber();
      a.kind = kind;
      if (Operation *loop = outermostLoopOf(op))
        a.loop = loopIds.try_emplace(loop, (int)loopIds.size()).first->second;
      a.isTensor = isa<RankedTensorType>(ptr.getType());
      a.polls = polls;
      f.accesses.push_back(a);
    }
  };

  func.walk([&](Operation *op) {
    if (auto st = dyn_cast<triton::StoreOp>(op))
      record(st, st.getPtr(), agpu::AccessKind::Store, false);
    else if (auto ast = dyn_cast<triton::AtomicStoreOp>(op))
      record(ast, ast.getPtr(), agpu::AccessKind::Store, false);
    else if (auto ld = dyn_cast<triton::LoadOp>(op))
      record(ld, ld.getPtr(), agpu::AccessKind::Load, ld.getIsVolatile());
    else if (auto rmw = dyn_cast<triton::AtomicRMWOp>(op))
      record(rmw, rmw.getPtr(), agpu::AccessKind::Atomic,
             !rmw.getResult().use_empty());
    else if (auto cas = dyn_cast<triton::AtomicCASOp>(op))
      record(cas, cas.getPtr(), agpu::AccessKind::Atomic,
             !cas.getResult().use_empty());
    else if (auto ald = dyn_cast<triton::AtomicLoadOp>(op))
      record(ald, ald.getPtr(), agpu::AccessKind::Atomic, true);
    else if (auto poll = dyn_cast<triton::AtomicPollOp>(op))
      record(poll, poll.getPtr(), agpu::AccessKind::Atomic, true);
    if (ordersDeviceMemory(op))
      f.hasDeviceBarrier = true;
  });

  return f;
}

bool AgpuEmitter::coherentBuffer(Value ptr) const {
  for (BlockArgument arg : traceToKernelArgs(ptr))
    if (arg && coherentArgs_.count((int)arg.getArgNumber()) > 0)
      return true;
  return false;
}

bool AgpuEmitter::atomicBuffer(Value ptr) const {
  for (BlockArgument arg : traceToKernelArgs(ptr))
    if (arg && atomicArgs_.count((int)arg.getArgNumber()) > 0)
      return true;
  return false;
}

std::optional<agpu::ElemType> AgpuEmitter::heldTypeFor(Value v) const {
  std::optional<agpu::ElemType> e = heldTypeOf(v.getType());
  if (e && e->isPointer())
    e->coherent = coherentBuffer(v);
  return e;
}

void AgpuEmitter::markBasePointer(agpu::ValueId v) { body_.basePtrs.insert(v); }

void AgpuEmitter::inheritBasePointer(agpu::ValueId from, agpu::ValueId to) {
  if (body_.basePtrs.count(from))
    body_.basePtrs.insert(to);
}

void AgpuEmitter::aliasValue(agpu::ValueId from, agpu::ValueId to,
                             agpu::ValueNames names) {
  body_.sym.bindRegs(to, std::move(names));
  propagateDeclared(from, to);
  inheritBasePointer(from, to);
}

am::Expr *AgpuEmitter::pointerExprAt(agpu::ValueId id, int64_t reg,
                                     const am::Str &baseName) {
  am::Context &mc = agpu_.context();
  const auto off = body_.offsetOf.find({id, reg});
  if (off != body_.offsetOf.end())
    return mc.binary(am::BinOp::Add, mc.var(baseName),
                     mc.var(off->second.name));
  if (body_.basePtrs.count(id))
    return mc.var(baseName);
  return nullptr;
}

am::Str AgpuEmitter::materializePointerAt(agpu::ValueId id, int64_t reg,
                                          const agpu::ElemType &ptrElem,
                                          const am::Str &baseName) {
  const auto off = body_.offsetOf.find({id, reg});
  if (off == body_.offsetOf.end())
    return baseName;
  am::Context &mc = agpu_.context();
  const am::Str addr = "pa" + std::to_string(id) + "_" + std::to_string(reg) +
                       "_" + std::to_string(body_.tempSeq++);
  cur_->push_back(mc.declStmt(
      agpu::mslTypeOf(ptrElem), addr,
      mc.binary(am::BinOp::Add, mc.var(baseName), mc.var(off->second.name))));
  return addr;
}

std::vector<std::pair<am::Str, am::Type>>
AgpuEmitter::storageOf(agpu::ValueId v) const {
  std::vector<std::pair<am::Str, am::Type>> out;
  const auto add = [&out](const am::Str &n, am::Type t) {
    for (const auto &e : out)
      if (e.first == n)
        return;
    out.emplace_back(n, t);
  };

  const agpu::ElemType *elem = elemOf(v);
  const am::Type ty = elem ? agpu::mslTypeOf(*elem) : am::Context::i32();

  for (auto off = body_.offsetOf.lower_bound({v, 0});
       off != body_.offsetOf.end() && off->first.first == v; ++off)
    if (off->second.owned)
      add(off->second.name, off->second.type);

  for (const am::Str &n : body_.sym.ownedNamesOf(v))
    add(n, ty);
  return out;
}

void AgpuEmitter::inheritOffset(agpu::ValueId from, int64_t fromReg,
                                agpu::ValueId to, int64_t toReg) {
  const auto off = body_.offsetOf.find({from, fromReg});
  if (off == body_.offsetOf.end())
    return;
  PtrOffset copy = off->second;
  copy.owned = false;
  body_.offsetOf[{to, toReg}] = std::move(copy);
}

am::Expr *AgpuEmitter::addressAt(agpu::ValueId ptr, int64_t reg) {
  am::Context &mc = agpu_.context();
  const am::Str *base = body_.sym.regAt(ptr, (std::size_t)reg);
  if (!base)
    return nullptr;
  const auto off = body_.offsetOf.find({ptr, reg});
  if (off != body_.offsetOf.end())
    return mc.subscript(mc.var(*base), mc.var(off->second.name));

  if (body_.basePtrs.count(ptr))
    return mc.subscript(mc.var(*base), mc.lit(0));
  return nullptr;
}

bool AgpuEmitter::scaledRegisterDeltas(RankedTensorType rt, int64_t regs,
                                       llvm::ArrayRef<int64_t> scales,
                                       std::vector<int64_t> &deltas) {
  std::vector<int64_t> c0;
  for (int64_t r = 0; r < regs; ++r) {
    const std::optional<std::vector<int64_t>> c = registerCoordAt(rt, (int)r);
    if (!c || c->size() != scales.size())
      return false;
    if (r == 0) {
      c0 = *c;
      deltas.push_back(0);
      continue;
    }
    int64_t d = 0;
    for (std::size_t dim = 0; dim < c->size(); ++dim)
      d += scales[dim] * ((*c)[dim] - c0[dim]);
    deltas.push_back(d);
  }
  return true;
}

agpu::AddressSpread AgpuEmitter::spreadOf(Value ptr) {
  auto ptrTy =
      ptr ? dyn_cast<RankedTensorType>(ptr.getType()) : RankedTensorType();
  if (!ptrTy)
    return agpu::AddressSpread{0, 0, true};
  return spreadOf(ptrTy);
}

agpu::AddressSpread AgpuEmitter::spreadOf(RankedTensorType ty) {
  const LinearLayout &ll = layouts_.get(ty);
  MLIRContext *ctx = ty.getContext();
  return agpu::AddressSpread{freeBitsOf(ll, ctx, lldim::Lane),
                             freeBitsOf(ll, ctx, lldim::Warp), false};
}

am::Expr *AgpuEmitter::maskAt(const agpu::OpView &o, std::size_t maskIndex,
                              int64_t reg) {
  if (o.operands.size() <= maskIndex)
    return nullptr;
  return maskTermAt(o.operands[maskIndex], reg);
}

am::Expr *AgpuEmitter::maskTermAt(agpu::ValueId v, int64_t reg) {
  if (const Value mv = mlirValueOf(v))
    if (auto andi = mv.getDefiningOp<arith::AndIOp>()) {
      am::Expr *l = maskTermAt(idOf(andi.getLhs()), reg);
      am::Expr *r = maskTermAt(idOf(andi.getRhs()), reg);
      if (l && r)
        return agpu_.context().allOf(l, r);
    }
  const am::Str *m = body_.sym.regAt(v, (std::size_t)reg);
  return m ? agpu_.context().var(*m) : nullptr;
}

agpu::CoordSource AgpuEmitter::coordSourceOf(RankedTensorType ty) {
  agpu::CoordSource cs;
  cs.hoist = &body_.hoist;
  const LinearLayout &ll = layouts_.get(ty);
  const DimAttrs &dims = layouts_.dims();
  for (int d = 0; d < ty.getRank(); ++d)
    if (const std::optional<StringAttr> dim = outDimAt(ll, d))
      cs.dims.push_back(layoutSourceOf(ll, dims, *dim).basis());
  return cs;
}

am::Expr *AgpuEmitter::coordOf(Value v, int reg, int axis) {
  auto rt = dyn_cast<RankedTensorType>(v.getType());
  if (!rt)
    return nullptr;
  const LinearLayout &ll = layouts_.get(rt);
  const std::optional<StringAttr> dim = outDimAt(ll, axis);
  if (!dim)
    return nullptr;
  const agpu::LayoutBasis lb =
      layoutSourceOf(ll, layouts_.dims(), *dim).basis();
  return body_.hoist.coord(agpu_.context(), lb, reg);
}

} // namespace mlir::triton::applegpu::bridge
