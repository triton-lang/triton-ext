// Device access handlers: addptr, load, store, barrier. Pointers are never
// materialised; an access is base[off].
#include "AgpuEmitter.h"
#include "AgpuOpTables.h"

#include "agpu/emit/EmitElection.h"
#include "agpu/emit/EmitMove.h"
#include "agpu/plan/BarrierPlan.h"

namespace mlir::triton::applegpu::bridge {

namespace am = agpu::msl;

agpu::PtrDims AgpuEmitter::ptrDimsOf(Value ptr, const agpu::ElemType &elem) {
  agpu::PtrDims out;
  const auto rt =
      ptr ? dyn_cast<RankedTensorType>(ptr.getType()) : RankedTensorType();
  if (!rt)
    return out;
  AxisInfo *ai = axisInfo().getAxisInfo(ptr);
  if (!ai)
    return out;
  const bool bytes = isTensorOfPointers(rt);
  for (int d = 0; d < rt.getRank(); ++d)
    out.push_back(agpu::ptrInfoFrom(
        agpu::AxisReport{ai->getContiguity(d), ai->getDivisibility(d), bytes},
        elem));
  return out;
}

std::vector<int64_t> AgpuEmitter::constancyOf(Value v) {
  std::vector<int64_t> out;
  const auto rt =
      v ? dyn_cast<RankedTensorType>(v.getType()) : RankedTensorType();
  AxisInfo *ai = rt ? axisInfo().getAxisInfo(v) : nullptr;
  if (!ai)
    return out;
  for (int d = 0; d < rt.getRank(); ++d)
    out.push_back(ai->getConstancy(d));
  return out;
}

// Sets `bases` and `runtime`; leaves them empty for a value with no layout.
std::vector<agpu::LayoutBasis> AgpuEmitter::layoutDimsOf(Value v) {
  const auto rt =
      v ? dyn_cast<RankedTensorType>(v.getType()) : RankedTensorType();
  if (!rt)
    return {};
  const agpu::CoordSource cs = coordSourceOf(rt);
  if ((int)cs.dims.size() != rt.getRank())
    return {};
  return cs.dims;
}

namespace {

// Strip expand_dims / broadcast above a 1-D make_range, tracking which axis
// of the outer tensor the range lands on. Returns the axis, or -1 if `v` does
// not trace cleanly to a single 1-D make_range starting at 0.
int rangeAxisOf(Value v, MakeRangeOp &mrOut) {
  if (auto mr = v.getDefiningOp<MakeRangeOp>()) {
    if (mr.getStart() != 0)
      return -1;
    mrOut = mr;
    return 0;
  }
  if (auto ed = v.getDefiningOp<ExpandDimsOp>()) {
    const int inner = rangeAxisOf(ed.getSrc(), mrOut);
    if (inner < 0)
      return -1;
    return inner >= (int)ed.getAxis() ? inner + 1 : inner;
  }
  if (auto br = v.getDefiningOp<BroadcastOp>())
    return rangeAxisOf(br.getSrc(), mrOut);
  return -1;
}

bool splatIntOf(Value v, int64_t &out) {
  auto cst = v.getDefiningOp<arith::ConstantOp>();
  auto dense =
      cst ? dyn_cast<DenseElementsAttr>(cst.getValue()) : DenseElementsAttr();
  if (!dense || !dense.isSplat())
    return false;
  auto i = dyn_cast<IntegerAttr>(dense.getSplatValue<Attribute>());
  if (!i)
    return false;
  out = i.getInt();
  return true;
}

} // namespace

// A mask is a bound only when it reads `iota < constant` on one axis of the
// laid-out tensor: the compared index is then the coordinate itself, so the
// layout decides the mask and no lane can disagree.
agpu::MaskBound AgpuEmitter::maskBoundOf(Value mask, Value laidOut) {
  agpu::MaskBound b;
  const auto lt = laidOut ? dyn_cast<RankedTensorType>(laidOut.getType())
                          : RankedTensorType();
  auto cmp = mask ? mask.getDefiningOp<arith::CmpIOp>() : arith::CmpIOp();
  if (!lt || !cmp)
    return b;

  Value idx, limit;
  bool inclusive = false;
  bool unsignedCmp = false;
  switch (cmp.getPredicate()) {
  case arith::CmpIPredicate::slt:
    idx = cmp.getLhs();
    limit = cmp.getRhs();
    break;
  case arith::CmpIPredicate::sgt:
    idx = cmp.getRhs();
    limit = cmp.getLhs();
    break;
  case arith::CmpIPredicate::ult:
    idx = cmp.getLhs();
    limit = cmp.getRhs();
    unsignedCmp = true;
    break;
  case arith::CmpIPredicate::ugt:
    idx = cmp.getRhs();
    limit = cmp.getLhs();
    unsignedCmp = true;
    break;
  case arith::CmpIPredicate::sle:
    idx = cmp.getLhs();
    limit = cmp.getRhs();
    inclusive = true;
    break;
  case arith::CmpIPredicate::sge:
    idx = cmp.getRhs();
    limit = cmp.getLhs();
    inclusive = true;
    break;
  case arith::CmpIPredicate::ule:
    idx = cmp.getLhs();
    limit = cmp.getRhs();
    inclusive = true;
    unsignedCmp = true;
    break;
  case arith::CmpIPredicate::uge:
    idx = cmp.getRhs();
    limit = cmp.getLhs();
    inclusive = true;
    unsignedCmp = true;
    break;
  default:
    return b;
  }
  if (!splatIntOf(limit, b.limit))
    return b;
  if (unsignedCmp && b.limit < 0)
    return b;
  if (inclusive) {
    if (b.limit == std::numeric_limits<int64_t>::max())
      return b;
    ++b.limit;
  }

  MakeRangeOp mr;
  const int dim = rangeAxisOf(idx, mr);
  if (dim < 0 || dim >= lt.getRank())
    return b;

  const auto mt = dyn_cast<RankedTensorType>(mask.getType());
  if (!mt || mt.getShape() != lt.getShape() ||
      lt.getDimSize(dim) != (int64_t)mr.getEnd())
    return b;

  const std::vector<agpu::LayoutBasis> dims = layoutDimsOf(laidOut);
  if ((int)dims.size() != lt.getRank())
    return b;

  b.known = true;
  b.dim = dim;
  b.dimSize = lt.getDimSize(dim);
  b.basis = dims[(std::size_t)dim];
  return b;
}

PtrOffset AgpuEmitter::offsetSum(agpu::ValueId basePtr, int64_t reg,
                                 const am::Str &added, bool addedWide) {
  const am::Type wide = am::Type::scalar(am::Scalar::I64);
  const auto prior = body_.offsetOf.find({basePtr, reg});
  if (prior == body_.offsetOf.end())
    return PtrOffset{added, addedWide ? wide : am::Context::i32(), false};

  const bool sumWide = prior->second.type == wide || addedWide;
  const am::Type sumTy = sumWide ? wide : am::Context::i32();
  am::Context &mc = agpu_.context();
  const am::Str name = "off" + std::to_string(basePtr) + body_.scope + "_" +
                       std::to_string(reg) + "_" +
                       std::to_string(body_.tempSeq++);
  am::Expr *lhs = (sumWide && prior->second.type != wide)
                      ? (am::Expr *)mc.cast(wide, mc.var(prior->second.name))
                      : (am::Expr *)mc.var(prior->second.name);
  am::Expr *rhs = (sumWide && !addedWide)
                      ? (am::Expr *)mc.cast(wide, mc.var(added))
                      : (am::Expr *)mc.var(added);
  cur_->push_back(
      mc.declStmt(sumTy, name, mc.binary(am::BinOp::Add, lhs, rhs)));
  return PtrOffset{name, sumTy, true};
}

agpu::MoveFacts AgpuEmitter::moveFactsOf(Value ptr, Value laidOut,
                                         const agpu::ElemType *elem,
                                         int64_t regs, bool isStore) {
  agpu::MoveFacts f;
  f.regCount = regs;
  f.isStore = isStore;
  // Pointers and silently-narrowed f64 (stored as 32-bit float on Metal) stay
  // scalar so 64-bit vectorisation applies only to true i64/u64 values.
  f.elemBits = (!elem || elem->isPointer() || agpu::narrowsSilently(*elem))
                   ? 0
                   : elem->bits;
  f.coherent = coherentBuffer(ptr);
  if (elem)
    f.ptr = ptrDimsOf(ptr, *elem);
  const std::vector<agpu::LayoutBasis> dims = layoutDimsOf(laidOut);
  f.bases = agpu::regBasesOf(dims);
  f.runtime = agpu::runtimeSpanOf(dims);
  return f;
}

agpu::Decision AgpuEmitter::emitLoad(const agpu::OpView &o,
                                     std::size_t maskIndex) {
  if (o.intAt(0))
    return emitAtomicAccess(o, agpu::AtomicAccess::Load,
                            agpu::MemOrder::Relaxed, "tt.load");
  const Ready ready = readyFor(o, 1);
  if (!ready.ok())
    return ready.why;

  const std::size_t otherIndex = maskIndex + 1;
  const bool hasOther = o.operands.size() > otherIndex;
  Operand other(body_.sym, hasOther ? o.operands[otherIndex] : 0,
                hasOther ? ready.regs : 0);
  if (hasOther && !other.ok())
    return declined(o.name, "an `other` register has no name");

  // Check every register up front: declining halfway would leave bound names
  // undefined.
  for (int64_t r = 0; r < ready.regs; ++r)
    if (!addressAt(o.operands[0], r))
      return declined(o.name, "cannot build register " + std::to_string(r));

  agpu::MoveFacts f =
      moveFactsOf(mlirValueOf(o.operands[0]), mlirValueOf(o.results[0]),
                  &ready.elem, ready.regs, /*isStore=*/false);
  f.hasMask = o.operands.size() > maskIndex;
  f.hasOther = hasOther;
  if (f.hasMask) {
    f.bound = maskBoundOf(mlirValueOf(o.operands[maskIndex]),
                          mlirValueOf(o.results[0]));
    f.maskConstancy = constancyOf(mlirValueOf(o.operands[maskIndex]));
  }

  agpu::MoveSite site;
  // When the pointer's registers are one affine family, materialise one base
  // and subscript it by literal deltas, so each register costs no address of
  // its own.
  am::Str derivedBase;
  std::vector<int64_t> deltas;
  [&] {
    const auto it = body_.affine.find(o.operands[0]);
    if (it == body_.affine.end() || ready.regs < 2 || f.coherent)
      return;
    const Value pv = mlirValueOf(o.operands[0]);
    auto rt =
        pv ? dyn_cast<RankedTensorType>(pv.getType()) : RankedTensorType();
    if (!rt || (int)it->second.scales.size() != rt.getRank())
      return;
    // Deltas are arithmetic differences of lane-0 coordinates; the layout
    // composes over GF(2), so check the two agree.
    if (!affineRegisterDeltas(rt, (int)ready.regs))
      return;
    if (!scaledRegisterDeltas(rt, ready.regs, it->second.scales, deltas))
      return;
    // uniformNameOf confirms one base for every register; a tile with two bases
    // would read one buffer's deltas off another.
    const am::Str *base = body_.sym.uniformNameOf(o.operands[0]);
    const auto off = body_.offsetOf.find({o.operands[0], 0});
    if (!base || off == body_.offsetOf.end())
      return;
    derivedBase = derivedDevicePointer(
        *base, agpu_.context().var(off->second.name), ready.elem,
        "pl" + std::to_string(o.results[0]) + body_.scope);
  }();
  if (!derivedBase.empty())
    site.elem = [this, derivedBase, deltas](int64_t r) -> am::Expr * {
      return agpu_.context().subscript(
          agpu_.context().var(derivedBase),
          agpu_.context().lit(deltas[(std::size_t)r]));
    };
  else
    site.elem = [this, ptr = o.operands[0]](int64_t r) {
      return addressAt(ptr, r);
    };
  if (f.hasMask)
    site.guard = [this, &o, maskIndex](int64_t r) {
      return maskAt(o, maskIndex, r);
    };
  if (hasOther)
    site.other = [this, &o, otherIndex, &other](int64_t r) {
      return agpu_.context().var(inIrType(o.operands[otherIndex], other.at(r)));
    };
  agpu::ValueNames names;
  for (int64_t r = 0; r < ready.regs; ++r) {
    names.push_back(nameFor('l', o.results[0], r));
    site.values.push_back(names.back());
  }

  const agpu::MovePlan p = agpu::planMove(f);
  agpu::emitMove(agpu_.context(), *cur_, f, p, site, ready.elem);
  body_.sym.bindRegs(o.results[0], std::move(names));
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::emitStore(const agpu::OpView &o,
                                      std::size_t maskIndex) {
  const agpu::ValueId ptr = o.operands[0];
  // Count registers from the pointer's layout: registers can share a base
  // name via broadcast and counting names would under-store.
  const Value ptrV = mlirValueOf(ptr);
  if (atomicBuffer(ptrV))
    return emitAtomicAccess(o, agpu::AtomicAccess::Store,
                            agpu::MemOrder::Relaxed, "tt.store");
  const int64_t regs = registersHeldBy(ptr);
  const Ready ready =
      readyForCounted(o, 1, 2, regs, "stored value has no register names");
  if (!ready.ok())
    return ready.why;
  const Operand &val = ready.ops[1];

  // A layout not distributed over some lane/warp bit gives several threads the
  // same address, so elect one writer per store.
  am::Expr *const elected = agpu::electionExpr(
      agpu_.context(), agpu::electFor(spreadOf(ptrV)), agpu::ThreadNames{});

  for (int64_t r = 0; r < regs; ++r)
    if (!addressAt(ptr, r))
      return declined(o.name, "pointer has no recorded offset");

  const agpu::ElemType *ve = elemOf(o.operands[1]);
  agpu::MoveFacts f = moveFactsOf(ptrV, ptrV, ve, regs, /*isStore=*/true);
  f.hasMask = o.operands.size() > maskIndex || elected != nullptr;
  f.guardHasRuntimeTerm = elected != nullptr;
  if (o.operands.size() > maskIndex) {
    f.bound = maskBoundOf(mlirValueOf(o.operands[maskIndex]), ptrV);
    f.maskConstancy = constancyOf(mlirValueOf(o.operands[maskIndex]));
  }

  agpu::MoveSite site;
  // Mirrors emitLoad: hoist a per-thread base pointer when the pointer tile is
  // affine with constant register deltas, shrinking store address math.
  std::vector<int64_t> deltas;
  am::Str derivedBase;
  [&] {
    if (regs < 2 || !ve || f.coherent)
      return;
    const auto it = body_.affine.find(ptr);
    if (it == body_.affine.end())
      return;
    auto rt =
        ptrV ? dyn_cast<RankedTensorType>(ptrV.getType()) : RankedTensorType();
    if (!rt || (int)it->second.scales.size() != rt.getRank())
      return;
    if (!affineRegisterDeltas(rt, (int)regs))
      return;
    if (!scaledRegisterDeltas(rt, regs, it->second.scales, deltas))
      return;
    const am::Str *base = body_.sym.uniformNameOf(ptr);
    const auto off = body_.offsetOf.find({ptr, 0});
    if (!base || off == body_.offsetOf.end())
      return;
    derivedBase =
        derivedDevicePointer(*base, agpu_.context().var(off->second.name), *ve,
                             "ps" + std::to_string(ptr) + body_.scope + "_" +
                                 std::to_string(body_.tempSeq++));
  }();
  if (!derivedBase.empty())
    site.elem = [this, derivedBase, deltas](int64_t r) -> am::Expr * {
      return agpu_.context().subscript(
          agpu_.context().var(derivedBase),
          agpu_.context().lit(deltas[(std::size_t)r]));
    };
  else
    site.elem = [this, ptr](int64_t r) { return addressAt(ptr, r); };
  if (f.hasMask)
    site.guard = [this, &o, maskIndex, elected](int64_t r) {
      return agpu_.context().allOf(elected, maskAt(o, maskIndex, r));
    };
  for (int64_t r = 0; r < regs; ++r)
    site.values.push_back(inIrType(o.operands[1], val.at(r)));

  const agpu::MovePlan p = agpu::planMove(f);
  agpu::emitMove(agpu_.context(), *cur_, f, p, site, ve ? *ve : agpu::f32());

  if (!o.results.empty())
    body_.sym.bindDataless(o.results[0]);
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::emitAddPtrOp(const agpu::OpView &o) {
  if (o.operands.size() != 2 || o.results.size() != 1)
    return declined("tt.addptr", "unexpected operand or result count");

  const Ready ready = readyFor(o, 2);
  if (!ready.ok())
    return ready.why;

  const agpu::ElemType *offsetElem = elemOf(o.operands[1]);
  const bool offsetWide = offsetElem && offsetElem->bits == 64;

  agpu::ValueNames names;
  for (int64_t r = 0; r < ready.regs; ++r) {
    names.push_back(ready.ops[0].at(r));

    // Offset accumulates along the chain: a 2-D address is
    // addptr(addptr(p, row), col).
    body_.offsetOf[std::pair<agpu::ValueId, int64_t>{o.results[0], r}] =
        offsetSum(o.operands[0], r, ready.ops[1].at(r), offsetWide);
  }
  body_.sym.bindRegs(o.results[0], std::move(names));

  // The pointer's affine family follows Add's rule over base and offset.
  {
    const auto famOf = [&](std::size_t i) {
      const auto it = body_.affine.find(o.operands[i]);
      return it != body_.affine.end() ? it->second : agpu::AffineFamily{};
    };
    const auto uniformOp = [&](std::size_t i) {
      const am::Str *first = body_.sym.regAt(o.operands[i], 0);
      if (!first)
        return false;
      for (int64_t r = 1; r < ready.regs; ++r) {
        const am::Str *n = body_.sym.regAt(o.operands[i], (std::size_t)r);
        if (!n || *n != *first)
          return false;
      }
      // A base whose offsets differ per register is not uniform even if
      // its name repeats. Only addptr needs this: offsetOf is populated for
      // pointer values alone, and the elementwise fold's operands are always
      // arith results.
      if (i == 0)
        for (int64_t r = 0; r < ready.regs; ++r)
          if (body_.offsetOf.count({o.operands[0], r}))
            return famOf(0).ok();
      return true;
    };
    const Value res = mlirValueOf(o.results[0]);
    auto rt =
        res ? dyn_cast<RankedTensorType>(res.getType()) : RankedTensorType();
    if (rt) {
      const agpu::AffineFamily fam =
          agpu::foldFamily(agpu::EwOp::Add, famOf(0), uniformOp(0), famOf(1),
                           uniformOp(1), nullptr, nullptr, (int)rt.getRank());
      if (fam.ok())
        body_.affine[o.results[0]] = fam;
    }
  }
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::emitMemoryOp(const agpu::OpView &o) {
  const bool isLoad = o.name == kLoad;
  const std::size_t maskAt = isLoad ? 1u : 2u;

  if (!isLoad && o.operands.size() > maskAt + 1)
    return declined(o.name, "store with an unexpected extra operand");

  return isLoad ? emitLoad(o, maskAt) : emitStore(o, maskAt);
}

agpu::Decision AgpuEmitter::emitBarrierOp(const agpu::OpView &o) {
  static_assert((uint32_t)gpu::AddrSpace::Local ==
                    (uint32_t)agpu::BarrierSpace::Local &&
                (uint32_t)gpu::AddrSpace::GlobalRead ==
                    (uint32_t)agpu::BarrierSpace::GlobalRead &&
                (uint32_t)gpu::AddrSpace::GlobalWrite ==
                    (uint32_t)agpu::BarrierSpace::GlobalWrite);
  am::Context &mc = agpu_.context();
  const uint32_t spaces = o.name == kBarrier
                              ? ((uint32_t)agpu::BarrierSpace::GlobalRead |
                                 (uint32_t)agpu::BarrierSpace::GlobalWrite)
                              : (uint32_t)o.intAt(0);
  const agpu::BarrierPlan p = agpu::planBarrier(spaces);
  cur_->push_back(mc.barrier(p.scope));
  if (p.needsDeviceFence)
    cur_->push_back(agpu::deviceFence(mc));
  return agpu::Decision::emitted();
}

} // namespace mlir::triton::applegpu::bridge
