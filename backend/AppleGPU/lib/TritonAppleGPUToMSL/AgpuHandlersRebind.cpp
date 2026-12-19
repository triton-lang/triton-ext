// Shape op handlers: expand_dims, broadcast, convert_layout, trans, reshape,
// join/split/cat/unsplat.
#include "AgpuEmitter.h"
#include "AgpuOpTables.h"

#include "agpu/emit/EmitBand.h"
#include "agpu/emit/EmitConvert.h"
#include "agpu/emit/EmitElection.h"
#include "agpu/emit/EmitPoison.h"
#include "agpu/emit/EmitReshape.h"
#include "agpu/plan/RebindPlan.h"

namespace mlir::triton::applegpu::bridge {

namespace am = agpu::msl;

namespace {

std::optional<int64_t> elemThroughShapeOp(Value res, RankedTensorType srcTy,
                                          RankedTensorType resTy, int reg) {
  if (auto tr = res.getDefiningOp<triton::TransOp>())
    return elemThroughTranspose(srcTy, resTy, tr.getOrder(), reg);
  if (res.getDefiningOp<triton::ReshapeOp>())
    return elemThroughReshape(srcTy, resTy, reg);
  return elemThroughRebind(srcTy, resTy, reg);
}

// A Triton without the flag never lets a reshape reorder.
bool reshapeMayReorder([[maybe_unused]] triton::ReshapeOp rs) {
#ifdef AGPU_TRITON_RESHAPE_REORDERS
  return rs.getAllowReorder();
#else
  return false;
#endif
}

} // namespace

// A reshape that may reorder elements, between layouts that each hold every
// element once in the same number of registers: every thread keeps its own
// values, a permutation the reorder allows. The reservation pass and the
// emission pass must agree on this.
bool AgpuEmitter::reshapeKeepsRegisters(Operation *op) {
  auto rs = dyn_cast<triton::ReshapeOp>(op);
  if (!rs || !reshapeMayReorder(rs))
    return false;
  const auto srcTy = cast<RankedTensorType>(rs.getSrc().getType());
  const auto resTy = cast<RankedTensorType>(rs.getType());
  const int64_t regs = registerCount(srcTy);
  const int64_t threads = agpu::threadsFor(numWarps());
  return regs == registerCount(resTy) &&
         regs * threads == srcTy.getNumElements() &&
         regs * threads == resTy.getNumElements();
}

// Whether a layout change can stay inside the warp (no pool, no barrier). The
// reservation pass and the emission pass must agree on this.
agpu::ShufflePlan AgpuEmitter::shuffleFor(RankedTensorType srcTy,
                                          RankedTensorType resTy,
                                          llvm::ArrayRef<int32_t> order) {
  if (tileElemCount(srcTy) != tileElemCount(resTy))
    return agpu::ShufflePlan();

  // Composed LinearLayout::invertAndCompose fast path: resolves
  // non-replicated in-warp shuffles in O(log N) basis checks without warp-by-
  // warp enumeration. Falls back to element-table matching only for replicated
  // sources or rank-changing reshapes where multiple lanes hold the same value.
  bool needsReplicatedFallback = false;
  if (const agpu::ShufflePlan composed = composedShuffle(
          layouts_, srcTy, resTy, order, needsReplicatedFallback);
      composed.usable())
    return composed;
  if (!needsReplicatedFallback)
    return agpu::ShufflePlan();

  // Replicated-source fallback: verifies warp agreement and matches elements
  // across lanes (allowing EmitShuffle's `lanetab` fallback).
  if (!warpsAgree(srcTy, resTy, order))
    return agpu::ShufflePlan();

  std::vector<std::vector<int64_t>> src = elemsPerLaneOf(srcTy);
  const std::vector<std::vector<int64_t>> &dst = elemsPerLaneOf(resTy);
  if (src.empty() || dst.empty())
    return agpu::ShufflePlan();

  // Result element (i,j) is source element (j,i); renumber into the result's
  // order before comparing.
  std::optional<std::vector<int64_t>> renumber;
  if (!order.empty()) {
    renumber = transposedElemMap(srcTy, resTy, order);
    if (!renumber)
      return agpu::ShufflePlan();
    for (std::vector<int64_t> &perReg : src)
      for (int64_t &e : perReg) {
        if (e < 0 || e >= (int64_t)renumber->size())
          return agpu::ShufflePlan();
        e = (*renumber)[(std::size_t)e];
      }
  }
  const agpu::ShufflePlan sp = agpu::planShuffleFromElems(src, dst);
  if (!sp.usable())
    return sp;

  // Verify warp 0's shuffle permutation holds identically for every warp.
  const LinearLayout srcLL = gpu::toLinearLayout(srcTy);
  const auto kWarp = StringAttr::get(srcTy.getContext(), lldim::Warp);
  const int32_t warps = srcLL.hasInDim(kWarp) ? srcLL.getInDimSize(kWarp) : 1;
  for (int32_t w = 1; w < warps; ++w) {
    std::vector<std::vector<int64_t>> srcW = elemsPerLaneAtWarp(srcTy, w);
    const std::vector<std::vector<int64_t>> dstW = elemsPerLaneAtWarp(resTy, w);
    if (srcW.empty() || dstW.empty() || dstW.size() != sp.steps.size())
      return agpu::ShufflePlan();
    if (renumber) {
      for (std::vector<int64_t> &perReg : srcW)
        for (int64_t &e : perReg) {
          if (e < 0 || e >= (int64_t)renumber->size())
            return agpu::ShufflePlan();
          e = (*renumber)[(std::size_t)e];
        }
    }
    for (std::size_t r = 0; r < sp.steps.size(); ++r) {
      const agpu::ShuffleStep &st = sp.steps[r];
      if (st.srcReg < 0 || (std::size_t)st.srcReg >= srcW.size())
        return agpu::ShufflePlan();
      for (std::size_t l = 0; l < st.srcLane.size(); ++l) {
        const int32_t sl = st.srcLane[l];
        if (sl < 0 || (std::size_t)sl >= srcW[(std::size_t)st.srcReg].size())
          return agpu::ShufflePlan();
        if (srcW[(std::size_t)st.srcReg][(std::size_t)sl] != dstW[r][l])
          return agpu::ShufflePlan();
      }
    }
  }
  return sp;
}

agpu::Decision
AgpuEmitter::moveRegs(const agpu::OpView &o, RankedTensorType srcTy,
                      RankedTensorType resTy, llvm::ArrayRef<int32_t> order,
                      const agpu::ValueNames &srcNames, agpu::ElemType elem,
                      am::Expr *scatterGuard, agpu::ValueNames &moved) {
  if ((int64_t)srcNames.size() != registerCount(srcTy))
    return declined(o.name, "source register has no name");

  if (const agpu::ShufflePlan sp = shuffleFor(srcTy, resTy, order);
      sp.usable()) {
    const am::SmallVec<am::Str, 8> src(srcNames.begin(), srcNames.end());
    am::SmallVec<am::Str, 8> dstNames;
    for (int64_t r = 0, n = registerCount(resTy); r < n; ++r)
      dstNames.push_back(nameFor('w', o.results[0], r));

    // Suffixed per shuffle: both names are declared and a second shuffle in the
    // same kernel scope would redeclare them.
    agpu::ShuffleNames snm;
    const std::string sseq = std::to_string(body_.shuffleSeq++);
    snm.srcLane += sseq;
    snm.table += sseq;

    // Bind the returned names: an identity permutation emits nothing and hands
    // back the source names.
    const am::SmallVec<am::Str, 8> held =
        agpu::emitShuffle(agpu_.context(), *cur_, sp, src, dstNames, elem, snm);
    if (held.empty())
      return declined(o.name, "the shuffle produced no registers");
    moved.assign(held.begin(), held.end());
    return agpu::Decision::emitted();
  }

  // The slot index depends on the lane holding the element, so it must be a
  // runtime expression. The lane-0 answer is wrong for every other lane.
  const int64_t srcRegs = registerCount(srcTy);
  const int64_t resRegs = registerCount(resTy);

  // Equal element count: [N] -> [1,N] from a keep_dims reduction moves
  // no element.
  if (order.empty()) {
    if (tileElemCount(srcTy) != tileElemCount(resTy))
      return declined(o.name,
                      "a redistribution cannot change the element count");
  } else if (!isPermutationOf(srcTy.getShape(), resTy.getShape(), order)) {
    return declined(o.name, "the result is not that permutation of the source");
  }
  const agpu::TileView srcView = rowMajorViewOf(srcTy);
  agpu::TileView dstView = rowMajorViewOf(resTy);

  // Transpose: result coordinate (i,j) names source element (j,i).
  if (!order.empty())
    dstView = permutedView(srcView, order);
  const agpu::CoordSource srcCoords = coordSourceOf(srcTy);
  const agpu::CoordSource resCoords = coordSourceOf(resTy);
  if ((int)srcCoords.dims.size() != srcTy.getRank() ||
      (int)resCoords.dims.size() != resTy.getRank())
    return declined(o.name, "a layout has no per-thread coordinates");

  agpu::BandIO io;
  io.scatterGuard = scatterGuard;
  for (int64_t r = 0; r < srcRegs; ++r) {
    const int64_t elems = tileElemCount(srcTy);
    io.src.push_back(agpu::BandReg{
        (int)r, agpu::offsetExprOf(agpu_.context(), srcView, (int)r, srcCoords),
        agpu::CoordRange{0, 0, elems - 1}});
    io.srcValues.push_back(agpu_.context().var(srcNames[(std::size_t)r]));
  }

  agpu::ValueNames names;
  const int64_t elems = tileElemCount(resTy);
  for (int64_t r = 0; r < resRegs; ++r) {
    const am::Str n = nameFor('t', o.results[0], r);
    io.dst.push_back(agpu::BandReg{
        (int)r, agpu::offsetExprOf(agpu_.context(), dstView, (int)r, resCoords),
        agpu::CoordRange{0, 0, elems - 1}});
    io.dstNames.push_back(n);
    names.push_back(n);
  }

  const agpu::BandPlan plan = bandPlanFor(resTy, elem);

  // Built into its own block so an elided round trip does not declare the
  // scratch buffer.
  agpu::BandNames bnm;
  const am::Str scName = bnm.buffer;
  bnm.buffer = body_.pool.peek(scName);
  if (bnm.buffer.empty())
    return declined(o.name, "the scratch region was never carved");
  am::Block trip;
  const agpu::RoundTrip rt =
      agpu::emitBandRoundTrip(agpu_.context(), trip, plan, io, bnm);

  if (rt != agpu::RoundTrip::Elided) {
    body_.pool.use(scName);

    // Declared outside the gather's guard so a rejected lane still sees a
    // declared name.
    for (const am::Str &n : io.dstNames)
      cur_->push_back(agpu_.context().declStmt(
          agpu::mslTypeOf(elem), n, agpu::poisonValue(agpu_.context(), elem)));

    for (am::Stmt *s : trip)
      cur_->push_back(s);
  }

  if (rt == agpu::RoundTrip::Elided) {
    for (int64_t r = 0; r < resRegs && r < srcRegs; ++r)
      moved.push_back(srcNames[(std::size_t)r]);
    return agpu::Decision::emitted();
  }

  moved = std::move(names);
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::emitRedistribute(const agpu::OpView &o,
                                             RankedTensorType srcTy,
                                             RankedTensorType resTy,
                                             llvm::ArrayRef<int32_t> order) {
  // A pointer tensor's per-element datum is its offset.
  if (isTensorOfPointers(srcTy))
    return emitRedistributeOffsets(o, srcTy, resTy, order);

  const agpu::ElemType *elemP = elemOf(o.results[0]);
  if (!elemP)
    return declined(o.name, "result type was never recorded");

  const Ready ready = readyForCounted(o, 0, 1, registerCount(srcTy),
                                      "source register has no name");
  if (!ready.ok())
    return ready.why;

  agpu::ValueNames srcNames;
  for (int64_t r = 0; r < ready.regs; ++r)
    srcNames.push_back(inIrType(o.operands[0], ready.ops[0].at(r)));

  agpu::ValueNames moved;
  const agpu::Decision d = moveRegs(o, srcTy, resTy, order, srcNames, *elemP,
                                    agpu::noScatterGuard, moved);
  if (!d.ok())
    return d;
  body_.sym.bindRegs(o.results[0], std::move(moved));
  return d;
}

agpu::Decision AgpuEmitter::emitRedistributeOffsets(
    const agpu::OpView &o, RankedTensorType srcTy, RankedTensorType resTy,
    llvm::ArrayRef<int32_t> order) {
  // Sound only when every register names one base.
  const am::Str *baseP = body_.sym.uniformNameOf(o.operands[0]);
  if (!baseP)
    return declined(
        o.name,
        "a pointer tensor with more than one base cannot be redistributed");
  const am::Str base = *baseP;

  agpu::ValueNames offs;
  for (int64_t r = 0, n = registerCount(srcTy); r < n; ++r) {
    const auto off = body_.offsetOf.find({o.operands[0], r});
    if (off == body_.offsetOf.end())
      break;
    offs.push_back(off->second.name);
  }

  // No offsets means a complete address splatted across the tensor.
  if (offs.empty() && body_.basePtrs.count(o.operands[0])) {
    body_.sym.bindScalar(o.results[0], base);
    inheritBasePointer(o.operands[0], o.results[0]);
    return agpu::Decision::emitted();
  }
  if ((int64_t)offs.size() != registerCount(srcTy))
    return declined(o.name, "a pointer register has no recorded offset");

  const std::optional<agpu::ElemType> elem = movedTypeOf(srcTy);
  if (!elem)
    return declined(o.name, "result type was never recorded");

  // Every register must already be movedTypeOf's type.
  agpu::ValueNames wide;
  for (std::size_t r = 0; r < offs.size(); ++r) {
    const am::Str n = nameFor('o', o.results[0], (int64_t)r);
    cur_->push_back(agpu_.context().declStmt(agpu::mslTypeOf(*elem), n,
                                             agpu_.context().var(offs[r])));
    wide.push_back(n);
  }

  // Only the canonical holder scatters; duplicate lanes can hold stale copies.
  am::Expr *writers = agpu::electionExpr(
      agpu_.context(), agpu::electFor(spreadOf(srcTy)), agpu::BandNames{});

  agpu::ValueNames moved;
  const agpu::Decision d =
      moveRegs(o, srcTy, resTy, order, wide, *elem, writers, moved);
  if (!d.ok())
    return d;

  agpu::ValueNames bases;
  for (std::size_t r = 0; r < moved.size(); ++r) {
    bases.push_back(base);
    body_.offsetOf[{o.results[0], (int64_t)r}] =
        PtrOffset{moved[r], agpu::mslTypeOf(*elem), true};
  }
  body_.sym.bindRegs(o.results[0], std::move(bases));
  return d;
}

agpu::Decision AgpuEmitter::emitRebindOp(const agpu::OpView &o) {
  if (o.operands.size() != 1 || o.results.size() != 1)
    return declined(o.name, "unexpected operand or result count");

  // Convert/broadcast preserve the affine family; trans/reshape
  // permute the coordinate it is affine in, so they drop it.
  if (const auto it = body_.affine.find(o.operands[0]);
      it != body_.affine.end()) {
    agpu::AffineFamily fam = it->second;
    if (o.name == kExpandDims) {
      const Value r0 = mlirValueOf(o.results[0]);
      if (auto ed = r0 ? r0.getDefiningOp<ExpandDimsOp>() : ExpandDimsOp();
          ed && ed.getAxis() <= fam.scales.size()) {
        fam.scales.insert(fam.scales.begin() + (std::ptrdiff_t)ed.getAxis(), 0);
        body_.affine[o.results[0]] = fam;
      }
    } else if (o.name == kBroadcast || o.name == kConvertLayout) {
      body_.affine[o.results[0]] = fam;
    }
  }
  // Already bound by a dot's readback; no round trip is needed.
  if (body_.absorbedInto.count(o.results[0]))
    return agpu::Decision::emitted();
  const Value src = mlirValueOf(o.operands[0]);
  if (!src)
    return declined(o.name, "operand value was never recorded");
  const Value res = mlirValueOf(o.results[0]);
  if (!res)
    return declined(o.name, "result value was never recorded");
  auto srcTy = dyn_cast<RankedTensorType>(src.getType());
  auto resTy = dyn_cast<RankedTensorType>(res.getType());
  if (!srcTy || !resTy)
    return declined(o.name, "an operand is not a ranked tensor");

  // The dot reads through a convert used only by it. Elided here,
  // since dead-code analysis assumes a threadgroup scatter is
  // observed.
  if (res.getDefiningOp<gpu::ConvertLayoutOp>() && usedOnlyByDot(res)) {
    agpu::ValueNames alias;
    for (int64_t r = 0, n = registerCount(srcTy); r < n; ++r) {
      const am::Str *s = body_.sym.regAt(o.operands[0], (std::size_t)r);
      if (!s)
        break;
      alias.push_back(*s);
    }
    if (!alias.empty()) {
      aliasValue(o.operands[0], o.results[0], std::move(alias));
      return agpu::Decision::emitted();
    }
  }

  if (reshapeKeepsRegisters(res.getDefiningOp())) {
    const int64_t regs = registerCount(srcTy);
    const Ready ready =
        readyForCounted(o, 0, 1, regs, "a source register was never bound");
    if (!ready.ok())
      return ready.why;
    agpu::ValueNames names;
    for (int64_t r = 0; r < regs; ++r) {
      names.push_back(ready.ops[0].at(r));
      inheritOffset(o.operands[0], r, o.results[0], r);
    }
    aliasValue(o.operands[0], o.results[0], std::move(names));
    return agpu::Decision::emitted();
  }

  // A rename needs the layouts to agree for every thread.
  // Scoped to convert_layout: a square transpose is same-shape with
  // an interchangeable layout but still moves (i,j) to (j,i).
  if (res.getDefiningOp<gpu::ConvertLayoutOp>() &&
      srcTy.getShape() == resTy.getShape() &&
      !layouts_.interchangeable(srcTy, resTy))
    return emitRedistribute(o, srcTy, resTy);

  // A transpose whose two layouts are the same is still data
  // movement, which the comparison above can't see.
  if (auto tr = res.getDefiningOp<triton::TransOp>())
    return emitRedistribute(o, srcTy, resTy, tr.getOrder());

  const int64_t srcRegs = layouts_.registerCount(srcTy);
  const int64_t resRegs = layouts_.registerCount(resTy);
  const bool isReshape = (bool)res.getDefiningOp<triton::ReshapeOp>();
  int expandAxis = -1;
  if (auto ex = res.getDefiningOp<triton::ExpandDimsOp>())
    expandAxis = (int)ex.getAxis();

  // Composed LinearLayout::invertAndCompose rebind: resolves pure
  // in-register rebinds across all lanes & warps without lane-0 enumeration.
  std::vector<int> fromReg;
  bool mapped = false;
  if (!isReshape)
    mapped = composedRebind(layouts_, srcTy, resTy, expandAxis, fromReg);

  if (!mapped) {
    // Fallback for reshape (element-index flattening) and exotic replicated
    // layouts where a lane-0 map + cross-thread verification is needed.
    std::vector<agpu::RegCoord> srcCoords;
    srcCoords.reserve((std::size_t)srcRegs);
    for (int64_t r = 0; r < srcRegs; ++r) {
      const std::optional<int64_t> e = flatElemAt(srcTy, (int)r);
      srcCoords.push_back(e ? agpu::RegCoord{(int32_t)*e}
                            : agpu::RegCoord{-1 - (int32_t)r});
    }

    std::vector<agpu::RegCoord> resCoords;
    resCoords.reserve((std::size_t)resRegs);
    for (int64_t r = 0; r < resRegs; ++r) {
      const std::optional<int64_t> want =
          elemThroughShapeOp(res, srcTy, resTy, (int)r);
      if (!want)
        return declined(o.name, "cannot map a result register to a "
                                "source element");
      resCoords.push_back({(int32_t)*want});
    }

    const agpu::Rebind plan =
        agpu::rebind(resCoords, agpu::indexByCoord(srcCoords),
                     [](const agpu::RegCoord &rc, agpu::RegCoord &want) {
                       want = rc;
                       return true;
                     });

    if (!plan.complete() || !rebindAgreesAcrossThreads(srcTy, resTy, plan.from,
                                                       isReshape, expandAxis)) {
      if (isReshape || res.getDefiningOp<gpu::ConvertLayoutOp>())
        return emitRedistribute(o, srcTy, resTy);
      if (!plan.complete())
        return emitRedistribute(o, srcTy, resTy);
      return declined(o.name,
                      "shape op register mapping disagrees across lanes/warps");
    }
    fromReg = plan.from;
  }

  const Ready ready =
      readyForCounted(o, 0, 1, srcRegs, "a source register was never bound");
  if (!ready.ok())
    return ready.why;

  agpu::ValueNames names;
  for (int64_t r = 0; r < resRegs; ++r) {
    const int from = fromReg[(std::size_t)r];
    names.push_back(ready.ops[0].at(from));

    // A pointer register is a name and an offset.
    inheritOffset(o.operands[0], (int64_t)from, o.results[0], r);
  }
  body_.sym.bindRegs(o.results[0], std::move(names));
  propagateDeclared(o.operands[0], o.results[0]);
  inheritBasePointer(o.operands[0], o.results[0]);
  return agpu::Decision::emitted();
}

bool AgpuEmitter::interleaveCoordsOf(Value v,
                                     std::vector<agpu::RegCoord> &out) {
  auto ty = dyn_cast<RankedTensorType>(v.getType());
  if (!ty)
    return false;
  for (int64_t r = 0, n = registerCount(ty); r < n; ++r) {
    const std::optional<std::vector<int64_t>> c = registerCoordAt(ty, (int)r);
    if (!c)
      return false;
    agpu::RegCoord rc;
    for (int64_t d : *c)
      rc.push_back((int32_t)d);
    out.push_back(std::move(rc));
  }
  return true;
}

agpu::Decision AgpuEmitter::emitUnsplatOp(const agpu::OpView &o) {
  // Bound as a scalar.
  if (o.operands.size() != 1 || o.results.size() != 1)
    return declined("tt.unsplat", "unexpected operand or result count");
  const Ready ready =
      readyForCounted(o, 0, 1, 1, "the operand was never bound");
  if (!ready.ok())
    return ready.why;
  body_.sym.bindScalar(o.results[0], ready.ops[0].at(0));
  propagateDeclared(o.operands[0], o.results[0]);
  inheritOffset(o.operands[0], 0, o.results[0], 0);
  inheritBasePointer(o.operands[0], o.results[0]);
  return agpu::Decision::emitted();
}

// Two e2m1 values packed per i8, low nibble first along `axis`.
agpu::Decision AgpuEmitter::emitFp4ToFpOp(const agpu::OpView &o) {
  if (o.operands.size() != 1 || o.results.size() != 1)
    return declined("ttg.fp4_to_fp", "unexpected operand or result count");
  if (o.ints.empty())
    return declined("ttg.fp4_to_fp", "no axis attribute");

  const Value src = mlirValueOf(o.operands[0]);
  const Value res = mlirValueOf(o.results[0]);
  if (!src || !res)
    return declined("ttg.fp4_to_fp", "a value was never recorded");
  auto resTy = dyn_cast<RankedTensorType>(res.getType());
  if (!resTy)
    return declined("ttg.fp4_to_fp", "result is not a ranked tensor");
  const std::optional<agpu::ElemType> to = elemTypeOf(resTy.getElementType());
  if (!to)
    return declined("ttg.fp4_to_fp", "unsupported result element type");

  agpu::InterleaveFacts f;
  if (!interleaveCoordsOf(src, f.src) || !interleaveCoordsOf(res, f.dst))
    return declined("ttg.fp4_to_fp", "a register has no coordinate");

  const agpu::Fp4UnpackPlan plan = agpu::planFp4Unpack(f, (int)o.intAt(0));
  if (!plan.usable)
    return declined("ttg.fp4_to_fp",
                    "a result register has no source coordinate");

  agpu_.helpers.add(agpu::Helper::Fp4Unpack);
  const agpu::ConvertPlan narrowPlan =
      agpu::planConvert(agpu::f32(), *to, agpu::Rounding::Default);
  agpu_.helpers.require(narrowPlan);

  auto &c = agpu_.context();
  return emitPerRegister(
      o, (int64_t)plan.from.size(), *to, 'q', [&](int64_t r) {
        RegValue v;
        const agpu::Fp4Pick &pick = plan.from[(std::size_t)r];
        const am::Str *n =
            body_.sym.regAt(o.operands[0], (std::size_t)pick.reg);
        if (!n)
          return v;
        // The helper masks to four bits, so the high nibble only
        // needs a shift.
        am::Expr *byte = c.var(*n);
        if (pick.high)
          byte = c.binary(am::BinOp::Shr, byte, c.lit(4));
        am::Expr *val =
            c.call(agpu::helperName(agpu::Helper::Fp4Unpack), {byte});
        // The helper answers in f32; narrow via ConvertPlan so bf16 uses
        // __agpu_rtne_bfloat rather than raw (bfloat).
        if (!(*to == agpu::f32()))
          val = agpu::convertExpr(c, narrowPlan, val, *to);
        v.value = val;
        return v;
      });
}

agpu::Decision AgpuEmitter::emitJoinSplitOp(const agpu::OpView &o) {
  const bool isJoin = o.name == kJoin;
  if (isJoin ? (o.operands.size() != 2 || o.results.size() != 1)
             : (o.operands.size() != 1 || o.results.size() != 2))
    return declined(o.name, "unexpected operand or result count");

  const Value src = mlirValueOf(o.operands[0]);
  if (!src)
    return declined(o.name, "operand value was never recorded");

  agpu::InterleaveFacts f;
  if (!interleaveCoordsOf(src, f.src))
    return declined(o.name, "an operand register has no coordinate");

  // One result for a join, two for a split, each planned against the
  // same source coordinates.
  for (std::size_t k = 0; k < o.results.size(); ++k) {
    const Value res = mlirValueOf(o.results[k]);
    if (!res)
      return declined(o.name, "result value was never recorded");
    f.dst.clear();
    if (!interleaveCoordsOf(res, f.dst))
      return declined(o.name, "a result register has no coordinate");

    const agpu::InterleavePlan plan =
        isJoin ? agpu::planJoinFrom(f) : agpu::planSplitFrom(f, (int)k);
    if (!plan.usable)
      return agpu::interleaveDecision(plan);

    const agpu::ValueNames *lhs = body_.sym.namesOf(o.operands[0]);
    const agpu::ValueNames *rhs =
        isJoin ? body_.sym.namesOf(o.operands[1]) : lhs;
    if (!lhs || !rhs)
      return declined(o.name, "an operand was never bound");

    agpu::ValueNames names = agpu::interleaveNames(plan, *lhs, *rhs);
    if (names.empty())
      return declined(o.name, "a source register was never bound");
    // Normalize if either operand in a join was widened to f32 while the other
    // was not; otherwise propagate declaredFor cleanly.
    if (isJoin && declaredOf(o.operands[0]) != declaredOf(o.operands[1])) {
      for (std::size_t r = 0; r < plan.from.size(); ++r) {
        const agpu::ValueId srcId =
            plan.from[r].first == 0 ? o.operands[0] : o.operands[1];
        names[r] = inIrType(srcId, names[r]);
      }
      body_.declaredFor.erase(o.results[k]);
    } else {
      propagateDeclared(o.operands[0], o.results[k]);
    }
    body_.sym.bindRegs(o.results[k], std::move(names));
  }
  return agpu::Decision::emitted();
}

} // namespace mlir::triton::applegpu::bridge
