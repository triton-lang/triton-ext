// What a tt.dot is: its operands, its shape and the facts the planner reads.
#include "AgpuDotChain.h"
#include "AgpuEmitter.h"

namespace mlir::triton::applegpu::bridge {

namespace am = agpu::msl;

am::Str AgpuEmitter::derivedDevicePointer(const am::Str &base, am::Expr *offset,
                                          const agpu::ElemType &elem,
                                          am::Str name) {
  am::Context &mc = agpu_.context();
  const am::Type ptr = agpu::mslTypeOf(elem).pointerTo(am::AddrSpace::Device);
  cur_->push_back(
      mc.declStmt(ptr, name, mc.binary(am::BinOp::Add, mc.var(base), offset)));
  return name;
}

DotOperands AgpuEmitter::dotOperandsOf(const agpu::OpView &o) {
  DotOperands d;
  if (o.operands.size() < 3 || o.results.size() != 1) {
    d.why = declined("tt.dot", "expected 3 operands and 1 result, got " +
                                   std::to_string(o.operands.size()) + " and " +
                                   std::to_string(o.results.size()));
    return d;
  }

  triton::DotOp dotOp;
  if (const Value res = mlirValueOf(o.results[0])) {
    d.op = res.getDefiningOp();
    dotOp = dyn_cast_or_null<triton::DotOp>(d.op);
  }
  if (!dotOp) {
    d.why = declined("tt.dot", "an operand's type was never recorded");
    return d;
  }

  d.shape = dotShapeOf(dotOp);
  if (!d.shape.aTy || !d.shape.bTy || !d.shape.cTy) {
    d.why = declined("tt.dot", "an operand's type was never recorded");
    return d;
  }
  if (d.shape.cTy.getRank() < 2 || d.shape.cTy.getRank() > 3 ||
      d.shape.aTy.getRank() != d.shape.cTy.getRank() ||
      d.shape.bTy.getRank() != d.shape.cTy.getRank()) {
    d.why = declined("tt.dot", "operands are not 2-D or batched 3-D");
    return d;
  }

  const agpu::ValueId ops[2] = {o.operands[0], o.operands[1]};
  agpu::ValueId *stage[2] = {&d.aStage, &d.bStage};
  RankedTensorType *stageTy[2] = {&d.aStageTy, &d.bStageTy};
  for (int i = 0; i < 2; ++i) {
    *stage[i] = ops[i];
    *stageTy[i] = i == 0 ? d.shape.aTy : d.shape.bTy;

    const Value through = throughLayoutChange(mlirValueOf(ops[i]));
    auto ty = dyn_cast<RankedTensorType>(through.getType());
    if (!ty)
      continue;
    const agpu::ValueId id = idOf(through);
    if (body_.sym.regAt(id, 0)) {
      *stage[i] = id;
      *stageTy[i] = ty;
    }
  }

  // Where the result lands: a single-use convert_layout or a fused loop's
  // scf.yield may absorb the readback instead.
  d.cOut = o.results[0];
  d.cOutTy = d.shape.cTy;

  const bool fused = d.shape.cCarried &&
                     cachedDotPlan(d.op, d.shape).accumulatorsOutlivePass();

  // A fused dot's fragments start at zero, so its incoming C is the loop init.
  const Value fusedInit = fused ? fusedInitOf(d.shape.cCarried) : Value();
  const bool addsC =
      fused ? !zeroSplat(fusedInit) : !isZeroTensor(o.operands[2]);

  if (const Value landing = readbackLandingOf(d.shape, fused)) {
    d.cOut = idOf(landing);
    d.cOutTy = cast<RankedTensorType>(landing.getType());
  } else if (fused && d.shape.cCarried) {
    auto ty = dyn_cast<RankedTensorType>(d.shape.cCarried.getType());
    if (ty && (int)coordSourceOf(ty).dims.size() == ty.getRank() &&
        registerCoordAt(ty, 0) &&
        (!addsC || layoutsInterchangeable(d.shape.cTy, ty))) {
      d.cOut = idOf(d.shape.cCarried);
      d.cOutTy = ty;
    }
  }

  if (addsC) {
    const agpu::ValueId incoming = fused ? idOf(fusedInit) : o.operands[2];
    const Operand acc(body_.sym, incoming, registerCount(d.shape.cTy));
    if (!acc.ok()) {
      d.why =
          declined("tt.dot", "the incoming accumulator has no register names");
      return d;
    }
    for (int64_t r = 0; r < acc.registers(); ++r)
      d.cIn.push_back(acc.at(r));
  }
  return d;
}

bool AgpuEmitter::isZeroTensor(agpu::ValueId v) const {
  const auto it = constantFor_.find(v);
  if (it == constantFor_.end() || it->second.empty())
    return false;
  for (const ConstantValue &k : it->second) {
    if (!k.known)
      return false;
    if (k.isFloat ? k.f != 0.0 : k.i != 0)
      return false;
  }
  return true;
}

DotShape AgpuEmitter::dotShapeOf(triton::DotOp dot) const {
  DotShape d;
  d.aTy = dyn_cast<RankedTensorType>(dot.getA().getType());
  d.bTy = dyn_cast<RankedTensorType>(dot.getB().getType());
  d.cTy = dyn_cast<RankedTensorType>(dot.getC().getType());
  if (!d.aTy || !d.bTy || !d.cTy)
    return {};

  const std::optional<agpu::ElemType> aE = elemTypeOf(dot.getA().getType());
  const std::optional<agpu::ElemType> bE = elemTypeOf(dot.getB().getType());
  const std::optional<agpu::ElemType> cE = elemTypeOf(dot.getC().getType());
  if (!aE || !bE || !cE)
    return {};
  d.aElem = *aE;
  d.bElem = *bE;
  d.cElem = *cE;
  d.aDevice = deviceTileOf(dot.getA());
  d.bDevice = deviceTileOf(dot.getB());
  d.aShared = sharedTileOf(dot, dot.getA());
  d.bShared = sharedTileOf(dot, dot.getB());
  d.aRegsTy =
      dyn_cast<RankedTensorType>(throughLayoutChange(dot.getA()).getType());
  d.bRegsTy =
      dyn_cast<RankedTensorType>(throughLayoutChange(dot.getB()).getType());
  d.aRestagedEachTrip = directInvariantA_.count(dot.getOperation()) != 0;
  d.aSeedGranted = aSeedGranted_.count(dot.getOperation()) != 0;
  fillAccumulatorCarry(d, dot.getC(), dot.getResult());
  return d;
}

Value AgpuEmitter::readbackLandingOf(const DotShape &shape, bool fused) {
  if (!shape.cTy)
    return {};
  const Value resultVal = fused ? shape.cCarried : shape.cResult;
  if (!resultVal)
    return {};
  const Value landing = convertAfter(resultVal);
  auto ty = landing ? dyn_cast<RankedTensorType>(landing.getType())
                    : RankedTensorType();
  if (!ty || (int)coordSourceOf(ty).dims.size() != ty.getRank() ||
      !registerCoordAt(ty, 0))
    return {};
  // `cIn` is indexed by register in C's layout, so a readback that adds needs
  // an interchangeable layout.
  const bool addsC = fused ? !zeroSplat(fusedInitOf(shape.cCarried))
                           : !isZeroTensor(idOf(shape.cInput));
  if (addsC && !layoutsInterchangeable(shape.cTy, ty))
    return {};
  return landing;
}

RankedTensorType AgpuEmitter::renameLandingTypeOf(const DotShape &shape,
                                                  bool fused) {
  const Value landing = readbackLandingOf(shape, fused);
  if (!landing)
    return shape.cTy;
  const auto landTy = cast<RankedTensorType>(landing.getType());
  if (layoutsInterchangeable(shape.cTy, landTy))
    return landTy;
  return shuffleFor(shape.cTy, landTy).usable() ? shape.cTy : landTy;
}

agpu::DotFacts AgpuEmitter::dotFactsOf(const DotShape &shape) {
  agpu::DotFacts f;
  // A shape whose types were unreadable leaves M, N and K at zero, so the
  // facts read as unusable and no null type is dereferenced.
  if (!shape.aTy || !shape.bTy || !shape.cTy)
    return f;

  const int rank = shape.cTy.getRank();
  f.rank = rank;
  f.Bd = rank > 2 ? shape.cTy.getShape()[0] : 1;
  f.M = shape.cTy.getShape()[rank - 2];
  f.N = shape.cTy.getShape()[rank - 1];
  f.K = shape.aTy.getShape()[rank - 1];
  f.numWarps = numWarps();
  f.aElemBytes = agpu::byteWidthOf(shape.aElem);
  f.bElemBytes = agpu::byteWidthOf(shape.bElem);
  f.intAcc = shape.cElem.kind == agpu::ElemType::Kind::Int;
  f.carriedAcc = shape.accumulatorIsCarried();

  f.fusedAcc = shape.accumulatorOutlivesLoop();
  f.cInitNonzero = f.fusedAcc && !zeroSplat(fusedInitOf(shape.cCarried));
  f.aInPlace = (bool)shape.aShared;
  f.bInPlace = (bool)shape.bShared;
  // A row-bounded A is read per lane, which costs more than staging a tile
  // loaded afresh each trip; it pays only where staging would repeat the same
  // scatter every trip. The scalar integer dot reads by element, unbounded.
  f.aDirect = shape.aDevice.base && (!shape.aDevice.rowBound.present ||
                                     (shape.aRestagedEachTrip && !f.intAcc));
  f.bDirect = shape.bDevice.base && !shape.bDevice.rowBound.present;
  f.aRestagedEachTrip = shape.aRestagedEachTrip;
  const auto stageDims = [&](RankedTensorType ty) {
    return ty && ty.getEncoding() ? coordSourceOf(ty).dims
                                  : std::vector<agpu::LayoutBasis>{};
  };
  f.aStageDims = stageDims(shape.aRegsTy);
  f.bStageDims = stageDims(shape.bRegsTy);
  {
    const RankedTensorType renameTy = renameLandingTypeOf(shape, false);
    f.cDims = coordSourceOf(renameTy).dims;
    f.cRegs = registerCount(renameTy);
    if (f.fusedAcc) {
      const RankedTensorType fusedTy = renameLandingTypeOf(shape, true);
      f.fusedCDims = coordSourceOf(fusedTy).dims;
      f.fusedCRegs = registerCount(fusedTy);
    }
  }

  // `cElem` is the fp32 accumulator. The tensor behind the store window may
  // be narrower and the pointee's width decides whether a direct
  // simdgroup_store type-checks.
  const std::optional<agpu::ElemType> cStored =
      shape.cDevice.base ? elemTypeOf(shape.cDevice.base.getType())
                         : std::nullopt;
  if (cStored)
    f.cElemBytes = agpu::byteWidthOf(*cStored);

  // Spellability is checked here because the direct drain has no fallback
  // arm: a name missing at the drain declines the kernel. Checked at the
  // dot's own site (the K loop when C is carried): names computed after the
  // loop are not bound yet when the dot inside it emits.
  Operation *const drainSite =
      shape.cCarried ? shape.cCarried.getDefiningOp() : shape.cStore;
  const auto spelled = [&](Value v) {
    return !v || (drainSite && willHaveScalarName(v, drainSite));
  };
  const auto boundSpelled = [&](const AxisBound &b) {
    return !b.present || !b.limit || spelled(b.limit);
  };
  const auto splatSpelled = [&](Value splat) {
    return !splat || spelled(splat);
  };
  const auto windowSpelled = [&](const DrainAddend &a) {
    return spelled(a.window.base) &&
           llvm::all_of(a.window.baseOffsets, spelled) &&
           spelled(a.window.rowStartModVal) &&
           (a.form == DrainAddend::Form::Row ||
            a.form == DrainAddend::Form::Col || spelled(a.window.rowStride));
  };
  const auto stepSpelled = [&](const DrainStepFact &sf) -> bool {
    switch (sf.kind) {
    case DrainStepFact::Operand::None:
      return true;
    case DrainStepFact::Operand::Splat:
      return splatSpelled(sf.splat);
    case DrainStepFact::Operand::Window:
      return windowSpelled(sf.addend);
    case DrainStepFact::Operand::AccChain:
      return llvm::all_of(sf.branch, [&](const DrainBranchLinkFact &l) {
        switch (l.kind) {
        case DrainBranchLinkFact::Operand::None:
          return true;
        case DrainBranchLinkFact::Operand::Splat:
          return splatSpelled(l.splat);
        case DrainBranchLinkFact::Operand::Window:
          return windowSpelled(l.addend);
        }
        return false;
      });
    }
    return false;
  };
  const bool uniformBoundsSpelled = llvm::all_of(
      shape.cUniformBounds,
      [&](const WindowBounds::UniformBound &ub) { return spelled(ub.start); });
  const bool cDrainSpelled =
      (!shape.cDevice.base ||
       (spelled(shape.cDevice.base) && spelled(shape.cDevice.rowStride) &&
        llvm::all_of(shape.cDevice.baseOffsets, spelled) &&
        spelled(shape.cDevice.rowStart) &&
        spelled(shape.cDevice.rowStartModVal) &&
        spelled(shape.cDevice.colStart))) &&
      boundSpelled(shape.cRowBound) && boundSpelled(shape.cColBound) &&
      spelled(shape.cUniformGuard) && uniformBoundsSpelled &&
      llvm::all_of(shape.cSteps, stepSpelled);

  // `spelled` reads bindings, which only accumulate, so this answer moves as
  // emission proceeds. The first ask is scanPool's, before any binding
  // exists, and its answer is pinned here so the clamps the scan records and
  // the drain the dot takes cannot disagree. Pinning the scan's answer is
  // sound because bindings only accumulate: a scan-time true never turns
  // false at the dot.
  // Sub-fragment static overhang (`raggedM`/`raggedN`) is not clipped by
  // `cRowBound`/`cColBound`, so MLIR direct stores require whole-fragment
  // tiles; runtime bounds are passed to `DotPlan` via `cBounded` so
  // `edgeScratchFor` reserves per-warp scratch for edge tiles.
  const bool direct =
      shape.cStore && cStored && cDrainSpelled && !f.raggedM() && !f.raggedN();
  f.cDirect = shape.cStore &&
              cDirectOf_.try_emplace(shape.cStore, direct).first->second;
  f.cBounded = shape.cRowBound.present || shape.cColBound.present;
  const bool aSeedFloat = shape.aElem == agpu::f32() ||
                          shape.aElem == agpu::f16() ||
                          shape.aElem == agpu::bf16();
  if (shape.aRegsTy && aSeedFloat && shape.aElem == shape.bElem) {
    f.aDims = coordSourceOf(shape.aRegsTy).dims;
    f.aRegs = registerCount(shape.aRegsTy);
  }
  f.aSeedGranted = shape.aSeedGranted;
  f.rollK = rollK_;
  f.cInitContinues = f.cInitNonzero && initContinues(shape, f);
  return f;
}

bool AgpuEmitter::initContinues(const DotShape &shape,
                                const agpu::DotFacts &f) {
  const Value init = fusedInitOf(shape.cCarried);
  triton::DotOp from = fusedDotBehind(init);
  if (!from || !init.hasOneUse())
    return false;
  const DotShape fromShape = dotShapeOf(from);
  if (!fromShape.aTy)
    return false;
  agpu::DotFacts seeded = f;
  seeded.cInitContinues = true;
  return fragmentsCarryOver(agpu_.planFor(dotFactsOf(fromShape)),
                            agpu_.planFor(seeded));
}

} // namespace mlir::triton::applegpu::bridge
