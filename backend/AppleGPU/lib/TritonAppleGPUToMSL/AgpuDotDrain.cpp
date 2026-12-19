// The direct C drain: turning DrainStepFact (Values) into DrainStep (names),
// and the device pointers the drain stores through.
#include "AgpuDotChain.h"
#include "AgpuEmitter.h"

namespace mlir::triton::applegpu::bridge {

namespace am = agpu::msl;

static am::Expr *windowRowStartExpr(am::Context &c, const am::Str &name,
                                    int64_t mod,
                                    const am::Str *modName = nullptr,
                                    bool wideIndex = false) {
  am::Expr *e = c.var(name);
  if (modName)
    e = c.binary(am::BinOp::Rem, e, c.var(*modName));
  else if (mod)
    e = c.binary(am::BinOp::Rem, e, c.lit(mod));
  if (wideIndex)
    e = c.cast(am::Type::scalar(am::Scalar::I64), e);
  return e;
}

agpu::Decision AgpuEmitter::baseOffsetExpr(const DeviceTile &t,
                                           const char *which, am::Expr *&out) {
  am::Context &mc = agpu_.context();
  out = nullptr;
  // A scalar addptr binds to its base's name and keeps the offset aside.
  if (const auto off = body_.offsetOf.find({idOf(t.base), 0});
      off != body_.offsetOf.end())
    out = mc.var(off->second.name);
  for (Value bo : t.baseOffsets) {
    if (!bo)
      continue;
    const am::Str *n = body_.sym.scalarName(idOf(bo));
    if (!n)
      return declined("tt.dot",
                      std::string(which) + "'s window base offset has no name");
    out = out ? mc.binary(am::BinOp::Add, out, mc.var(*n)) : mc.var(*n);
  }
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::strideOf(const DeviceTile &t, const char *which,
                                     agpu::Stride &out) {
  if (!t.rowStride) {
    out = agpu::Stride(t.rowStrideK);
    return agpu::Decision::emitted();
  }
  const am::Str *n = body_.sym.scalarName(idOf(t.rowStride));
  if (!n)
    return declined("tt.dot",
                    std::string(which) + "'s window row stride has no name");
  out = agpu::Stride::runtime(*n);
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::readOperandDirect(
    const DeviceTile &tile, const agpu::ElemType &elem, Value operandVal,
    const char *which, const char *ptrTag, agpu::OperandSource &out) {
  const am::Str *base = body_.sym.scalarName(idOf(tile.base));
  if (!base)
    return declined("tt.dot",
                    std::string(which) +
                        " is device-resident but its base has no name");
  const agpu::Decision strideOk = strideOf(tile, which, out.leadingDim);
  if (!strideOk.ok())
    return strideOk;

  out.buffer = *base;
  out.space = am::AddrSpace::Device;
  out.transpose = tile.transposed;

  // Window starting past the tensor corner: point one fresh pointer at it, so
  // the offset does not enter every fragment load.
  am::Expr *baseOff = nullptr;
  if (const agpu::Decision d = baseOffsetExpr(tile, which, baseOff); !d.ok())
    return d;

  if (baseOff || tile.rowStart || tile.colStart) {
    am::Expr *off = baseOff;
    if (tile.rowStart) {
      const am::Str *rs = body_.sym.scalarName(idOf(tile.rowStart));
      if (!rs)
        return declined("tt.dot", std::string(which) +
                                      "'s window row offset has no name");
      const am::Str *modName = nullptr;
      if (tile.rowStartModVal) {
        modName = body_.sym.scalarName(idOf(tile.rowStartModVal));
        if (!modName)
          return declined("tt.dot", std::string(which) +
                                        "'s window row modulus has no name");
      }
      am::Expr *rowVal = windowRowStartExpr(
          agpu_.context(), *rs, tile.rowStartMod, modName, tile.wideIndex);
      am::Expr *row = tile.transposed
                          ? rowVal
                          : out.leadingDim.scale(agpu_.context(), rowVal);
      off = off ? agpu_.context().binary(am::BinOp::Add, off, row) : row;
    }
    if (tile.colStart) {
      const am::Str *cs = body_.sym.scalarName(idOf(tile.colStart));
      if (!cs)
        return declined("tt.dot", std::string(which) +
                                      "'s window column offset has no name");
      am::Expr *colVal = agpu_.context().var(*cs);
      if (tile.wideIndex)
        colVal =
            agpu_.context().cast(am::Type::scalar(am::Scalar::I64), colVal);
      am::Expr *col = tile.transposed
                          ? out.leadingDim.scale(agpu_.context(), colVal)
                          : colVal;
      off = off ? agpu_.context().binary(am::BinOp::Add, off, col) : col;
    }
    out.buffer = derivedDevicePointer(
        *base, off, elem, std::string(ptrTag) + std::to_string(body_.dotSeq));
    out.space = am::AddrSpace::Device;
  }

  // Counted from the window's first row, which the pointer above starts at.
  const AxisBound &bound = tile.rowBound;
  if (bound.present) {
    am::Context &mc = agpu_.context();
    const am::Str *l =
        bound.limit ? body_.sym.scalarName(idOf(bound.limit)) : nullptr;
    if (bound.limit && !l)
      return declined("tt.dot",
                      std::string(which) + "'s row bound has no name");
    const am::Str *rs =
        tile.rowStart ? body_.sym.scalarName(idOf(tile.rowStart)) : nullptr;
    if (tile.rowStart && !rs)
      return declined("tt.dot",
                      std::string(which) + "'s window row offset has no name");
    const auto fromWindow = [&](am::Expr *row) -> am::Expr * {
      if (rs)
        return mc.binary(am::BinOp::Sub, row, mc.var(*rs));
      return row;
    };
    const bool wideBound = (bound.limit && elemOf(idOf(bound.limit)) &&
                            elemOf(idOf(bound.limit))->bits > 32) ||
                           (tile.rowStart && elemOf(idOf(tile.rowStart)) &&
                            elemOf(idOf(tile.rowStart))->bits > 32);
    const am::Type idxTy =
        wideBound ? am::Type::scalar(am::Scalar::I64) : am::Context::i32();
    const auto limitTyped = [&]() -> am::Expr * {
      if (l)
        return mc.var(*l);
      return mc.lit(bound.constant, idxTy);
    };
    out.wideBound = wideBound;
    out.rowsLeft = "rows" + std::string(which) + std::to_string(body_.dotSeq);
    out.lastRow = "last" + std::string(which) + std::to_string(body_.dotSeq);
    cur_->push_back(mc.declStmt(idxTy, out.rowsLeft, fromWindow(limitTyped())));
    cur_->push_back(mc.declStmt(
        idxTy, out.lastRow,
        fromWindow(
            mc.call(am::builtin::math::Max,
                    {mc.binary(am::BinOp::Sub, limitTyped(), mc.lit(1, idxTy)),
                     mc.lit(0, idxTy)}))));
    out.fill = tile.fill;

    auto load = throughLayoutChange(operandVal).getDefiningOp<triton::LoadOp>();
    const agpu::PtrDims dims =
        load ? ptrDimsOf(load.getPtr(), elem) : agpu::PtrDims{};
    out.pairAligned =
        dims.size() == 2 && dims[1].alignment % 2 == 0 &&
        dims[1].contiguity % 2 == 0 &&
        (elem == agpu::f32() || elem == agpu::f16() || elem == agpu::bf16());
  }
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::resolveDrainSteps(const DotOperands &ops,
                                              agpu::DotInputs &in) {
  // Resolve one folded operand to names the drain can spell. Format splat
  // constants in the step's own compute element (so an f32 epilogue step does
  // not truncate its constant to a narrowed f16/bf16 store type).
  const auto resolveOperand = [&](const auto &sf, agpu::ElemType opElem,
                                  agpu::DrainOperand &od) -> agpu::Decision {
    using K = std::decay_t<decltype(sf.kind)>;
    switch (sf.kind) {
    default:
      break;
    case K::Splat: {
      if (!sf.splat) {
        od.kind = agpu::DrainOperand::Kind::Splat;
        od.splat = agpu_.context().litF(sf.splatConst, mslTypeOf(opElem));
        break;
      }
      const am::Str *n = body_.sym.scalarName(idOf(sf.splat));
      if (!n)
        return declined("tt.dot",
                        "a folded operand's scalar has no emitted name");
      od.kind = agpu::DrainOperand::Kind::Splat;
      od.splat = agpu_.context().var(*n);
      break;
    }
    case K::Window: {
      const am::Str *base = body_.sym.scalarName(idOf(sf.addend.window.base));
      if (!base)
        return declined("tt.dot",
                        "a folded operand's base pointer has no name");
      od.base = *base;

      // A memo declared f32 over a half operand rounds differently than the
      // un-memoised arm, so read the pointee's element once, here.
      const std::optional<agpu::ElemType> oe =
          elemTypeOf(sf.addend.window.base.getType());
      if (!oe)
        return declined("tt.dot", "a folded operand's element is unreadable");
      od.elem = *oe;

      am::Expr *opBaseOff = nullptr;
      if (const agpu::Decision d =
              baseOffsetExpr(sf.addend.window, "a folded operand", opBaseOff);
          !d.ok())
        return d;
      od.baseOffset = opBaseOff;
      od.transposed = sf.addend.window.transposed;
      switch (sf.addend.form) {
      case DrainAddend::Form::Row:
        od.kind = agpu::DrainOperand::Kind::Row;
        break;
      case DrainAddend::Form::Col:
        od.kind = agpu::DrainOperand::Kind::Col;
        break;
      default:
        if (const agpu::Decision d =
                strideOf(sf.addend.window, "a folded operand", od.leadingDim);
            !d.ok())
          return d;
        od.kind = agpu::DrainOperand::Kind::Tile;
        break;
      }
      break;
    }
    }
    return agpu::Decision::emitted();
  };

  // A folded unary/binary may need a prelude helper (erf, divf, precise_divf,
  // bf16 min/max, bf16 RTNE). The op's own handler never runs once absorbed.
  const agpu::MathPolicy policy = mathPolicy();
  const auto requireHelperForName = [&](std::string_view name,
                                        agpu::ElemType stepElem) {
    agpu::MathFn fn;
    if (agpu::epilogueUnaryFnOf(name, fn))
      agpu_.helpers.require(fn, stepElem, policy);
    agpu::EpilogueBinOp bin;
    if (agpu::epilogueBinOpOf(name, bin)) {
      if (bin == agpu::EpilogueBinOp::PreciseDiv)
        agpu_.helpers.require(agpu::MathFn2::Divide, stepElem, false,
                              agpu::MathPolicy::Strict);
      else if (bin == agpu::EpilogueBinOp::Div)
        agpu_.helpers.require(agpu::MathFn2::Divide, stepElem, false, policy);
      agpu::MathFn2 mm;
      if (agpu::epilogueMinMaxOf(bin, mm)) {
        const bool propNan = bin == agpu::EpilogueBinOp::MaxPropagate ||
                             bin == agpu::EpilogueBinOp::MinPropagate;
        agpu_.helpers.require(mm, stepElem, propNan, policy);
        if (ops.shape.cDevice.base)
          if (const std::optional<agpu::ElemType> ce =
                  elemTypeOf(ops.shape.cDevice.base.getType()))
            agpu_.helpers.require(mm, *ce, propNan, policy);
      }
    }
  };
  const auto requireHelperFor = [&](Operation *op, agpu::ElemType stepElem) {
    const auto name = op->getName().getStringRef();
    requireHelperForName({name.data(), name.size()}, stepElem);
  };

  for (const DrainStepFact &sf : ops.shape.cSteps) {
    agpu::DrainStep step;
    step.op = sf.opOverride.empty() ? sf.op->getName().getStringRef().str()
                                    : sf.opOverride;
    step.resolvedOp = agpu::epilogueOpOf(step.op);
    step.roundBeforeTo = sf.roundBeforeTo;
    step.stepElem = sf.stepElem;
    if (sf.roundBeforeTo && *sf.roundBeforeTo == agpu::bf16())
      agpu_.helpers.add(agpu::Helper::RtneBfloat);
    requireHelperForName(step.op, sf.stepElem);
    if (sf.kind == DrainStepFact::Operand::AccChain) {
      step.operand.kind = agpu::DrainOperand::Kind::AccChain;
      step.branchBase = sf.branchBase;
      step.branchRounded = sf.branchRounded;
      for (const DrainBranchLinkFact &lf : sf.branch) {
        agpu::DrainBranchLink link;
        link.op = lf.op->getName().getStringRef().str();
        link.resolvedOp = agpu::epilogueOpOf(link.op);
        requireHelperFor(lf.op, agpu::f32());
        if (const agpu::Decision d =
                resolveOperand(lf, agpu::f32(), link.operand);
            !d.ok())
          return d;
        step.branch.push_back(std::move(link));
      }
    } else if (const agpu::Decision d =
                   resolveOperand(sf, sf.stepElem, step.operand);
               !d.ok()) {
      return d;
    }
    in.cSteps.push_back(step);
  }
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::resolveDirectCStore(const DotOperands &ops,
                                                const agpu::Plan &plan,
                                                agpu::DotInputs &in) {
  const am::Str *base = body_.sym.scalarName(idOf(ops.shape.cDevice.base));
  if (!base)
    return declined("tt.dot", "C's device window has no base name");
  if (const agpu::Decision d =
          strideOf(ops.shape.cDevice, "C", in.cStore.leadingDim);
      !d.ok())
    return d;
  in.cStore.base = *base;
  in.cStore.transposed = ops.shape.cDevice.transposed;
  if (const std::optional<agpu::ElemType> ce =
          elemTypeOf(ops.shape.cDevice.base.getType())) {
    in.cStore.elem = *ce;
    if (*ce == agpu::bf16())
      agpu_.helpers.add(agpu::Helper::RtneBfloat);
  }

  // Not a derived pointer: a fused drain stores after the loop this dot sits
  // in, outside any block declared here.
  if (const agpu::Decision d =
          baseOffsetExpr(ops.shape.cDevice, "C", in.cStore.baseOffset);
      !d.ok())
    return d;
  if (ops.shape.cDevice.rowStart) {
    const am::Str *rs = body_.sym.scalarName(idOf(ops.shape.cDevice.rowStart));
    if (!rs)
      return declined("tt.dot", "C's device window row offset has no name");
    const am::Str *modName = nullptr;
    if (ops.shape.cDevice.rowStartModVal) {
      modName = body_.sym.scalarName(idOf(ops.shape.cDevice.rowStartModVal));
      if (!modName)
        return declined("tt.dot", "C's device window row modulus has no name");
    }
    in.cStore.rowStart =
        windowRowStartExpr(agpu_.context(), *rs, ops.shape.cDevice.rowStartMod,
                           modName, ops.shape.cDevice.wideIndex);
  }
  if (ops.shape.cDevice.colStart) {
    const am::Str *cs = body_.sym.scalarName(idOf(ops.shape.cDevice.colStart));
    if (!cs)
      return declined("tt.dot", "C's device window column offset has no name");
    am::Expr *colVal = agpu_.context().var(*cs);
    if (ops.shape.cDevice.wideIndex)
      colVal = agpu_.context().cast(am::Type::scalar(am::Scalar::I64), colVal);
    in.cStore.colStart = colVal;
  }

  const auto boundExpr = [&](const AxisBound &b, am::Expr *&out) -> bool {
    if (!b.present)
      return true;
    if (!b.limit) {
      out = agpu_.context().lit(b.constant);
      return true;
    }
    const am::Str *n = body_.sym.scalarName(idOf(b.limit));
    if (n)
      out = agpu_.context().var(*n);
    return n != nullptr;
  };
  // A start scalar that took the licensed clamp needs no bound: the whole
  // window is already inside.
  const auto clamped = [&](Value start) {
    if (!start || clampPoison_.count(start) || !body_.clampApplied.count(start))
      return false;
    for (const WindowBounds::Clamp &cl : ops.shape.cClamps)
      if (cl.start == start)
        return true;
    return false;
  };
  const AxisBound cRow =
      clamped(ops.shape.cDevice.rowStart) ? AxisBound{} : ops.shape.cRowBound;
  const AxisBound cCol =
      clamped(ops.shape.cDevice.colStart) ? AxisBound{} : ops.shape.cColBound;
  if (!boundExpr(cRow, in.cStore.rowBound) ||
      !boundExpr(cCol, in.cStore.colBound))
    return declined("tt.dot", "the store's mask bound has no emitted name");
  in.cStore.tileRows = plan.facts.M;
  in.cStore.tileCols = plan.facts.N;
  in.cStore.mathPolicy = mathPolicy();
  if (plan.edgeScratchFits())
    in.cStore.edgeScratch = in.direct.poolE;

  am::Context &mc = agpu_.context();
  if (ops.shape.cUniformGuard) {
    const am::Str *g = body_.sym.scalarName(idOf(ops.shape.cUniformGuard));
    if (!g)
      return declined("tt.dot", "the store's uniform mask has no emitted name");
    in.cStore.uniformGuard = mc.var(*g);
  }
  for (const WindowBounds::UniformBound &ub : ops.shape.cUniformBounds) {
    const am::Str *s = body_.sym.scalarName(idOf(ub.start));
    if (!s)
      return declined("tt.dot",
                      "the store's tile bound start has no emitted name");
    am::Expr *cond = mc.binary(am::BinOp::Lt, mc.var(*s), mc.lit(ub.limit));
    in.cStore.uniformGuard = mc.allOf(in.cStore.uniformGuard, cond);
  }

  return resolveDrainSteps(ops, in);
}

} // namespace mlir::triton::applegpu::bridge
