// Elementwise, comparison, select, negate, math and cast handlers.
#include "AgpuEmitter.h"
#include "AgpuEnums.h"
#include "AgpuOpTables.h"

#include "agpu/emit/EmitConvert.h"
#include "agpu/emit/EmitElementwise.h"

namespace mlir::triton::applegpu::bridge {

namespace am = agpu::msl;

namespace {

bool isSubnormalConstant(Value v) {
  while (v)
    if (auto sp = v.getDefiningOp<SplatOp>())
      v = sp.getSrc();
    else
      break;
  FloatAttr f;
  if (v && matchPattern(v, m_Constant(&f)))
    return f.getValue().isDenormal();
  DenseFPElementsAttr d;
  if (v && matchPattern(v, m_Constant(&d)) && d.isSplat())
    return d.getSplatValue<APFloat>().isDenormal();
  return false;
}

} // namespace

static constexpr std::string_view kLibdeviceFmaAsm = "agpu.fma.ftz";
static constexpr llvm::StringRef kReflectFtzAttr(agpu::kReflectFtzAttr);

am::Str AgpuEmitter::castTo(const agpu::ElemType &from,
                            const agpu::ElemType &to, const am::Str &src) {
  am::Context &mc = agpu_.context();
  const agpu::ConvertPlan p =
      agpu::planConvert(from, to, agpu::Rounding::Default);
  agpu_.helpers.require(p);
  const am::Str name = "p" + src + "_" + std::to_string(body_.tempSeq++);
  cur_->push_back(mc.declStmt(agpu::mslTypeOf(to), name,
                              agpu::convertExpr(mc, p, mc.var(src), to)));
  return name;
}

am::Str AgpuEmitter::inIrType(agpu::ValueId v, const am::Str &declared) {
  const auto it = body_.declaredFor.find(v);
  if (it == body_.declaredFor.end())
    return declared;
  const agpu::ElemType *ir = elemOf(v);
  if (!ir || it->second == *ir)
    return declared;
  return castTo(it->second, *ir, declared);
}

std::optional<AgpuEmitter::NarrowedBits>
AgpuEmitter::narrowedBitsSource(const agpu::OpView &o,
                                const agpu::ElemType &from,
                                const agpu::ElemType &to) {
  if (from.kind != agpu::ElemType::Kind::Float || from.bits != 16 ||
      to.kind != agpu::ElemType::Kind::Float || to.bits != 16 || from == to)
    return std::nullopt;

  const Value fromV = mlirValueOf(o.operands[0]);
  if (!fromV)
    return std::nullopt;
  auto trunc = fromV.getDefiningOp<arith::TruncFOp>();
  if (!trunc)
    return std::nullopt;

  const agpu::ValueId srcId = idOf(trunc.getIn());
  const agpu::ElemType *srcElem = elemOf(srcId);
  if (!srcElem || !(*srcElem == agpu::f32()) ||
      !(declaredOf(srcId) == agpu::f32()))
    return std::nullopt;

  const agpu::ConvertPlan p =
      agpu::planConvert(*srcElem, from, agpu::Rounding::Default);
  const std::optional<agpu::Helper> h = agpu::narrowIntHelperFor(p);
  if (!h)
    return std::nullopt;

  Operand src(body_.sym, srcId, registersHeldBy(o.results[0]));
  if (!src.ok())
    return std::nullopt;
  return NarrowedBits{src, *h};
}

agpu::Decision AgpuEmitter::emitReinterpretCast(const agpu::OpView &o,
                                                const Ready &ready,
                                                const Operand &a,
                                                agpu::ElemType from,
                                                agpu::ElemType to) {
  am::Context &mc = agpu_.context();
  // Held type: with the pointee type, ptr<i1>->ptr<i8> reads as a width
  // change.
  const Value fromV = mlirValueOf(o.operands[0]);
  const Value toV = mlirValueOf(o.results[0]);
  if (fromV)
    if (const std::optional<agpu::ElemType> h = heldTypeFor(fromV))
      from = *h;
  if (toV)
    if (const std::optional<agpu::ElemType> h = heldTypeFor(toV))
      to = *h;

  const am::Type toTy = agpu::mslTypeOf(to);
  const bool fromPtr = from.isPointer();
  const bool toPtr = to.isPointer();

  // Rename only when the MSL spellings truly agree (not merely equal element
  // stride: aliasing device float* as device int* causes type errors on
  // subsequent stores/atomics/subscripts). A pointer's address is not in its
  // register name, so offsets are inherited too.
  if (agpu::mslTypeOf(from) == toTy) {
    agpu::ValueNames names;
    for (int64_t r = 0; r < ready.regs; ++r)
      names.push_back(a.at(r));
    body_.sym.bindRegs(o.results[0], std::move(names));
    propagateDeclared(o.operands[0], o.results[0]);

    if (toPtr) {
      for (int64_t r = 0; r < ready.regs; ++r)
        inheritOffset(o.operands[0], r, o.results[0], r);
      inheritBasePointer(o.operands[0], o.results[0]);
    }
    return agpu::Decision::emitted();
  }

  // Offsets count elements, so they survive a cast of the shared base when the
  // element width does.
  if (fromPtr && toPtr && fromV && toV) {
    const std::optional<agpu::ElemType> fp = elemTypeOf(fromV.getType());
    const std::optional<agpu::ElemType> tp = elemTypeOf(toV.getType());
    const am::Str *base = body_.sym.uniformNameOf(o.operands[0]);
    if (base && fp && tp && agpu::byteWidthOf(*fp) == agpu::byteWidthOf(*tp)) {
      const am::Str name = nameFor('b', o.results[0], 0);
      cur_->push_back(
          mc.declStmt(toTy, name, mc.cast(toTy, mc.var(am::Str(*base)))));
      body_.sym.bindRegs(o.results[0],
                         agpu::ValueNames((std::size_t)ready.regs, name));
      for (int64_t r = 0; r < ready.regs; ++r)
        inheritOffset(o.operands[0], r, o.results[0], r);
      inheritBasePointer(o.operands[0], o.results[0]);
      return agpu::Decision::emitted();
    }
  }

  // Metal has no as_type between an integer and a pointer. Both are 64
  // bits, so a value cast loses nothing.
  if (fromPtr || toPtr) {
    if (toPtr)
      markBasePointer(o.results[0]);
    return emitPerRegister(o, ready.regs, to, 'b', [&](int64_t r) {
      RegValue v;
      am::Expr *addr = fromPtr ? addressAt(o.operands[0], r) : nullptr;
      v.value = mc.cast(toTy, addr ? mc.addrOf(addr) : mc.var(a.at(r)));
      return v;
    });
  }

  if (from.bits != to.bits)
    return declined(o.name, "reinterpret between different widths");

  // AGX3 widens a float-to-float as_type at its source type, converting the
  // bits it was asked to reinterpret. Where the source is a narrowing with an
  // integer-returning helper, call that one and bitcast its ushort.
  if (const std::optional<NarrowedBits> nb = narrowedBitsSource(o, from, to)) {
    agpu_.helpers.add(nb->helper);
    const am::Str fn = agpu::helperName(nb->helper);
    return emitPerRegister(o, ready.regs, to, 'b', [&](int64_t r) {
      RegValue v;
      v.value = mc.bitcast(toTy, mc.call(fn, {mc.var(nb->src.at(r))}));
      return v;
    });
  }

  return emitPerRegister(o, ready.regs, to, 'b', [&](int64_t r) {
    RegValue v;
    v.value = mc.bitcast(toTy, mc.var(inIrType(o.operands[0], a.at(r))));
    return v;
  });
}

agpu::Decision
AgpuEmitter::emitConvertCast(const agpu::OpView &o, const Ready &ready,
                             const Operand &a, const agpu::ElemType &from,
                             const agpu::ElemType &to,
                             const agpu::ElemType &fromDeclared) {
  am::Context &mc = agpu_.context();
  agpu::Rounding rounding = agpu::Rounding::Default;
  if (o.name == kFpToFp && !o.ints.empty())
    rounding = roundingFor(o.intAt(0));

  const agpu::ConvertPlan p = agpu::planConvert(from, to, rounding);
  const agpu::Decision d = agpu::convertDecision(p);
  if (!d.ok())
    return d;

  if (p.kind == agpu::ConvertKind::None) {
    agpu::ValueNames names;
    for (int64_t r = 0; r < ready.regs; ++r)
      names.push_back(a.at(r));
    body_.sym.bindRegs(o.results[0], std::move(names));
    propagateDeclared(o.operands[0], o.results[0]);
    return agpu::Decision::emitted();
  }

  // arith.extsi from i1 sign-extends true to all-ones (-1), not +1.
  // In MSL, `(int)(bool)true` produces +1.
  if (from.kind == agpu::ElemType::Kind::Int && from.bits == 1 &&
      !from.isUnsigned && to.kind == agpu::ElemType::Kind::Int && to.bits > 1) {
    const am::Type toTy = agpu::mslTypeOf(to);
    am::Expr *minusOne = to.bits < 32 ? (am::Expr *)mc.cast(toTy, mc.lit(-1))
                                      : (am::Expr *)mc.lit(-1, toTy);
    am::Expr *zero = to.bits < 32 ? (am::Expr *)mc.cast(toTy, mc.lit(0))
                                  : (am::Expr *)mc.lit(0, toTy);
    return emitPerRegister(o, ready.regs, to, 'x', [&](int64_t r) {
      RegValue v;
      v.value = mc.ternary(mc.var(a.at(r)), minusOne, zero);
      return v;
    });
  }

  agpu_.helpers.require(p);

  return emitPerRegister(o, ready.regs, to, 'x', [&](int64_t r) {
    RegValue v;
    // Read at the promoted type first so extui zero-extends.
    am::Expr *src = mc.var(a.at(r));
    if (!(from == fromDeclared))
      src = mc.cast(agpu::mslTypeOf(from), src);
    v.value = agpu::convertExpr(mc, p, src, to);
    return v;
  });
}

agpu::Decision AgpuEmitter::emitCastOp(const agpu::OpView &o) {
  const CastName *cn = castFor(o.name);
  if (!cn)
    return agpu::Decision::notMine();

  const Ready ready = readyFor(o, 1);
  if (!ready.ok())
    return ready.why;
  const agpu::ElemType *fromP = elemOf(o.operands[0]);
  if (!fromP)
    return declined(o.name, "operand type was never recorded");

  const Operand &a = ready[0];

  // extui reads its source as unsigned; fptoui declares its result
  // unsigned.
  agpu::ElemType from = *fromP;
  if (cn->readsUnsigned)
    from.isUnsigned = true;
  agpu::ElemType to = ready.elem;
  if (cn->writesUnsigned)
    to.isUnsigned = true;

  if (cn->reinterpret)
    return emitReinterpretCast(o, ready, a, from, to);

  return emitConvertCast(o, ready, a, from, to, declaredOf(o.operands[0]));
}

agpu::Decision AgpuEmitter::emitMath3Op(const agpu::OpView &o) {
  am::Context &mc = agpu_.context();
  const Math3Name *m = math3For(o.name);
  if (!m)
    return declined(o.name, "no three-operand math row");
  const Ready ready = readyFor(o, 3);
  if (!ready.ok())
    return ready.why;
  const agpu::Decision d = agpu::checkMath3(m->fn, ready.elem);
  if (!d.ok())
    return d;
  const agpu::MathPolicy mp = mathPolicy();
  agpu_.helpers.require(m->fn, ready.elem, mp);

  const Operand &v0 = ready[0];
  const Operand &v1 = ready[1];
  const Operand &v2 = ready[2];

  const bool propagateNan = o.intAt(0, 0) != 0;

  return emitPerRegister(o, ready.regs, ready.elem, 'm', [&](int64_t r) {
    RegValue v;
    const am::Str n0 = inIrType(o.operands[0], v0.at(r));
    const am::Str n1 = inIrType(o.operands[1], v1.at(r));
    const am::Str n2 = inIrType(o.operands[2], v2.at(r));
    v.value = agpu::clampExpr(mc, m->fn, ready.elem, n0, mc.var(n1), mc.var(n2),
                              propagateNan, mp);
    return v;
  });
}

agpu::Decision AgpuEmitter::emitLibdeviceFmaOp(const agpu::OpView &o) {
  am::Context &mc = agpu_.context();
  const std::string_view tag = o.text;

  // 3-operand FMA honoring applegpu.reflect_ftz.
  if (tag == kLibdeviceFmaAsm) {
    const Ready ready = readyFor(o, 3);
    if (!ready.ok())
      return ready.why;
    const agpu::Decision d = agpu::checkMath3(agpu::MathFn3::Fma, ready.elem);
    if (!d.ok())
      return d;

    const Value res = mlirValueOf(o.results[0]);
    auto mod =
        res ? res.getDefiningOp()->getParentOfType<ModuleOp>() : ModuleOp();
    const bool ftz = mod && mod->hasAttr(kReflectFtzAttr);
    if (!ftz)
      agpu_.helpers.require(agpu::MathFn3::Fma, ready.elem);

    const Operand &v0 = ready[0];
    const Operand &v1 = ready[1];
    const Operand &v2 = ready[2];
    return emitPerRegister(o, ready.regs, ready.elem, 'm', [&](int64_t r) {
      RegValue v;
      const am::Str n0 = inIrType(o.operands[0], v0.at(r));
      const am::Str n1 = inIrType(o.operands[1], v1.at(r));
      const am::Str n2 = inIrType(o.operands[2], v2.at(r));
      v.value = agpu::mathExpr(mc, agpu::MathFn3::Fma, ready.elem, mc.var(n0),
                               mc.var(n1), mc.var(n2), !ftz);
      return v;
    });
  }

  // Native Metal 1-operand and 2-operand libdevice builtins (`agpu.math.*`).
  constexpr std::string_view kPrefix = "agpu.math.";
  if (tag.substr(0, kPrefix.size()) != kPrefix)
    return declined(o.name, "inline assembly has no MSL lowering");
  const std::string_view fn = tag.substr(kPrefix.size());

  // 1-operand float -> float math ops routed through `MathFn` / `mathExpr`.
  struct UnaryMath {
    std::string_view name;
    agpu::MathFn fn;
  };
  static constexpr UnaryMath kUnaryFloat[] = {
      {"exp10", agpu::MathFn::Exp10}, {"log10", agpu::MathFn::Log10},
      {"cbrt", agpu::MathFn::Cbrt},   {"tan", agpu::MathFn::Tan},
      {"tanh", agpu::MathFn::Tanh},   {"sinh", agpu::MathFn::Sinh},
      {"cosh", agpu::MathFn::Cosh},   {"asinh", agpu::MathFn::Asinh},
      {"acosh", agpu::MathFn::Acosh}, {"atanh", agpu::MathFn::Atanh},
      {"asin", agpu::MathFn::Asin},   {"acos", agpu::MathFn::Acos},
      {"atan", agpu::MathFn::Atan},   {"rint", agpu::MathFn::RoundEven},
      {"trunc", agpu::MathFn::Trunc},
  };
  for (const UnaryMath &b : kUnaryFloat) {
    if (fn != b.name)
      continue;
    const Ready ready = readyFor(o, 1);
    if (!ready.ok())
      return ready.why;
    const agpu::ElemType *opE = elemOf(o.operands[0]);
    if (!opE || opE->kind != agpu::ElemType::Kind::Float)
      return declined(o.name, "expected float operand for " + std::string(tag));
    const agpu::MathPolicy policy = mathPolicy();
    agpu_.helpers.require(b.fn, *opE, policy);
    if (ready.elem == agpu::bf16())
      agpu_.helpers.add(agpu::Helper::RtneBfloat);
    const Operand &a = ready[0];
    return emitPerRegister(o, ready.regs, ready.elem, 'm', [&](int64_t r) {
      RegValue v;
      am::Expr *arg = mc.var(inIrType(o.operands[0], a.at(r)));
      am::Expr *res = agpu::mathExpr(mc, b.fn, *opE, arg, policy);
      if (ready.elem != *opE)
        res = agpu::narrowMathResult(mc, ready.elem, res);
      v.value = res;
      return v;
    });
  }

  // 2-operand float -> float math ops routed through `MathFn2` / `mathExpr`.
  struct BinaryMath {
    std::string_view name;
    agpu::MathFn2 fn;
  };
  static constexpr BinaryMath kBinaryFloat[] = {
      {"atan2", agpu::MathFn2::Atan2},
      {"fmod", agpu::MathFn2::Fmod},
      {"copysign", agpu::MathFn2::Copysign},
  };
  for (const BinaryMath &b : kBinaryFloat) {
    if (fn != b.name)
      continue;
    const Ready ready = readyFor(o, 2);
    if (!ready.ok())
      return ready.why;
    const agpu::ElemType *opE = elemOf(o.operands[0]);
    if (!opE || opE->kind != agpu::ElemType::Kind::Float)
      return declined(o.name,
                      "expected float operands for " + std::string(tag));
    const agpu::MathPolicy policy = mathPolicy();
    agpu_.helpers.require(b.fn, *opE, false, policy);
    if (ready.elem == agpu::bf16())
      agpu_.helpers.add(agpu::Helper::RtneBfloat);
    const Operand &a = ready[0];
    const Operand &bOp = ready[1];
    return emitPerRegister(o, ready.regs, ready.elem, 'm', [&](int64_t r) {
      RegValue v;
      am::Expr *lhs = mc.var(inIrType(o.operands[0], a.at(r)));
      am::Expr *rhs = mc.var(inIrType(o.operands[1], bOp.at(r)));
      am::Expr *res = agpu::mathExpr(mc, b.fn, *opE, lhs, rhs, policy);
      if (ready.elem != *opE)
        res = agpu::narrowMathResult(mc, ready.elem, res);
      v.value = res;
      return v;
    });
  }

  // 1-operand float -> i32 signbit.
  if (fn == "signbit") {
    const Ready ready = readyFor(o, 1);
    if (!ready.ok())
      return ready.why;
    const agpu::ElemType *opE = elemOf(o.operands[0]);
    if (!opE || opE->kind != agpu::ElemType::Kind::Float)
      return declined(o.name, "expected float operand for agpu.math.signbit");
    const Operand &a = ready[0];
    return emitPerRegister(o, ready.regs, ready.elem, 'm', [&](int64_t r) {
      RegValue v;
      am::Expr *arg = mc.var(inIrType(o.operands[0], a.at(r)));
      if (*opE == agpu::bf16())
        arg = mc.cast(agpu::mslTypeOf(agpu::f32()), arg);
      v.value = mc.cast(agpu::mslTypeOf(ready.elem),
                        mc.call("metal::signbit", {arg}));
      return v;
    });
  }

  // 1-operand int (32-bit or 64-bit) -> i32 clz / popc.
  if (fn == "clz" || fn == "popc") {
    const Ready ready = readyFor(o, 1);
    if (!ready.ok())
      return ready.why;
    const agpu::ElemType *opE = elemOf(o.operands[0]);
    if (!opE || opE->kind != agpu::ElemType::Kind::Int)
      return declined(o.name, "expected int operand for " + std::string(tag));
    const char *mslFn = fn == "clz" ? "metal::clz" : "metal::popcount";
    const Operand &a = ready[0];
    return emitPerRegister(o, ready.regs, ready.elem, 'm', [&](int64_t r) {
      RegValue v;
      am::Expr *arg = mc.var(inIrType(o.operands[0], a.at(r)));
      v.value = mc.cast(agpu::mslTypeOf(ready.elem), mc.call(mslFn, {arg}));
      return v;
    });
  }

  return declined(o.name, "inline assembly has no MSL lowering");
}

agpu::Decision AgpuEmitter::emitMath2Op(const agpu::OpView &o) {
  am::Context &mc = agpu_.context();
  const Math2Name *m = math2For(o.name);
  if (!m)
    return agpu::Decision::notMine();

  const Ready ready = readyFor(o, 2);
  if (!ready.ok())
    return ready.why;
  const agpu::ElemType *operandP = elemOf(o.operands[0]);
  if (!operandP)
    return declined(o.name, "operand type was never recorded");

  // MLIR integers are signless; `arith.maxui` is what says to read this
  // one as unsigned.
  agpu::ElemType operand = *operandP;
  if (m->readsUnsigned)
    operand.isUnsigned = true;

  const agpu::Decision d = agpu::checkMath2(m->fn, operand);
  if (!d.ok())
    return d;

  const Operand &a = ready[0];
  const Operand &b = ready[1];
  const agpu::MathPolicy mp = mathPolicy();
  agpu_.helpers.require(m->fn, operand, m->propagateNan, mp);

  const bool promote = !(operand == *operandP);
  return emitPerRegister(o, ready.regs, operand, 'm', [&](int64_t r) {
    RegValue v;
    const am::Str ra = inIrType(o.operands[0], a.at(r));
    const am::Str rb = inIrType(o.operands[1], b.at(r));
    // MSL picks the overload from argument types, so the promotion must reach
    // the operands as well as the result declaration.
    const am::Str an = promote ? castTo(*operandP, operand, ra) : ra;
    const am::Str bn = promote ? castTo(*operandP, operand, rb) : rb;
    if (m->fn == agpu::MathFn2::Min || m->fn == agpu::MathFn2::Max) {
      v.value =
          agpu::minMaxExpr(mc, m->fn, operand, an, bn, m->propagateNan, mp);
      return v;
    }
    v.value = agpu::mathExpr(mc, m->fn, operand, mc.var(an), mc.var(bn), mp);
    return v;
  });
}

agpu::Decision AgpuEmitter::emitMath1Op(const agpu::OpView &o) {
  am::Context &mc = agpu_.context();
  agpu::MathFn fn;
  if (!mathFnFor(o.name, fn))
    return agpu::Decision::notMine();

  const Ready ready = readyFor(o, 1);
  if (!ready.ok())
    return ready.why;
  const agpu::ElemType *operandP = elemOf(o.operands[0]);
  if (!operandP)
    return declined(o.name, "operand type was never recorded");
  const agpu::Decision d = agpu::checkMath(fn, *operandP);
  if (!d.ok())
    return d;
  // erf, cbrt, sqrt (strict) and bfloat RTNE narrowing have prelude helpers.
  const agpu::MathPolicy mp = mathPolicy();
  agpu_.helpers.require(fn, *operandP, mp);

  const Operand &a = ready[0];

  if ((fn == agpu::MathFn::Sin || fn == agpu::MathFn::Cos) &&
      *operandP == agpu::f32())
    if (Operation *partner = sinCosPartner(o))
      return emitSinCos(o, fn, partner, a, ready.regs);

  const agpu::ElemType result = agpu::mathResultType(fn, *operandP);
  return emitPerRegister(o, ready.regs, result, 'm', [&](int64_t r) {
    RegValue v;
    const am::Str an = inIrType(o.operands[0], a.at(r));
    v.value = agpu::mathExpr(mc, fn, *operandP, mc.var(an), mp);
    return v;
  });
}

// The later sin or cos of the same value, when one sincos can emit both: same
// block and emitted in the same scope, so neither result is declared inside a
// predicated arm and read outside it.
Operation *AgpuEmitter::sinCosPartner(const agpu::OpView &o) {
  Operation *self = valueFor_[o.results[0]].getDefiningOp();
  if (!self)
    return nullptr;
  const llvm::StringRef other =
      self->getName().getStringRef() == "math.sin" ? "math.cos" : "math.sin";
  const auto scopeOf = [&](Operation *op) -> const void * {
    if (!body_.deferred.count(op))
      return nullptr;
    for (auto &entry : body_.predicated)
      for (const std::vector<Operation *> &cone : entry.second.cones)
        if (llvm::is_contained(cone, op))
          return &cone;
    return op;
  };
  for (Operation *u : self->getOperand(0).getUsers())
    if (u->getName().getStringRef() == other &&
        u->getBlock() == self->getBlock() && self->isBeforeInBlock(u) &&
        u->getResult(0).getType() == self->getResult(0).getType() &&
        !body_.absorbedOps.count(u) && scopeOf(u) == scopeOf(self))
      return u;
  return nullptr;
}

agpu::Decision AgpuEmitter::emitSinCos(const agpu::OpView &o, agpu::MathFn fn,
                                       Operation *partner, const Operand &a,
                                       int64_t regs) {
  am::Context &mc = agpu_.context();
  const Value other = partner->getResult(0);
  const agpu::ValueId otherId = idOf(other);
  valueFor_[otherId] = other;
  elemFor_[otherId] = agpu::f32();
  const agpu::ValueId sinId = fn == agpu::MathFn::Sin ? o.results[0] : otherId;
  const agpu::ValueId cosId = fn == agpu::MathFn::Sin ? otherId : o.results[0];
  const am::Type ty = agpu::mslTypeOf(agpu::f32());
  agpu::ValueNames sins, coss;
  for (int64_t r = 0; r < regs; ++r) {
    sins.push_back(nameFor('m', sinId, r));
    coss.push_back(nameFor('m', cosId, r));
    cur_->push_back(mc.declStmt(ty, coss.back(), nullptr));
    cur_->push_back(
        mc.declStmt(ty, sins.back(),
                    mc.call("metal::precise::sincos",
                            {mc.var(a.at(r)), mc.var(coss.back())})));
  }
  body_.sym.bindRegs(sinId, std::move(sins));
  body_.sym.bindRegs(cosId, std::move(coss));
  body_.absorbedOps.insert(partner);
  return agpu::Decision::emitted();
}

agpu::Decision AgpuEmitter::emitNegateOp(const agpu::OpView &o) {
  am::Context &mc = agpu_.context();
  const Ready ready = readyFor(o, 1);
  if (!ready.ok())
    return ready.why;
  const Operand &a = ready[0];

  return emitPerRegister(o, ready.regs, ready.elem, 'n', [&](int64_t r) {
    RegValue v;
    v.value = mc.unary(am::UnOp::Neg, mc.var(inIrType(o.operands[0], a.at(r))));
    return v;
  });
}

agpu::Decision AgpuEmitter::emitSelectOp(const agpu::OpView &o) {
  am::Context &mc = agpu_.context();
  const Ready ready = readyFor(o, 3);
  if (!ready.ok())
    return ready.why;
  const Operand &c = ready[0];
  const Operand &t = ready[1];
  const Operand &f = ready[2];

  // Declared in the type the operands are held in. For a pointer,
  // ready.elem is the pointee type.
  const Value res = mlirValueOf(o.results[0]);
  const std::optional<agpu::ElemType> held =
      res ? heldTypeFor(res) : std::optional<agpu::ElemType>();
  const agpu::ElemType elem = held ? *held : ready.elem;

  if (elem.isPointer()) {
    const agpu::Decision d =
        emitPerRegister(o, ready.regs, elem, 's', [&](int64_t r) {
          RegValue v;
          am::Expr *tv = pointerExprAt(o.operands[1], r, t.at(r));
          am::Expr *fv = pointerExprAt(o.operands[2], r, f.at(r));
          if (tv && fv)
            v.value = mc.ternary(mc.var(c.at(r)), tv, fv);
          return v;
        });
    if (d.ok())
      markBasePointer(o.results[0]);
    return d;
  }

  return emitPerRegister(o, ready.regs, elem, 's', [&](int64_t r) {
    RegValue v;
    v.value =
        mc.ternary(mc.var(c.at(r)), mc.var(inIrType(o.operands[1], t.at(r))),
                   mc.var(inIrType(o.operands[2], f.at(r))));
    return v;
  });
}

agpu::Decision AgpuEmitter::emitCompareFOp(const agpu::OpView &o) {
  agpu::FCmp pred;
  if (!fcmpPredFor(o.intAt(0), pred))
    return declined(o.name, "unhandled float comparison predicate");

  const Ready ready = readyFor(o, 2);
  if (!ready.ok())
    return ready.why;
  const Operand &a = ready[0];
  const Operand &b = ready[1];

  const agpu::ElemType operand =
      elemOf(o.operands[0]) ? *elemOf(o.operands[0]) : ready.elem;
  const agpu::CompareBy by = agpu::compareByFor(operand, mathPolicy());
  agpu_.helpers.require(pred, by, o.operands[0] == o.operands[1]);

  return emitPerRegister(o, ready.regs, agpu::i1(), 'c', [&](int64_t r) {
    RegValue v;
    const am::Str an = inIrType(o.operands[0], a.at(r));
    const am::Str bn = inIrType(o.operands[1], b.at(r));
    v.value = agpu::fcmpExpr(agpu_.context(), pred, an, bn, by);
    return v;
  });
}

agpu::Decision AgpuEmitter::emitCompareOp(const agpu::OpView &o) {
  am::Context &mc = agpu_.context();
  agpu::EwOp ew;
  if (!cmpOpFor(o.name, o.intAt(0), ew))
    return declined(o.name, "unhandled comparison predicate");

  const Ready ready = readyFor(o, 2);
  if (!ready.ok())
    return ready.why;
  const agpu::ElemType *operandP = elemOf(o.operands[0]);
  if (!operandP)
    return declined(o.name, "operand type was never recorded");

  const Operand &a = ready[0];
  const Operand &b = ready[1];

  const agpu::EwTypes t = agpu::typesFor(ew, *operandP);
  return emitPerRegister(o, ready.regs, t.result, 'c', [&](int64_t r) {
    RegValue v;
    v.value = agpu::ewExpr(mc, ew, *operandP, mc.var(a.at(r)), mc.var(b.at(r)));
    return v;
  });
}

agpu::Decision AgpuEmitter::emitElementwiseOp(const agpu::OpView &o) {
  am::Context &mc = agpu_.context();
  agpu::EwOp ew;
  if (!ewOpFor(o.name, ew))
    return agpu::Decision::notMine();

  const Ready ready = readyFor(o, 2);
  if (!ready.ok())
    return ready.why;
  const Operand &a = ready[0];
  const Operand &b = ready[1];

  const agpu::ElemType operand =
      elemOf(o.operands[0]) ? *elemOf(o.operands[0]) : ready.elem;
  const agpu::MathPolicy mp = mathPolicy();
  agpu_.helpers.require(ew, operand, mp);

  // The hardware product with a subnormal constant is zero for every input.
  if (const std::optional<agpu::Helper> soft = agpu::softMulHelperFor(operand);
      ew == agpu::EwOp::Mul && soft &&
      (isSubnormalConstant(mlirValueOf(o.operands[0])) ||
       isSubnormalConstant(mlirValueOf(o.operands[1])))) {
    agpu_.helpers.add(*soft);
    return emitPerRegister(o, ready.regs, operand, 'e', [&](int64_t r) {
      RegValue v;
      v.value =
          mc.call(agpu::helperName(*soft), {mc.var(a.at(r)), mc.var(b.at(r))});
      return v;
    });
  }

  agpu::EwTypes t = agpu::typesFor(ew, operand);
  t.result = agpu::evalWidthFor(t.result);

  // Where the value is affine in a coordinate, emit register 0 and the
  // rest as literal deltas from it.
  {
    const auto uniform = [&](const Operand &x) {
      for (int64_t r = 1; r < ready.regs; ++r)
        if (x.at(r) != x.at(0))
          return false;
      return true;
    };
    const auto famOf = [&](std::size_t i) {
      const auto it = body_.affine.find(o.operands[i]);
      return it != body_.affine.end() ? it->second : agpu::AffineFamily{};
    };
    const auto constSplat = [&](std::size_t i, int64_t &out) {
      Value v = mlirValueOf(o.operands[i]);
      while (v)
        if (auto sp = v.getDefiningOp<SplatOp>())
          v = sp.getSrc();
        else
          break;
      APInt c;
      if (v && matchPattern(v, m_ConstantInt(&c))) {
        out = c.getSExtValue();
        return true;
      }
      DenseIntElementsAttr d;
      if (v && matchPattern(v, m_Constant(&d)) && d.isSplat()) {
        out = d.getSplatValue<APInt>().getSExtValue();
        return true;
      }
      return false;
    };

    const Value res = mlirValueOf(o.results[0]);
    auto rt =
        res ? dyn_cast<RankedTensorType>(res.getType()) : RankedTensorType();
    // Deltas are differences of registerCoordAt at lane 0; only valid
    // where register bases and runtime bases are disjoint.
    const bool foldable = rt && affineRegisterDeltas(rt, (int)ready.regs);
    agpu::AffineFamily fam;
    std::vector<int64_t> deltas;
    if ((ew == agpu::EwOp::RemS || ew == agpu::EwOp::RemU) && foldable) {
      [&] {
        Operation *op = res.getDefiningOp();
        if (!op)
          return;
        auto contig = op->getAttrOfType<DenseElementsAttr>("tt.contiguity");
        if (!contig || !contig.isSplat() || !uniform(b))
          return;
        std::vector<std::vector<int64_t>> coords;
        for (int64_t r = 0; r < ready.regs; ++r) {
          const std::optional<std::vector<int64_t>> c =
              registerCoordAt(rt, (int)r);
          if (!c)
            return;
          coords.push_back(*c);
        }
        const agpu::RemFold fold = agpu::planRemFold(
            coords,
            std::vector<int64_t>(rt.getShape().begin(), rt.getShape().end()),
            contig.getSplatValue<APInt>().getSExtValue());
        if (!fold.ok)
          return;
        fam = agpu::uniformFamily(rt.getRank());
        fam.scales[(std::size_t)fold.axis] = 1;
        deltas = fold.deltas;
      }();
    } else if (foldable) {
      int64_t ac = 0, bc = 0;
      const bool aC = constSplat(0, ac), bC = constSplat(1, bc);
      fam = agpu::foldFamily(ew, famOf(0), uniform(a), famOf(1), uniform(b),
                             aC ? &ac : nullptr, bC ? &bc : nullptr,
                             (int)rt.getRank());
      if (fam.ok() &&
          !scaledRegisterDeltas(rt, ready.regs, fam.scales, deltas)) {
        deltas.clear();
        fam = agpu::AffineFamily{};
      }
    }
    const bool anyDelta = [&] {
      for (int64_t d : deltas)
        if (d)
          return true;
      return false;
    }();
    if (fam.ok() && ready.regs > 1 && anyDelta) {
      body_.affine[o.results[0]] = fam;
      return emitPerRegister(o, ready.regs, t.result, 'e', [&](int64_t r) {
        RegValue v;
        if (r == 0) {
          v.value = agpu::ewExpr(mc, ew, operand, mc.var(a.at(0)),
                                 mc.var(b.at(0)), mp);
          return v;
        }
        v.value =
            mc.binary(am::BinOp::Add, mc.var(nameFor('e', o.results[0], 0)),
                      mc.lit(deltas[(std::size_t)r]));
        return v;
      });
    }
    if (fam.ok())
      body_.affine[o.results[0]] = fam;
  }

  return emitPerRegister(o, ready.regs, t.result, 'e', [&](int64_t r) {
    RegValue v;
    v.value =
        agpu::ewExpr(mc, ew, operand, mc.var(a.at(r)), mc.var(b.at(r)), mp);
    if (ready.regs == 1) {
      const Value res = mlirValueOf(o.results[0]);
      if (res && !clampPoison_.count(res))
        if (const auto it = clampOf_.find(res); it != clampOf_.end()) {
          v.value =
              mc.call(am::builtin::math::Min, {v.value, mc.lit(it->second)});
          body_.clampApplied.insert(res);
        }
    }
    return v;
  });
}

} // namespace mlir::triton::applegpu::bridge
