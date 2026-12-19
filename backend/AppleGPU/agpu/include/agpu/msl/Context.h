// Context.h - node arena and builder. Owns every node and hands out raw
// pointers. The builder folds integer constants as it goes.
#ifndef AGPU_MSL_CONTEXT_H
#define AGPU_MSL_CONTEXT_H

#include "Ast.h"

#include <cstddef>
#include <deque>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace agpu::msl {

class Context {
public:
  Context() = default;
  Context(const Context &) = delete;
  Context &operator=(const Context &) = delete;
  ~Context() {
    for (std::size_t i = dtors_.size(); i-- > 0;)
      dtors_[i].fn(dtors_[i].ptr);
  }
  // ── types ───────────────────────────────────────────────────────────────
  static Type i32() { return Type::scalar(Scalar::I32); }
  static Type u32() { return Type::scalar(Scalar::U32); }
  static Type f32() { return Type::scalar(Scalar::F32); }
  static Type boolTy() { return Type::scalar(Scalar::Bool); }

  // ── expressions ─────────────────────────────────────────────────────────

  VarRef *var(std::string name) { return make<VarRef>(std::move(name)); }

  Literal *lit(int64_t v, Type t = i32()) {
    auto *l = make<Literal>();
    l->form = Literal::Form::Int;
    l->intValue = v;
    l->type = std::move(t);
    return l;
  }
  Literal *litHex(int64_t v, Type t = u32()) {
    Literal *l = lit(v, std::move(t));
    l->hex = true;
    return l;
  }
  Literal *litF(double v, Type t = f32()) {
    auto *l = make<Literal>();
    l->form = Literal::Form::Float;
    l->floatValue = v;
    l->type = std::move(t);
    return l;
  }
  Literal *litNull(Type t) {
    auto *l = make<Literal>();
    l->form = Literal::Form::Null;
    l->type = std::move(t);
    return l;
  }
  Literal *litBool(bool v) {
    auto *l = make<Literal>();
    l->form = Literal::Form::Bool;
    l->intValue = v ? 1 : 0;
    l->type = boolTy();
    return l;
  }

  // Null means "no condition" throughout the emitters.
  Expr *allOf(Expr *a, Expr *b) {
    if (!a)
      return b;
    if (!b)
      return a;
    return binary(BinOp::LAnd, a, b);
  }

  Expr *binary(BinOp op, Expr *lhs, Expr *rhs) {
    if (auto *f = foldBinary(op, lhs, rhs))
      return f;
    if (Expr *s = simplifyBinary(op, lhs, rhs))
      return s;
    return make<Binary>(op, lhs, rhs);
  }

  Expr *add(Expr *a, Expr *b) { return binary(BinOp::Add, a, b); }
  Expr *mul(Expr *a, Expr *b) { return binary(BinOp::Mul, a, b); }

  Expr *chain(BinOp op, const std::vector<Expr *> &parts) {
    if (parts.empty())
      return lit(0);
    Expr *e = parts.front();
    for (std::size_t i = 1; i < parts.size(); ++i)
      e = binary(op, e, parts[i]);
    return e;
  }

  Expr *unary(UnOp op, Expr *e) { return make<Unary>(op, e); }
  Expr *ternary(Expr *c, Expr *t, Expr *f) { return make<Ternary>(c, t, f); }
  Expr *cast(Type to, Expr *e) { return make<Cast>(std::move(to), e); }
  Expr *cast(Type to, Expr *e, Cast::Style s) {
    return make<Cast>(std::move(to), e, s);
  }
  Expr *bitcast(Type to, Expr *e) {
    return make<Cast>(std::move(to), e, Cast::Style::Bits);
  }
  Expr *construct(Type to, Expr *e) {
    return make<Cast>(std::move(to), e, Cast::Style::Functional);
  }
  Expr *subscript(Expr *b, Expr *i) { return make<Subscript>(b, i); }
  Expr *member(Expr *b, std::string f) { return make<Member>(b, std::move(f)); }
  Expr *deref(Expr *e) { return make<Deref>(e); }
  Expr *addrOf(Expr *e) {
    if (e->kind == ExprKind::Deref)
      return static_cast<Deref *>(e)->operand;
    return make<AddrOf>(e);
  }

  Call *call(std::string callee, SmallVec<Expr *, 4> args) {
    return make<Call>(std::move(callee), std::move(args));
  }

  // `f<half>(...)`, for a callee whose type parameter appears only in its
  // return type.
  Call *call(std::string callee, SmallVec<Str, 2> targs,
             SmallVec<Expr *, 4> args) {
    Call *c = call(std::move(callee), std::move(args));
    c->templateArgs = std::move(targs);
    return c;
  }

  // ── statements ──────────────────────────────────────────────────────────

  Decl *declStmt(Type t, std::string n, Expr *init = nullptr) {
    return make<Decl>(std::move(t), std::move(n), init);
  }
  ArrayDecl *arrayDecl(Type elem, std::string n, SmallVec<Expr *, 4> init) {
    auto *d =
        make<ArrayDecl>(std::move(elem), std::move(n), (int64_t)init.size());
    d->init = std::move(init);
    return d;
  }
  ArrayDecl *arrayDecl(Type elem, std::string n, int64_t count) {
    return make<ArrayDecl>(std::move(elem), std::move(n), count);
  }
  Assign *assign(Expr *target, Expr *value) {
    return make<Assign>(target, value);
  }
  Assign *assignOp(BinOp op, Expr *target, Expr *value) {
    auto *a = make<Assign>(target, value);
    a->compound = true;
    a->compoundOp = op;
    return a;
  }
  ExprStmt *exprStmt(Expr *e) { return make<ExprStmt>(e); }
  Break *breakStmt() { return make<Break>(); }
  Continue *continueStmt() { return make<Continue>(); }
  Barrier *barrier(Barrier::Scope s = Barrier::Scope::Threadgroup) {
    return make<Barrier>(s);
  }
  // Must not merge with an adjacent barrier, e.g. the pair around a
  // double-buffer swap.
  Barrier *hardBarrier(Barrier::Scope s = Barrier::Scope::Threadgroup) {
    auto *b = make<Barrier>(s);
    b->hard = true;
    return b;
  }
  Return *returnStmt(Expr *v = nullptr) {
    auto *r = make<Return>();
    r->value = v;
    return r;
  }
  Return *returnStructStmt(SmallVec<Expr *, 4> fields) {
    auto *r = make<Return>();
    r->structFields = std::move(fields);
    return r;
  }

  If *ifStmt(Expr *cond, Block thenBody) {
    return make<If>(cond, std::move(thenBody));
  }
  If *ifElse(Expr *cond, Block thenBody, Block elseBody) {
    auto *n = make<If>(cond, std::move(thenBody));
    n->elseBody = std::move(elseBody);
    return n;
  }

  enum class GuardFold {
    Always,  // no condition, or a literal true: run unconditionally
    Never,   // a literal false: the body is unreachable
    Runtime, // a real test
  };

  static GuardFold foldGuard(Expr *cond) {
    if (!cond)
      return GuardFold::Always;
    if (auto *l = asLiteral(cond); l && l->form == Literal::Form::Bool)
      return l->intValue ? GuardFold::Always : GuardFold::Never;
    return GuardFold::Runtime;
  }

  // A null condition means "always".
  Stmt *guarded(Expr *cond, Stmt *s) {
    switch (foldGuard(cond)) {
    case GuardFold::Always:
      return s;
    case GuardFold::Never:
      return nullptr; // drop the body
    case GuardFold::Runtime:
      break;
    }
    return ifStmt(cond, Block{s});
  }

  // A null condition splices the statements in unguarded, with no scope
  // wrapped around them.
  void guardedInto(Block &into, Expr *cond, Block body) {
    switch (foldGuard(cond)) {
    case GuardFold::Always:
      for (Stmt *s : body)
        into.push_back(s);
      return;
    case GuardFold::Never:
      return; // the body is unreachable
    case GuardFold::Runtime:
      into.push_back(ifStmt(cond, std::move(body)));
      return;
    }
  }

  For *forStmt(Stmt *init, Expr *cond, Stmt *step, Block body) {
    return make<For>(init, cond, step, std::move(body));
  }
  While *whileStmt(Expr *cond, Block body) {
    return make<While>(cond, std::move(body));
  }
  Scope *scope(Block body) { return make<Scope>(std::move(body)); }
  StateMachine *stateMachine(std::string stateVar, int64_t entry = 0) {
    auto *m = make<StateMachine>();
    m->stateVar = std::move(stateVar);
    m->entry = entry;
    return m;
  }
  Function *function() { return make<Function>(); }
  StructDecl *structDecl() { return make<StructDecl>(); }

  static bool intScalarInfo(const Type &t, unsigned &bits, bool &isUnsigned) {
    if (t.form() != Type::Form::Scalar)
      return false;
    switch (t.scalarKind()) {
    case Scalar::I8:
      bits = 8;
      isUnsigned = false;
      return true;
    case Scalar::U8:
      bits = 8;
      isUnsigned = true;
      return true;
    case Scalar::I16:
      bits = 16;
      isUnsigned = false;
      return true;
    case Scalar::U16:
      bits = 16;
      isUnsigned = true;
      return true;
    case Scalar::I32:
      bits = 32;
      isUnsigned = false;
      return true;
    case Scalar::U32:
      bits = 32;
      isUnsigned = true;
      return true;
    case Scalar::I64:
      bits = 64;
      isUnsigned = false;
      return true;
    case Scalar::U64:
      bits = 64;
      isUnsigned = true;
      return true;
    default:
      return false;
    }
  }

  static int64_t wrapInt(uint64_t v, unsigned bits, bool isUnsigned) {
    const uint64_t mask =
        bits == 64 ? ~uint64_t(0) : ((uint64_t(1) << bits) - 1);
    const uint64_t low = v & mask;
    if (isUnsigned || bits == 64)
      return static_cast<int64_t>(low);
    const uint64_t sign = uint64_t(1) << (bits - 1);
    return static_cast<int64_t>((low ^ sign) - sign);
  }

  // Exact two's-complement / unsigned evaluation of integer binary ops at `t`.
  // Returns false on division/rem by zero, signed MIN / -1, out-of-range shift,
  // or unsupported op. Sets `isBoolOut` true for comparisons.
  static bool evalIntBinary(BinOp op, int64_t lhs, int64_t rhs, const Type &t,
                            int64_t &out, bool &isBoolOut) {
    unsigned bits = 0;
    bool isUnsigned = false;
    if (!intScalarInfo(t, bits, isUnsigned))
      return false;
    const uint64_t mask =
        bits == 64 ? ~uint64_t(0) : ((uint64_t(1) << bits) - 1);
    const uint64_t ux = static_cast<uint64_t>(lhs) & mask;
    const uint64_t uy = static_cast<uint64_t>(rhs) & mask;
    const int64_t sx = wrapInt(ux, bits, false);
    const int64_t sy = wrapInt(uy, bits, false);
    const int64_t smin = static_cast<int64_t>(~uint64_t(0) << (bits - 1));
    isBoolOut = false;
    const auto retInt = [&](uint64_t v) {
      out = wrapInt(v, bits, isUnsigned);
      return true;
    };
    const auto retBool = [&](bool v) {
      out = v ? 1 : 0;
      isBoolOut = true;
      return true;
    };
    switch (op) {
    case BinOp::Add:
      return retInt(ux + uy);
    case BinOp::Sub:
      return retInt(ux - uy);
    case BinOp::Mul:
      return retInt(ux * uy);
    case BinOp::Div:
      if (isUnsigned)
        return uy ? retInt(ux / uy) : false;
      if (sy == 0 || (sy == -1 && sx == smin))
        return false;
      return retInt(static_cast<uint64_t>(sx / sy));
    case BinOp::Rem:
      if (isUnsigned)
        return uy ? retInt(ux % uy) : false;
      if (sy == 0 || (sy == -1 && sx == smin))
        return false;
      return retInt(static_cast<uint64_t>(sx % sy));
    case BinOp::And:
      return retInt(ux & uy);
    case BinOp::Or:
      return retInt(ux | uy);
    case BinOp::Xor:
      return retInt(ux ^ uy);
    case BinOp::Shl: {
      if ((!isUnsigned && sy < 0) || uy >= bits)
        return false;
      return retInt(ux << static_cast<unsigned>(uy));
    }
    case BinOp::Shr: {
      if ((!isUnsigned && sy < 0) || uy >= bits)
        return false;
      return isUnsigned ? retInt(ux >> static_cast<unsigned>(uy))
                        : retInt(static_cast<uint64_t>(
                              sx >> static_cast<unsigned>(uy)));
    }
    case BinOp::Eq:
      return retBool(isUnsigned ? ux == uy : sx == sy);
    case BinOp::Ne:
      return retBool(isUnsigned ? ux != uy : sx != sy);
    case BinOp::Lt:
      return retBool(isUnsigned ? ux < uy : sx < sy);
    case BinOp::Le:
      return retBool(isUnsigned ? ux <= uy : sx <= sy);
    case BinOp::Gt:
      return retBool(isUnsigned ? ux > uy : sx > sy);
    case BinOp::Ge:
      return retBool(isUnsigned ? ux >= uy : sx >= sy);
    default:
      return false;
    }
  }

  static bool evalBoolBinary(BinOp op, bool a, bool b, bool &out) {
    switch (op) {
    case BinOp::And:
    case BinOp::LAnd:
      out = a && b;
      return true;
    case BinOp::Or:
    case BinOp::LOr:
      out = a || b;
      return true;
    case BinOp::Xor:
    case BinOp::Ne:
      out = a != b;
      return true;
    case BinOp::Eq:
      out = a == b;
      return true;
    case BinOp::Lt:
      out = a < b;
      return true;
    case BinOp::Le:
      out = a <= b;
      return true;
    case BinOp::Gt:
      out = a > b;
      return true;
    case BinOp::Ge:
      out = a >= b;
      return true;
    default:
      return false;
    }
  }

  std::size_t nodeCount() const { return nodeCount_; }

private:
  struct Dtor {
    void *ptr;
    void (*fn)(void *);
  };

  static constexpr std::size_t kSlabBytes = 16 * 1024;

  void *allocBytes(std::size_t size, std::size_t align) {
    const std::size_t a =
        align < alignof(std::max_align_t) ? alignof(std::max_align_t) : align;
    std::uintptr_t cur = reinterpret_cast<std::uintptr_t>(slabCur_);
    std::uintptr_t aligned = (cur + a - 1) & ~(a - 1);
    std::byte *next = reinterpret_cast<std::byte *>(aligned) + size;
    if (!slabCur_ || next > slabEnd_) {
      const std::size_t need = size + a > kSlabBytes ? size + a : kSlabBytes;
      auto slab = std::make_unique<std::byte[]>(need);
      slabCur_ = slab.get();
      slabEnd_ = slabCur_ + need;
      slabs_.push_back(std::move(slab));
      cur = reinterpret_cast<std::uintptr_t>(slabCur_);
      aligned = (cur + a - 1) & ~(a - 1);
      next = reinterpret_cast<std::byte *>(aligned) + size;
    }
    slabCur_ = next;
    return reinterpret_cast<void *>(aligned);
  }

  template <class T, class... A> T *make(A &&...a) {
    void *mem = allocBytes(sizeof(T), alignof(T));
    T *raw = new (mem) T(std::forward<A>(a)...);
    if constexpr (!std::is_trivially_destructible_v<T>)
      dtors_.push_back({raw, [](void *p) { static_cast<T *>(p)->~T(); }});
    ++nodeCount_;
    return raw;
  }

  static Literal *asLiteral(Expr *e) {
    return e && e->kind == ExprKind::Literal ? static_cast<Literal *>(e)
                                             : nullptr;
  }

  static bool isPureExpr(const Expr *e) {
    if (!e)
      return true;
    switch (e->kind) {
    case ExprKind::VarRef:
    case ExprKind::Literal:
      return true;
    case ExprKind::Unary: {
      const auto *u = static_cast<const Unary *>(e);
      return u->op != UnOp::PreInc && isPureExpr(u->operand);
    }
    case ExprKind::Binary: {
      const auto *b = static_cast<const Binary *>(e);
      return isPureExpr(b->lhs) && isPureExpr(b->rhs);
    }
    case ExprKind::Ternary: {
      const auto *t = static_cast<const Ternary *>(e);
      return isPureExpr(t->cond) && isPureExpr(t->whenTrue) &&
             isPureExpr(t->whenFalse);
    }
    case ExprKind::Cast:
      return isPureExpr(static_cast<const Cast *>(e)->operand);
    case ExprKind::Member:
      return isPureExpr(static_cast<const Member *>(e)->base);
    default:
      return false;
    }
  }

  Expr *foldBinary(BinOp op, Expr *lhs, Expr *rhs) {
    Literal *a = asLiteral(lhs), *b = asLiteral(rhs);
    if (!a || !b)
      return nullptr;
    if (a->form != Literal::Form::Int || b->form != Literal::Form::Int)
      return nullptr;
    if (!(a->type == b->type))
      return nullptr;
    int64_t out = 0;
    bool isBool = false;
    if (!evalIntBinary(op, a->intValue, b->intValue, a->type, out, isBool))
      return nullptr;
    return isBool ? static_cast<Expr *>(litBool(out != 0))
                  : static_cast<Expr *>(lit(out, a->type));
  }

  Expr *simplifyBinary(BinOp op, Expr *lhs, Expr *rhs) {
    Literal *a = asLiteral(lhs), *b = asLiteral(rhs);
    auto isI32 = [](Literal *l, int64_t v) {
      return l && l->form == Literal::Form::Int &&
             l->type.form() == Type::Form::Scalar &&
             l->type.scalarKind() == Scalar::I32 && l->intValue == v;
    };
    auto isBool = [](Literal *l, bool v) {
      return l && l->form == Literal::Form::Bool && (l->intValue != 0) == v;
    };
    switch (op) {
    case BinOp::Add:
      if (isI32(a, 0))
        return rhs;
      if (isI32(b, 0))
        return lhs;
      return nullptr;
    case BinOp::Sub:
      if (isI32(b, 0))
        return lhs;
      return nullptr;
    case BinOp::Mul:
      if (isI32(a, 1))
        return rhs;
      if (isI32(b, 1))
        return lhs;
      if (isI32(a, 0) && isPureExpr(rhs))
        return lit(0, a->type);
      if (isI32(b, 0) && isPureExpr(lhs))
        return lit(0, b->type);
      return nullptr;
    case BinOp::Div:
      if (isI32(b, 1))
        return lhs;
      return nullptr;
    case BinOp::Shl:
    case BinOp::Shr:
      if (isI32(b, 0))
        return lhs;
      return nullptr;
    case BinOp::Or:
    case BinOp::Xor:
      if (isI32(a, 0))
        return rhs;
      if (isI32(b, 0))
        return lhs;
      return nullptr;
    case BinOp::And:
      if (isI32(a, 0) && isPureExpr(rhs))
        return lit(0, a->type);
      if (isI32(b, 0) && isPureExpr(lhs))
        return lit(0, b->type);
      return nullptr;
    case BinOp::LAnd:
      if (isBool(a, true))
        return rhs;
      if (isBool(b, true))
        return lhs;
      return nullptr;
    case BinOp::LOr:
      if (isBool(a, false))
        return rhs;
      if (isBool(b, false))
        return lhs;
      return nullptr;
    default:
      return nullptr;
    }
  }

  std::vector<std::unique_ptr<std::byte[]>> slabs_;
  std::byte *slabCur_ = nullptr;
  std::byte *slabEnd_ = nullptr;
  std::vector<Dtor> dtors_;
  std::size_t nodeCount_ = 0;
};

} // namespace agpu::msl

#endif // AGPU_MSL_CONTEXT_H
