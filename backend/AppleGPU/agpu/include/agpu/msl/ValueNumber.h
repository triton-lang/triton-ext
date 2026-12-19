// ValueNumber.h - one declaration per value.
//
// Registers that replicate or broadcast one element repeat each other's
// chains. A declaration whose value a name in scope already holds is dropped
// and its readers read that name; values are numbered through assignments.
#ifndef AGPU_MSL_VALUENUMBER_H
#define AGPU_MSL_VALUENUMBER_H

#include "Analysis.h"
#include "AstWalk.h"
#include "Builtins.h"
#include "Context.h"
#include "Printer.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace agpu::msl {

namespace detail {

inline const VarRef *baseVar(const Expr *e) {
  while (e && (e->kind == ExprKind::Subscript || e->kind == ExprKind::Member))
    e = e->kind == ExprKind::Subscript ? static_cast<const Subscript *>(e)->base
                                       : static_cast<const Member *>(e)->base;
  return e && e->kind == ExprKind::VarRef ? static_cast<const VarRef *>(e)
                                          : nullptr;
}

// Assigned, or reached through a reference argument, an address or `++`.
template <class F> void eachWritten(Stmt *s, F fn) {
  const auto args = [&](Expr *e) {
    forEachChildExpr(e, [&](Expr *c) {
      if (const VarRef *v = baseVar(c))
        fn(v->name);
    });
  };
  if (s->kind == StmtKind::Assign) {
    if (const VarRef *v = baseVar(static_cast<Assign *>(s)->target))
      fn(v->name);
  } else if (s->kind == StmtKind::ExprStmt) {
    Expr *e = static_cast<ExprStmt *>(s)->expr;
    if (e && e->kind == ExprKind::Call)
      args(e);
  }
  forEachOwnExpr(s, [&](Expr *own) {
    visitExprs(own, [&](Expr *e) {
      if (exprNodeMayWrite(e))
        args(e);
    });
  });
}

class ValueNumbering {
public:
  explicit ValueNumbering(const Block &body,
                          const std::vector<std::pair<Str, Type>> &params = {},
                          Context *ctx = nullptr)
      : c_(ctx), shared_(threadgroupNames(body)), changing_(shared_) {
    for (const auto &[name, ty] : params) {
      type_.try_emplace(name, ty);
      usedNames_.insert(name);
    }
    for (Stmt *top : body)
      visitStmts(
          top,
          [&](Stmt *s) {
            if (s->kind == StmtKind::Decl)
              usedNames_.insert(static_cast<const Decl *>(s)->name);
            else if (s->kind == StmtKind::ArrayDecl)
              usedNames_.insert(static_cast<const ArrayDecl *>(s)->name);
            eachWritten(s, [&](const Str &n) { changing_.insert(n); });
          },
          [&](Expr *e) {
            if (e->kind == ExprKind::VarRef)
              usedNames_.insert(static_cast<const VarRef *>(e)->name);
            if (e->kind == ExprKind::AddrOf) {
              visitExprs(static_cast<AddrOf *>(e)->operand, [&](Expr *sub) {
                if (sub->kind == ExprKind::VarRef) {
                  const Str &n = static_cast<VarRef *>(sub)->name;
                  addrTaken_.insert(n);
                  changing_.insert(n);
                }
              });
            }
          });
    // Immutable scalar/vector params hold their own value for the function's
    // whole scope so `int y = param * 1;` drops cleanly to `param`.
    for (const auto &[name, ty] : params) {
      const Type::Form form = ty.form();
      if (!changing_.count(name) &&
          (form == Type::Form::Scalar || form == Type::Form::Vector)) {
        const Id id = valueOf(name);
        holder_.emplace(id, name);
        holderId_.emplace(name, id);
      }
    }
  }

  void run(Block &body) {
    block(body);
    eraseStmts(body, dropped_);
    if (c_) {
      std::unordered_map<Str, Str> known;
      cseSubexprs(body, known);
    }
  }

private:
  using Id = std::uint32_t;

  struct ConstInt {
    int64_t val = 0;
    Type type = Context::i32();
  };

  struct Frame {
    std::vector<Id> held;
    std::vector<std::pair<Id, Str>> evicted;
    std::vector<std::pair<Str, std::optional<Str>>> aliased;
    std::vector<std::pair<Str, std::optional<Type>>> declared;
    std::vector<std::pair<Str, std::optional<ConstInt>>> constDeclared;
  };

  struct Reinterpreted {
    Id source;
    Type type;
  };

  Id fresh() { return next_++; }

  Id valueOf(const Str &name) {
    auto [it, added] = value_.try_emplace(name, 0);
    if (added)
      it->second = fresh();
    return it->second;
  }

  void forget(const Str &name) { value_[name] = fresh(); }

  const Str &spell(const Type &t) {
    for (const auto &[type, spelled] : spelled_)
      if (type == t)
        return spelled;
    std::ostringstream os;
    Printer(os).printType(t);
    return spelled_.emplace_back(t, os.str()).second;
  }

  bool plainValue(const Str &name) const {
    const auto t = type_.find(name);
    if (t == type_.end())
      return false;
    const Type::Form form = t->second.form();
    return form == Type::Form::Scalar || form == Type::Form::Vector;
  }

  void forgetAddrTaken() {
    for (const Str &n : addrTaken_)
      forget(n);
  }

  void evictHolder(const Str &name) {
    const auto it = holderId_.find(name);
    if (it == holderId_.end())
      return;
    const Id id = it->second;
    holderId_.erase(it);
    holder_.erase(id);
    frames_.back().evicted.emplace_back(id, name);
  }

  bool plainArgExpr(const Expr *a) const {
    bool ok = true;
    visitExprs(const_cast<Expr *>(a), [&](Expr *n) {
      if (!ok)
        return;
      switch (n->kind) {
      case ExprKind::VarRef:
        if (!plainValue(static_cast<const VarRef *>(n)->name))
          ok = false;
        return;
      case ExprKind::AddrOf:
      case ExprKind::Deref:
      case ExprKind::Subscript:
        ok = false;
        return;
      case ExprKind::Cast:
        if (static_cast<const Cast *>(n)->to.form() == Type::Form::Pointer)
          ok = false;
        return;
      default:
        return;
      }
    });
    return ok;
  }

  static bool mayExitBlock(Stmt *s) {
    bool exits = false;
    visitStmtsOnly(s, [&](Stmt *n) {
      if (n->kind == StmtKind::Break || n->kind == StmtKind::Continue ||
          n->kind == StmtKind::Return)
        exits = true;
    });
    return exits;
  }

  // False when `e` reads memory or changes state; a pointer argument would let
  // a call read memory.
  bool key(const Expr *e, Str &k, bool &lanes) {
    switch (e->kind) {
    case ExprKind::VarRef: {
      const Str &n = static_cast<const VarRef *>(e)->name;
      if (shared_.count(n))
        return false;
      k += 'v' + std::to_string(valueOf(n));
      return true;
    }
    case ExprKind::Literal: {
      const auto *l = static_cast<const Literal *>(e);
      std::uint64_t bits;
      std::memcpy(&bits, &l->floatValue, sizeof bits);
      k += 'l' + std::to_string((int)l->form) + ':' +
           std::to_string(l->intValue) + ':' + std::to_string(bits) +
           spell(l->type);
      return true;
    }
    case ExprKind::Unary: {
      const UnOp op = static_cast<const Unary *>(e)->op;
      if (op == UnOp::PreInc)
        return false;
      k += 'u' + std::to_string((int)op);
      break;
    }
    case ExprKind::Binary:
      k += 'b' + std::to_string((int)static_cast<const Binary *>(e)->op);
      break;
    case ExprKind::Ternary:
      k += 't';
      break;
    case ExprKind::Call: {
      const auto *c = static_cast<const Call *>(e);
      const CallEffect fx = callEffect(c->callee);
      if (fx == CallEffect::State)
        return false;
      for (const Expr *a : c->args)
        if (!plainArgExpr(a))
          return false;
      lanes = lanes || fx == CallEffect::Lanes;
      k += 'c' + c->callee;
      for (const Str &t : c->templateArgs)
        k += '<' + t;
      break;
    }
    case ExprKind::Member:
      k += 'm' + static_cast<const Member *>(e)->field;
      break;
    case ExprKind::Cast: {
      const auto *c = static_cast<const Cast *>(e);
      k += 'x' + std::to_string((int)c->style) + spell(c->to);
      break;
    }
    default:
      return false;
    }
    bool ok = true;
    k += '(';
    forEachChildExpr(const_cast<Expr *>(e), [&](Expr *c) {
      ok = ok && key(c, k, lanes);
      k += ',';
    });
    k += ')';
    return ok;
  }

  // A lane call answers for the lanes active where it runs, so it matches only
  // in its own block.
  Id valueFrom(const Type &type, const Expr *init, const Block &at) {
    if (init->kind == ExprKind::VarRef) {
      const Str &src = static_cast<const VarRef *>(init)->name;
      const auto t = type_.find(src);
      if (!shared_.count(src) && t != type_.end() && t->second == type)
        return valueOf(src);
    }
    const VarRef *bitsOf = nullptr;
    if (init->kind == ExprKind::Cast) {
      const auto *c = static_cast<const Cast *>(init);
      if (c->style == Cast::Style::Bits && c->operand->kind == ExprKind::VarRef)
        bitsOf = static_cast<const VarRef *>(c->operand);
    }
    if (bitsOf)
      if (const auto r = reinterpreted_.find(valueOf(bitsOf->name));
          r != reinterpreted_.end() && r->second.type == type)
        return r->second.source;

    Str k = spell(type) + '=';
    bool lanes = false;
    if (!key(init, k, lanes))
      return fresh();
    if (lanes)
      k += '@' + std::to_string(reinterpret_cast<std::uintptr_t>(&at)) + '#' +
           std::to_string(laneEpoch_);
    auto [it, added] = computed_.try_emplace(std::move(k), 0);
    if (added)
      it->second = fresh();
    if (bitsOf && plainValue(bitsOf->name))
      reinterpreted_.try_emplace(
          it->second,
          Reinterpreted{valueOf(bitsOf->name), type_.at(bitsOf->name)});
    return it->second;
  }

  // A read of a variable assigned more than once goes to the declaration
  // holding its current value, unless the expression writes its operands.
  void rename(Expr *e, bool forward) {
    visitExprs(e, [&](Expr *x) { forward = forward && !exprNodeMayWrite(x); });
    visitExprs(e, [&](Expr *x) {
      if (x->kind != ExprKind::VarRef)
        return;
      auto *v = static_cast<VarRef *>(x);
      if (const auto a = alias_.find(v->name); a != alias_.end()) {
        v->name = a->second;
        return;
      }
      if (!forward || !changing_.count(v->name) || shared_.count(v->name))
        return;
      if (const auto h = holder_.find(valueOf(v->name)); h != holder_.end())
        v->name = h->second;
    });
  }

  void renameOwn(Stmt *s, bool forward) {
    forEachOwnExpr(s, [&](Expr *e) { rename(e, forward); });
  }

  void alias(const Str &name, std::optional<Str> to) {
    const auto it = alias_.find(name);
    frames_.back().aliased.emplace_back(
        name,
        it == alias_.end() ? std::nullopt : std::optional<Str>(it->second));
    if (to)
      alias_[name] = *to;
    else if (it != alias_.end())
      alias_.erase(it);
  }

  bool holdsOneValue(const Decl &d) const {
    const Type::Form form = d.type.form();
    const AddrSpace as = d.type.addrSpace();
    return d.init && !changing_.count(d.name) &&
           (form == Type::Form::Scalar || form == Type::Form::Vector) &&
           (as == AddrSpace::None || as == AddrSpace::Thread);
  }

  static bool isScalarBool(const Type &t) {
    return t.form() == Type::Form::Scalar && t.scalarKind() == Scalar::Bool;
  }

  static bool isScalarIntOrBool(const Type &t) {
    unsigned bits = 0;
    bool isUnsigned = false;
    return isScalarBool(t) || Context::intScalarInfo(t, bits, isUnsigned);
  }

  static int64_t coerceConst(int64_t raw, const Type &dst) {
    if (isScalarBool(dst))
      return raw != 0 ? 1 : 0;
    unsigned bits = 0;
    bool isUnsigned = false;
    if (Context::intScalarInfo(dst, bits, isUnsigned))
      return Context::wrapInt(static_cast<uint64_t>(raw), bits, isUnsigned);
    return raw;
  }

  Expr *makeConstExpr(int64_t val, const Type &ty) const {
    if (isScalarBool(ty))
      return c_->litBool(val != 0);
    return c_->lit(coerceConst(val, ty), ty);
  }

  std::optional<ConstInt> knownConst(const Expr *e) const {
    if (!e)
      return std::nullopt;
    if (e->kind == ExprKind::Literal) {
      const auto *l = static_cast<const Literal *>(e);
      if (l->form == Literal::Form::Bool)
        return ConstInt{l->intValue != 0 ? 1 : 0, Context::boolTy()};
      if (l->form == Literal::Form::Int && isScalarIntOrBool(l->type))
        return ConstInt{coerceConst(l->intValue, l->type), l->type};
      return std::nullopt;
    }
    if (e->kind == ExprKind::VarRef) {
      const Str &n = static_cast<const VarRef *>(e)->name;
      if (const auto it = constInt_.find(n); it != constInt_.end())
        return it->second;
    }
    return std::nullopt;
  }

  std::optional<Type> exprScalarType(const Expr *e) const {
    if (!e)
      return std::nullopt;
    if (e->kind == ExprKind::Literal) {
      const auto *l = static_cast<const Literal *>(e);
      if (l->form == Literal::Form::Bool)
        return Context::boolTy();
      if (l->form == Literal::Form::Int)
        return l->type;
      return std::nullopt;
    }
    if (e->kind == ExprKind::VarRef) {
      const auto it = type_.find(static_cast<const VarRef *>(e)->name);
      if (it != type_.end() && it->second.form() == Type::Form::Scalar)
        return it->second;
    }
    if (e->kind == ExprKind::Cast) {
      const auto *cast = static_cast<const Cast *>(e);
      if (cast->to.form() == Type::Form::Scalar)
        return cast->to;
    }
    return std::nullopt;
  }

  bool isPureSide(const Expr *e) const {
    if (!e)
      return false;
    const ExprEffect fx = analyzeExpr(const_cast<Expr *>(e), &shared_);
    return !fx.mayWrite() && !fx.opaqueRead() && !fx.hasLaneCall &&
           !fx.touchesShared;
  }

  // Constant-fold and simplify integer/bool expressions when a Context is
  // available. Never alters floating-point semantics.
  Expr *simplifyExpr(Expr *e, const Type &dstType) const {
    if (!c_ || !e || !isScalarIntOrBool(dstType))
      return e;

    if (e->kind == ExprKind::Cast) {
      auto *cast = static_cast<Cast *>(e);
      if (cast->style == Cast::Style::Value && isScalarIntOrBool(cast->to)) {
        if (const auto inner = exprScalarType(cast->operand);
            inner && *inner == cast->to)
          return simplifyExpr(cast->operand, dstType);
        if (const auto k = knownConst(cast->operand))
          return makeConstExpr(k->val, cast->to);
        if (cast->operand->kind == ExprKind::Cast) {
          auto *innerCast = static_cast<Cast *>(cast->operand);
          if (innerCast->style == Cast::Style::Value &&
              isScalarIntOrBool(innerCast->to)) {
            if (const auto t = exprScalarType(innerCast->operand);
                t && *t == innerCast->to)
              cast->operand = innerCast->operand;
          }
        }
      }
      return e;
    }

    if (e->kind == ExprKind::Unary) {
      const auto *u = static_cast<const Unary *>(e);
      const auto k = knownConst(u->operand);
      if (!k)
        return e;
      if (u->op == UnOp::LNot && isScalarBool(dstType))
        return c_->litBool(k->val == 0);
      if (!isScalarBool(dstType) && k->type == dstType) {
        if (u->op == UnOp::Neg)
          return makeConstExpr(
              static_cast<int64_t>(-static_cast<uint64_t>(k->val)), dstType);
        if (u->op == UnOp::Not)
          return makeConstExpr(
              static_cast<int64_t>(~static_cast<uint64_t>(k->val)), dstType);
      }
      return e;
    }

    if (e->kind == ExprKind::Ternary) {
      const auto *t = static_cast<const Ternary *>(e);
      if (const auto kc = knownConst(t->cond)) {
        Expr *picked = kc->val != 0 ? t->whenTrue : t->whenFalse;
        if (const auto pt = exprScalarType(picked); pt && *pt == dstType)
          return simplifyExpr(picked, dstType);
      }
      return e;
    }

    if (e->kind != ExprKind::Binary)
      return e;
    const auto *b = static_cast<const Binary *>(e);
    const auto ka = knownConst(b->lhs);
    const auto kb = knownConst(b->rhs);
    const auto ta = exprScalarType(b->lhs);
    const auto tb = exprScalarType(b->rhs);
    if (!ta || !tb || !(*ta == *tb) || !isScalarIntOrBool(*ta))
      return e;
    const Type &opTy = *ta;

    if (ka && kb) {
      if (isScalarBool(opTy)) {
        bool out = false;
        if (Context::evalBoolBinary(b->op, ka->val != 0, kb->val != 0, out) &&
            isScalarBool(dstType))
          return c_->litBool(out);
        return e;
      }
      int64_t out = 0;
      bool isBool = false;
      if (Context::evalIntBinary(b->op, ka->val, kb->val, opTy, out, isBool)) {
        if (isBool && isScalarBool(dstType))
          return c_->litBool(out != 0);
        if (!isBool && opTy == dstType)
          return makeConstExpr(out, dstType);
      }
      return e;
    }

    // Algebraic identities require matching operand and destination types.
    if (!(opTy == dstType))
      return e;
    const auto isCommutative = [](BinOp op) {
      return op == BinOp::Add || op == BinOp::Mul || op == BinOp::And ||
             op == BinOp::Or || op == BinOp::Xor || op == BinOp::LAnd ||
             op == BinOp::LOr;
    };
    Expr *varSide = nullptr;
    std::optional<ConstInt> constSide;
    if (kb) {
      varSide = b->lhs;
      constSide = kb;
    } else if (ka && isCommutative(b->op)) {
      varSide = b->rhs;
      constSide = ka;
    }
    if (!varSide || !constSide)
      return e;

    const int64_t v = constSide->val;
    if (isScalarBool(dstType)) {
      switch (b->op) {
      case BinOp::And:
      case BinOp::LAnd:
        if (v == 0 && isPureSide(varSide))
          return c_->litBool(false);
        if (v != 0)
          return varSide;
        return e;
      case BinOp::Or:
      case BinOp::LOr:
        if (v != 0 && isPureSide(varSide))
          return c_->litBool(true);
        if (v == 0)
          return varSide;
        return e;
      case BinOp::Xor:
        if (v == 0)
          return varSide;
        return c_->unary(UnOp::LNot, varSide);
      default:
        return e;
      }
    }

    switch (b->op) {
    case BinOp::Mul:
      if (v == 0 && isPureSide(varSide))
        return makeConstExpr(0, dstType);
      if (v == 1)
        return varSide;
      return e;
    case BinOp::And:
      if (v == 0 && isPureSide(varSide))
        return makeConstExpr(0, dstType);
      return e;
    case BinOp::Add:
    case BinOp::Or:
    case BinOp::Xor:
      if (v == 0)
        return varSide;
      return e;
    case BinOp::Sub:
    case BinOp::Shl:
    case BinOp::Shr:
      if (v == 0 && kb)
        return varSide;
      return e;
    case BinOp::Div:
      if (v == 1 && kb)
        return varSide;
      return e;
    default:
      return e;
    }
  }

  static std::optional<Type> cseCallReturnType(const Call *call) {
    if (!call || call->args.size() != 1 || !call->templateArgs.empty())
      return std::nullopt;
    if (call->callee == builtin::math::Isnan)
      return Context::boolTy();
    if (call->callee == builtin::helper::F32Key ||
        call->callee == builtin::helper::Bf16Key)
      return Context::i32();
    return std::nullopt;
  }

  Str freshVnName() {
    for (;;) {
      Str cand = "_vn" + std::to_string(vnSeq_++);
      if (usedNames_.insert(cand).second)
        return cand;
    }
  }

  // Hoist and reuse repeated pure single-arg calls (`metal::isnan`,
  // `__agpu_f32_key`, `__agpu_bf16_key`) on immutable SSA variables. Single-use
  // calls with no prior holder remain inline so small kernels stay unchanged.
  void cseSubexprs(Block &b, std::unordered_map<Str, Str> &known) {
    std::unordered_map<Str, int> counts;
    const auto callKey = [&](const Call *call) -> std::optional<Str> {
      if (!cseCallReturnType(call))
        return std::nullopt;
      if (call->args[0]->kind != ExprKind::VarRef)
        return std::nullopt;
      const Str &arg = static_cast<const VarRef *>(call->args[0])->name;
      if (changing_.count(arg) || shared_.count(arg))
        return std::nullopt;
      return call->callee + '#' + arg;
    };

    for (Stmt *s : b) {
      if (s->kind == StmtKind::For || s->kind == StmtKind::While)
        continue;
      forEachOwnExpr(s, [&](Expr *own) {
        visitExprs(own, [&](Expr *e) {
          if (e->kind != ExprKind::Call)
            return;
          if (const auto k = callKey(static_cast<const Call *>(e)))
            ++counts[*k];
        });
      });
    }

    std::vector<std::pair<Str, std::optional<Str>>> saved;
    const auto setKnown = [&](const Str &k, const Str &holder) {
      const auto it = known.find(k);
      saved.emplace_back(k, it == known.end() ? std::nullopt
                                              : std::optional<Str>(it->second));
      known[k] = holder;
    };
    const auto evictMatching = [&](const Str &name) {
      std::vector<Str> drop;
      for (const auto &[k, h] : known) {
        const std::size_t sep = k.find('#');
        const bool argMatches =
            sep != Str::npos && k.compare(sep + 1, Str::npos, name) == 0;
        if (h == name || argMatches)
          drop.push_back(k);
      }
      for (const Str &k : drop) {
        saved.emplace_back(k, known[k]);
        known.erase(k);
      }
    };

    Block rebuilt;
    rebuilt.reserve(b.size());

    auto rewriteExpr = [&](auto &self, Expr *&slot, bool allowHoist) -> void {
      if (!slot)
        return;
      if (slot->kind == ExprKind::Call) {
        auto *call = static_cast<Call *>(slot);
        if (const auto retTy = cseCallReturnType(call)) {
          if (const auto k = callKey(call)) {
            if (const auto it = known.find(*k); it != known.end()) {
              slot = c_->var(it->second);
              return;
            }
            if (allowHoist && counts[*k] >= 2) {
              const Str name = freshVnName();
              rebuilt.push_back(c_->declStmt(*retTy, name, call));
              setKnown(*k, name);
              slot = c_->var(name);
              return;
            }
          }
        }
      }
      forEachChildExprRef(slot,
                          [&](Expr *&child) { self(self, child, allowHoist); });
    };

    for (Stmt *s : b) {
      if (s->kind == StmtKind::Decl) {
        auto *d = static_cast<Decl *>(s);
        evictMatching(d->name);
        if (d->init && d->init->kind == ExprKind::Call) {
          auto *call = static_cast<Call *>(d->init);
          const auto retTy = cseCallReturnType(call);
          const auto k = callKey(call);
          if (retTy && k && d->type == *retTy && !changing_.count(d->name)) {
            if (const auto it = known.find(*k); it != known.end()) {
              d->init = c_->var(it->second);
            } else {
              setKnown(*k, d->name);
            }
            rebuilt.push_back(s);
            continue;
          }
        }
        if (d->init)
          rewriteExpr(rewriteExpr, d->init, /*allowHoist=*/true);
        rebuilt.push_back(s);
        continue;
      }
      if (s->kind == StmtKind::ArrayDecl) {
        evictMatching(static_cast<const ArrayDecl *>(s)->name);
        rebuilt.push_back(s);
        continue;
      }
      if (s->kind == StmtKind::For) {
        auto *f = static_cast<For *>(s);
        forEachOwnExprRef(s, [&](Expr *&own) {
          rewriteExpr(rewriteExpr, own, /*allowHoist=*/false);
        });
        std::vector<std::pair<Str, std::optional<Str>>> forSaved;
        if (f->init && f->init->kind == StmtKind::Decl) {
          const Str &initName = static_cast<const Decl *>(f->init)->name;
          std::vector<Str> drop;
          for (const auto &[k, h] : known) {
            const std::size_t sep = k.find('#');
            const bool argMatches =
                sep != Str::npos &&
                k.compare(sep + 1, Str::npos, initName) == 0;
            if (h == initName || argMatches)
              drop.push_back(k);
          }
          for (const Str &k : drop) {
            forSaved.emplace_back(k, known[k]);
            known.erase(k);
          }
        }
        cseSubexprs(f->body, known);
        for (auto it = forSaved.rbegin(); it != forSaved.rend(); ++it)
          if (it->second)
            known[it->first] = *it->second;
          else
            known.erase(it->first);
        rebuilt.push_back(s);
        continue;
      }
      const bool allowHoist = s->kind != StmtKind::While;
      forEachOwnExprRef(
          s, [&](Expr *&own) { rewriteExpr(rewriteExpr, own, allowHoist); });
      forEachChildBlock(s, [&](Block &child) { cseSubexprs(child, known); });
      rebuilt.push_back(s);
    }

    for (auto it = saved.rbegin(); it != saved.rend(); ++it) {
      if (it->second)
        known[it->first] = *it->second;
      else
        known.erase(it->first);
    }
    b = std::move(rebuilt);
  }

  void decl(Decl *d, const Block &at) {
    if (d->init) {
      rename(d->init, true);
      d->init = simplifyExpr(d->init, d->type);
    }
    const Id id = d->init ? valueFrom(d->type, d->init, at) : fresh();

    evictHolder(d->name);
    const auto prior = type_.find(d->name);
    frames_.back().declared.emplace_back(
        d->name, prior == type_.end() ? std::nullopt
                                      : std::optional<Type>(prior->second));
    type_.insert_or_assign(d->name, d->type);

    const auto priorConst = constInt_.find(d->name);
    frames_.back().constDeclared.emplace_back(
        d->name, priorConst == constInt_.end()
                     ? std::nullopt
                     : std::optional<ConstInt>(priorConst->second));
    constInt_.erase(d->name);
    if (holdsOneValue(*d) && isScalarIntOrBool(d->type)) {
      if (const auto k = knownConst(d->init))
        constInt_.emplace(d->name,
                          ConstInt{coerceConst(k->val, d->type), d->type});
    }

    value_[d->name] = id;
    if (alias_.count(d->name))
      alias(d->name, std::nullopt);

    if (!holdsOneValue(*d))
      return;
    if (const auto h = holder_.find(id); h != holder_.end()) {
      alias(d->name, h->second);
      dropped_.insert(d);
      return;
    }
    holder_.emplace(id, d->name);
    holderId_.emplace(d->name, id);
    frames_.back().held.push_back(id);
  }

  void arrayDecl(ArrayDecl *arr) {
    for (Expr *e : arr->init)
      rename(e, true);
    evictHolder(arr->name);
    const auto prior = type_.find(arr->name);
    frames_.back().declared.emplace_back(
        arr->name, prior == type_.end() ? std::nullopt
                                        : std::optional<Type>(prior->second));
    type_.insert_or_assign(arr->name,
                           arr->elem.pointerTo(arr->elem.addrSpace()));
    const auto priorConst = constInt_.find(arr->name);
    frames_.back().constDeclared.emplace_back(
        arr->name, priorConst == constInt_.end()
                       ? std::nullopt
                       : std::optional<ConstInt>(priorConst->second));
    constInt_.erase(arr->name);
    forget(arr->name);
    if (alias_.count(arr->name))
      alias(arr->name, std::nullopt);
  }

  void assign(Assign *a, const Block &at) {
    rename(a->value, true);
    rename(a->target, false);
    if (a->target->kind != ExprKind::VarRef) {
      if (const VarRef *v = baseVar(a->target))
        forget(v->name);
      else
        forgetAddrTaken();
      return;
    }
    const Str &n = static_cast<const VarRef *>(a->target)->name;
    const auto t = type_.find(n);
    value_[n] = a->compound || t == type_.end()
                    ? fresh()
                    : valueFrom(t->second, a->value, at);
  }

  // What a loop or branch writes has no single value in any arm or after it.
  void nested(Stmt *s) {
    PtrSet<Str> written;
    bool indirectWrite = false;
    visitStmtsOnly(s, [&](Stmt *n) {
      eachWritten(n, [&](const Str &w) { written.insert(w); });
      if (n->kind == StmtKind::Assign) {
        const auto *a = static_cast<const Assign *>(n);
        if (a->target && a->target->kind != ExprKind::VarRef &&
            !baseVar(a->target))
          indirectWrite = true;
      }
    });
    const auto forgetWritten = [&] {
      for (const Str &w : written)
        forget(w);
      if (indirectWrite)
        forgetAddrTaken();
    };
    forgetWritten();
    renameOwn(s, true);
    if (s->kind == StmtKind::For) {
      auto *f = static_cast<For *>(s);
      if (f->init) {
        if (f->init->kind == StmtKind::Decl) {
          auto *d = static_cast<Decl *>(f->init);
          if (d->init)
            rename(d->init, true);
          evictHolder(d->name);
          if (alias_.count(d->name))
            alias(d->name, std::nullopt);
          forget(d->name);
        } else {
          renameOwn(f->init, false);
        }
      }
      if (f->step)
        renameOwn(f->step, false);
    }
    forEachChildBlock(s, [&](Block &b) {
      forgetWritten();
      block(b);
    });
    forgetWritten();
    if (mayExitBlock(s))
      ++laneEpoch_;
  }

  void statement(Stmt *s, const Block &at) {
    if (s->kind == StmtKind::Decl)
      return decl(static_cast<Decl *>(s), at);
    if (s->kind == StmtKind::ArrayDecl)
      return arrayDecl(static_cast<ArrayDecl *>(s));
    if (s->kind == StmtKind::Assign)
      return assign(static_cast<Assign *>(s), at);
    bool hasBlock = false;
    forEachChildBlock(s, [&](Block &) { hasBlock = true; });
    if (hasBlock || s->kind == StmtKind::For)
      return nested(s);
    renameOwn(s, s->kind != StmtKind::ExprStmt);
    eachWritten(s, [&](const Str &w) { forget(w); });
    if (mayExitBlock(s))
      ++laneEpoch_;
  }

  void block(Block &b) {
    frames_.emplace_back();
    for (Stmt *s : b)
      statement(s, b);
    Frame &f = frames_.back();
    for (Id id : f.held) {
      if (const auto h = holder_.find(id); h != holder_.end()) {
        holderId_.erase(h->second);
        holder_.erase(h);
      }
    }
    for (auto it = f.evicted.rbegin(); it != f.evicted.rend(); ++it) {
      holder_[it->first] = it->second;
      holderId_[it->second] = it->first;
    }
    for (auto it = f.aliased.rbegin(); it != f.aliased.rend(); ++it)
      if (it->second)
        alias_[it->first] = *it->second;
      else
        alias_.erase(it->first);
    for (auto it = f.declared.rbegin(); it != f.declared.rend(); ++it) {
      if (it->second)
        type_.insert_or_assign(it->first, *it->second);
      else
        type_.erase(it->first);
      forget(it->first);
    }
    for (auto it = f.constDeclared.rbegin(); it != f.constDeclared.rend(); ++it)
      if (it->second)
        constInt_[it->first] = *it->second;
      else
        constInt_.erase(it->first);
    frames_.pop_back();
  }

  Context *c_ = nullptr;
  const PtrSet<Str> shared_;
  PtrSet<Str> changing_;
  PtrSet<Str> addrTaken_;
  PtrSet<Str> usedNames_;
  std::unordered_map<Str, Id> value_;
  std::unordered_map<Str, Type> type_;
  std::unordered_map<Str, ConstInt> constInt_;
  std::unordered_map<Str, Id> computed_;
  std::unordered_map<Id, Reinterpreted> reinterpreted_;
  std::unordered_map<Id, Str> holder_;
  std::unordered_map<Str, Id> holderId_;
  std::unordered_map<Str, Str> alias_;
  std::vector<Frame> frames_;
  std::vector<std::pair<Type, Str>> spelled_;
  PtrSet<Stmt *> dropped_;
  Id next_ = 0;
  std::uint64_t laneEpoch_ = 0;
  std::uint64_t vnSeq_ = 0;
};

} // namespace detail

inline void
reuseEqualValues(Block &body,
                 const std::vector<std::pair<Str, Type>> &params = {}) {
  detail::ValueNumbering(body, params).run(body);
}

inline void
reuseEqualValues(Context &c, Block &body,
                 const std::vector<std::pair<Str, Type>> &params = {}) {
  detail::ValueNumbering(body, params, &c).run(body);
}

} // namespace agpu::msl

#endif // AGPU_MSL_VALUENUMBER_H
