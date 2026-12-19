// ShuffleSelect.h - collapse complementary-mask pair-sum shuffles.
// Rewrites `(x * mask) + simd_shuffle_xor(x * mask, xorOffset)` into
// `mask ? x : simd_shuffle_xor(x, xorOffset)` when `mask` is proved to be in
// {0, 1} and satisfy `mask(lane ^ xorOffset) == 1 - mask(lane)` for all 32
// lanes.
#ifndef AGPU_MSL_SHUFFLE_SELECT_H
#define AGPU_MSL_SHUFFLE_SELECT_H

#include "Analysis.h"
#include "AstWalk.h"
#include "Builtins.h"
#include "Context.h"
#include "ValueNumber.h"

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

namespace agpu::msl {

namespace detail {

class MaskedShuffleCollapser {
public:
  MaskedShuffleCollapser(Context &c, const Block &body, Str laneName)
      : c_(c), laneName_(std::move(laneName)), shared_(threadgroupNames(body)),
        changing_(shared_) {
    for (Stmt *top : body)
      visitStmts(
          top,
          [&](Stmt *s) {
            if (s->kind == StmtKind::Decl) {
              const auto *d = static_cast<const Decl *>(s);
              usedNames_.insert(d->name);
              if (d->name == laneName_) {
                ++laneDeclCount_;
                laneDecl_ = d;
              }
            } else if (s->kind == StmtKind::ArrayDecl) {
              const auto *a = static_cast<const ArrayDecl *>(s);
              usedNames_.insert(a->name);
              if (a->name == laneName_)
                laneShadowed_ = true;
            }
            eachWritten(s, [&](const Str &n) {
              if (n == laneName_ && s->kind == StmtKind::Assign) {
                const auto *a = static_cast<const Assign *>(s);
                if (a->target && a->target->kind == ExprKind::VarRef &&
                    a->value && a->value->kind == ExprKind::VarRef &&
                    static_cast<const VarRef *>(a->value)->name == "slane")
                  return;
              }
              changing_.insert(n);
            });
          },
          [&](Expr *e) {
            if (e->kind == ExprKind::VarRef)
              usedNames_.insert(static_cast<const VarRef *>(e)->name);
            if (e->kind == ExprKind::Call &&
                static_cast<const Call *>(e)->callee ==
                    builtin::simd::ShuffleXor)
              hasShuffleXor_ = true;
            if (e->kind == ExprKind::AddrOf) {
              visitExprs(static_cast<AddrOf *>(e)->operand, [&](Expr *sub) {
                if (sub->kind == ExprKind::VarRef)
                  changing_.insert(static_cast<const VarRef *>(sub)->name);
              });
            }
          });
  }

  bool run(Block &body) {
    if (!hasShuffleXor_ || !laneIsTrusted(body))
      return false;
    rewriteBlock(body);
    return changed_;
  }

private:
  enum class ShuffleWrap { Direct, NarrowBits, SplitU32Pair };

  struct PeerInfo {
    std::size_t origIdx = 0;
    Str srcName;
    int64_t xorOffset = 0;
    Type type = Context::i32();
    ShuffleWrap wrap = ShuffleWrap::Direct;
    Type bitsType = Context::i32();
    std::uint64_t epoch = 0;
  };

  struct EvalVal {
    int64_t val = 0;
    Type type = Context::i32();
  };

  static bool isScalarBool(const Type &t) {
    return t.form() == Type::Form::Scalar && t.scalarKind() == Scalar::Bool;
  }

  static bool isScalarInt(const Type &t) {
    unsigned bits = 0;
    bool isUnsigned = false;
    return Context::intScalarInfo(t, bits, isUnsigned);
  }

  static bool isScalarIntOrBool(const Type &t) {
    return isScalarBool(t) || isScalarInt(t);
  }

  static int64_t coerce(int64_t v, const Type &t) {
    if (isScalarBool(t))
      return v != 0 ? 1 : 0;
    unsigned bits = 0;
    bool isUnsigned = false;
    if (Context::intScalarInfo(t, bits, isUnsigned))
      return Context::wrapInt(static_cast<uint64_t>(v), bits, isUnsigned);
    return v;
  }

  // Verify `laneName_` is an immutable [0, 31] lane id (prologue or `& 31`).
  bool laneIsTrusted(const Block &top) const {
    if (laneName_.empty() || changing_.count(laneName_) || laneShadowed_)
      return false;
    if (laneDeclCount_ == 0)
      return true;
    if (laneDeclCount_ != 1 || !laneDecl_ || !laneDecl_->init)
      return false;
    bool atTop = false;
    for (Stmt *s : top)
      if (s == laneDecl_)
        atTop = true;
    if (!atTop)
      return false;
    const Expr *init = laneDecl_->init;
    if (init->kind == ExprKind::VarRef &&
        static_cast<const VarRef *>(init)->name == "slane")
      return true;
    if (init->kind == ExprKind::Binary) {
      const auto *b = static_cast<const Binary *>(init);
      if (b->op == BinOp::And && b->rhs && b->rhs->kind == ExprKind::Literal) {
        const auto *l = static_cast<const Literal *>(b->rhs);
        if (l->form == Literal::Form::Int && l->intValue == 31)
          return true;
      }
    }
    return false;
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

  Str freshName(const char *prefix) {
    for (;;) {
      Str cand = Str(prefix) + std::to_string(seq_++);
      if (usedNames_.insert(cand).second)
        return cand;
    }
  }

  // Match `simd_shuffle_xor` directly or through narrow/64-bit bitcasts.
  bool matchShuffleXor(const Decl *d, std::size_t origIdx,
                       PeerInfo &out) const {
    if (!d->init || !isScalarInt(d->type) || changing_.count(d->name))
      return false;

    const Expr *e = d->init;
    ShuffleWrap wrap = ShuffleWrap::Direct;
    Type bitsType = d->type;
    if (e->kind == ExprKind::Cast) {
      const auto *outer = static_cast<const Cast *>(e);
      if (outer->style != Cast::Style::Bits || !(outer->to == d->type))
        return false;
      e = outer->operand;
      if (!e || e->kind != ExprKind::Call)
        return false;
      const auto *call = static_cast<const Call *>(e);
      if (call->callee != builtin::simd::ShuffleXor || call->args.size() != 2)
        return false;
      const Expr *a0 = call->args[0];
      if (!a0 || a0->kind != ExprKind::Cast)
        return false;
      const auto *inner = static_cast<const Cast *>(a0);
      if (inner->style != Cast::Style::Bits || !inner->operand ||
          inner->operand->kind != ExprKind::VarRef)
        return false;
      if (inner->to.form() == Type::Form::Vector &&
          inner->to.scalarKind() == Scalar::U32 && inner->to.lanes() == 2) {
        wrap = ShuffleWrap::SplitU32Pair;
      } else if (inner->to.form() == Type::Form::Scalar) {
        wrap = ShuffleWrap::NarrowBits;
        bitsType = inner->to;
      } else {
        return false;
      }
      if (!call->args[1] || call->args[1]->kind != ExprKind::Literal)
        return false;
      const auto *off = static_cast<const Literal *>(call->args[1]);
      if (off->form != Literal::Form::Int || off->intValue <= 0 ||
          off->intValue >= 32)
        return false;
      const Str &src = static_cast<const VarRef *>(inner->operand)->name;
      if (changing_.count(src))
        return false;
      out = PeerInfo{origIdx, src,      off->intValue, d->type,
                     wrap,    bitsType, laneEpoch_};
      return true;
    }

    if (e->kind != ExprKind::Call)
      return false;
    const auto *call = static_cast<const Call *>(e);
    if (call->callee != builtin::simd::ShuffleXor || call->args.size() != 2)
      return false;
    if (!call->args[0] || call->args[0]->kind != ExprKind::VarRef ||
        !call->args[1] || call->args[1]->kind != ExprKind::Literal)
      return false;
    const auto *off = static_cast<const Literal *>(call->args[1]);
    if (off->form != Literal::Form::Int || off->intValue <= 0 ||
        off->intValue >= 32)
      return false;
    const Str &src = static_cast<const VarRef *>(call->args[0])->name;
    if (changing_.count(src))
      return false;
    out = PeerInfo{origIdx, src,      off->intValue, d->type,
                   wrap,    bitsType, laneEpoch_};
    return true;
  }

  Expr *buildShuffleXor(const PeerInfo &p, const Str &xName) {
    Expr *off = c_.lit(p.xorOffset, Context::u32());
    switch (p.wrap) {
    case ShuffleWrap::Direct:
      return c_.call(builtin::simd::ShuffleXor, {c_.var(xName), off});
    case ShuffleWrap::NarrowBits:
      return c_.bitcast(p.type,
                        c_.call(builtin::simd::ShuffleXor,
                                {c_.bitcast(p.bitsType, c_.var(xName)), off}));
    case ShuffleWrap::SplitU32Pair:
      return c_.bitcast(
          p.type,
          c_.call(
              builtin::simd::ShuffleXor,
              {c_.bitcast(Type::vector(Scalar::U32, 2), c_.var(xName)), off}));
    }
    return nullptr;
  }

  // Evaluate pure integer/bool expression over `laneVal` in [0, 31].
  std::optional<EvalVal> evalLaneExpr(const Expr *e, int64_t laneVal,
                                      int depth) const {
    if (!e || depth > 16)
      return std::nullopt;
    switch (e->kind) {
    case ExprKind::Literal: {
      const auto *l = static_cast<const Literal *>(e);
      if (l->form == Literal::Form::Bool)
        return EvalVal{l->intValue != 0 ? 1 : 0, Context::boolTy()};
      if (l->form == Literal::Form::Int && isScalarIntOrBool(l->type))
        return EvalVal{coerce(l->intValue, l->type), l->type};
      return std::nullopt;
    }
    case ExprKind::VarRef: {
      const Str &n = static_cast<const VarRef *>(e)->name;
      if (n == laneName_)
        return EvalVal{laneVal, Context::i32()};
      const auto it = decls_.find(n);
      if (it == decls_.end() || !it->second || !it->second->init)
        return std::nullopt;
      if (!isScalarIntOrBool(it->second->type))
        return std::nullopt;
      const auto v = evalLaneExpr(it->second->init, laneVal, depth + 1);
      if (!v)
        return std::nullopt;
      return EvalVal{coerce(v->val, it->second->type), it->second->type};
    }
    case ExprKind::Cast: {
      const auto *cast = static_cast<const Cast *>(e);
      if (cast->style != Cast::Style::Value || !isScalarIntOrBool(cast->to))
        return std::nullopt;
      const auto v = evalLaneExpr(cast->operand, laneVal, depth + 1);
      if (!v)
        return std::nullopt;
      return EvalVal{coerce(v->val, cast->to), cast->to};
    }
    case ExprKind::Unary: {
      const auto *u = static_cast<const Unary *>(e);
      const auto v = evalLaneExpr(u->operand, laneVal, depth + 1);
      if (!v)
        return std::nullopt;
      if (u->op == UnOp::LNot)
        return EvalVal{v->val == 0 ? 1 : 0, Context::boolTy()};
      if (!isScalarInt(v->type))
        return std::nullopt;
      if (u->op == UnOp::Neg)
        return EvalVal{
            coerce(static_cast<int64_t>(-static_cast<uint64_t>(v->val)),
                   v->type),
            v->type};
      if (u->op == UnOp::Not)
        return EvalVal{
            coerce(static_cast<int64_t>(~static_cast<uint64_t>(v->val)),
                   v->type),
            v->type};
      return std::nullopt;
    }
    case ExprKind::Binary: {
      const auto *b = static_cast<const Binary *>(e);
      const auto a = evalLaneExpr(b->lhs, laneVal, depth + 1);
      const auto r = evalLaneExpr(b->rhs, laneVal, depth + 1);
      if (!a || !r || !(a->type == r->type))
        return std::nullopt;
      if (isScalarBool(a->type)) {
        bool out = false;
        if (!Context::evalBoolBinary(b->op, a->val != 0, r->val != 0, out))
          return std::nullopt;
        return EvalVal{out ? 1 : 0, Context::boolTy()};
      }
      int64_t out = 0;
      bool isBool = false;
      if (!Context::evalIntBinary(b->op, a->val, r->val, a->type, out, isBool))
        return std::nullopt;
      return EvalVal{out, isBool ? Context::boolTy() : a->type};
    }
    case ExprKind::Ternary: {
      const auto *t = static_cast<const Ternary *>(e);
      const auto cond = evalLaneExpr(t->cond, laneVal, depth + 1);
      const auto wt = evalLaneExpr(t->whenTrue, laneVal, depth + 1);
      const auto wf = evalLaneExpr(t->whenFalse, laneVal, depth + 1);
      if (!cond || !wt || !wf || !(wt->type == wf->type))
        return std::nullopt;
      return cond->val != 0 ? wt : wf;
    }
    default:
      return std::nullopt;
    }
  }

  // Prove mask(L) in {0, 1} and mask(L ^ xorOffset) == 1 - mask(L) for all L.
  bool isComplementaryLaneMask(const Str &maskName, int64_t xorOffset) const {
    if (xorOffset <= 0 || xorOffset >= 32)
      return false;
    const VarRef ref(maskName);
    int64_t vals[32];
    for (int64_t lane = 0; lane < 32; ++lane) {
      const auto v = evalLaneExpr(&ref, lane, 0);
      if (!v || (v->val != 0 && v->val != 1))
        return false;
      vals[lane] = v->val;
    }
    for (int64_t lane = 0; lane < 32; ++lane)
      if (vals[lane ^ xorOffset] != 1 - vals[lane])
        return false;
    return true;
  }

  struct MaskedMatch {
    Str xName;
    Str maskName;
    bool widenX = false;
  };

  // Match `x * mask` (or narrowed-then-widened `x * mask`) at `sumType`.
  bool matchMaskedMul(const Decl *maskedDecl, const Type &sumType,
                      int64_t xorOffset, MaskedMatch &out) const {
    if (!maskedDecl || !maskedDecl->init || !(maskedDecl->type == sumType))
      return false;

    const auto tryMul = [&](const Binary *mul, const Type &mulType,
                            bool widenX) -> bool {
      if (!mul || mul->op != BinOp::Mul || !mul->lhs || !mul->rhs)
        return false;
      if (mul->lhs->kind != ExprKind::VarRef ||
          mul->rhs->kind != ExprKind::VarRef)
        return false;
      const Str &a = static_cast<const VarRef *>(mul->lhs)->name;
      const Str &b = static_cast<const VarRef *>(mul->rhs)->name;
      const auto tryPair = [&](const Str &x, const Str &m) -> bool {
        if (changing_.count(x) || changing_.count(m))
          return false;
        const auto xIt = decls_.find(x);
        if (xIt == decls_.end() || !xIt->second ||
            !(xIt->second->type == mulType))
          return false;
        if (!isComplementaryLaneMask(m, xorOffset))
          return false;
        out = MaskedMatch{x, m, widenX};
        return true;
      };
      return tryPair(a, b) || tryPair(b, a);
    };

    if (maskedDecl->init->kind == ExprKind::Binary)
      return tryMul(static_cast<const Binary *>(maskedDecl->init), sumType,
                    /*widenX=*/false);

    if (maskedDecl->init->kind == ExprKind::Cast) {
      const auto *cast = static_cast<const Cast *>(maskedDecl->init);
      if (cast->style == Cast::Style::Value && cast->to == sumType &&
          cast->operand && cast->operand->kind == ExprKind::VarRef) {
        const Str &innerName = static_cast<const VarRef *>(cast->operand)->name;
        const auto it = decls_.find(innerName);
        if (it != decls_.end() && it->second && it->second->init &&
            isScalarInt(it->second->type) &&
            it->second->init->kind == ExprKind::Binary) {
          return tryMul(static_cast<const Binary *>(it->second->init),
                        it->second->type, /*widenX=*/true);
        }
      }
    }
    return false;
  }

  void rewriteBlock(Block &b) {
    std::vector<std::pair<Str, std::optional<const Decl *>>> savedDecls;
    const auto bindDecl = [&](const Str &name, const Decl *d) {
      const auto it = decls_.find(name);
      savedDecls.emplace_back(
          name, it == decls_.end() ? std::nullopt
                                   : std::optional<const Decl *>(it->second));
      if (d)
        decls_[name] = d;
      else
        decls_.erase(name);
    };

    std::unordered_map<Str, PeerInfo> peers;
    std::vector<std::vector<Stmt *>> insertBefore(b.size());
    bool blockInserted = false;

    for (std::size_t i = 0; i < b.size(); ++i) {
      Stmt *s = b[i];
      if (s->kind == StmtKind::Decl) {
        auto *d = static_cast<Decl *>(s);
        if (d->init && d->init->kind == ExprKind::Binary &&
            isScalarInt(d->type) && !changing_.count(d->name)) {
          const auto *add = static_cast<const Binary *>(d->init);
          if (add->op == BinOp::Add && add->lhs && add->rhs &&
              add->lhs->kind == ExprKind::VarRef &&
              add->rhs->kind == ExprKind::VarRef) {
            const Str &la = static_cast<const VarRef *>(add->lhs)->name;
            const Str &rb = static_cast<const VarRef *>(add->rhs)->name;
            const auto trySum = [&](const Str &maskedName,
                                    const Str &peerName) -> bool {
              const auto pIt = peers.find(peerName);
              if (pIt == peers.end())
                return false;
              const PeerInfo &pi = pIt->second;
              if (pi.epoch != laneEpoch_ || pi.srcName != maskedName ||
                  !(pi.type == d->type))
                return false;
              const auto mIt = decls_.find(maskedName);
              if (mIt == decls_.end() || !mIt->second)
                return false;
              MaskedMatch mm;
              if (!matchMaskedMul(mIt->second, d->type, pi.xorOffset, mm))
                return false;

              Str xForShuffle = mm.xName;
              if (mm.widenX) {
                xForShuffle = freshName("_sxsw");
                insertBefore[pi.origIdx].push_back(c_.declStmt(
                    d->type, xForShuffle, c_.cast(d->type, c_.var(mm.xName))));
              }
              const Str peerX = freshName("_sxs");
              insertBefore[pi.origIdx].push_back(c_.declStmt(
                  d->type, peerX, buildShuffleXor(pi, xForShuffle)));
              d->init = c_.ternary(c_.var(mm.maskName), c_.var(xForShuffle),
                                   c_.var(peerX));
              blockInserted = true;
              changed_ = true;
              return true;
            };
            if (!trySum(la, rb))
              trySum(rb, la);
          }
        }

        PeerInfo pi;
        if (matchShuffleXor(d, i, pi))
          peers[d->name] = std::move(pi);
        else
          peers.erase(d->name);

        if (!changing_.count(d->name))
          bindDecl(d->name, d);
        else
          bindDecl(d->name, nullptr);
        continue;
      }

      if (s->kind == StmtKind::ArrayDecl) {
        const Str &name = static_cast<const ArrayDecl *>(s)->name;
        peers.erase(name);
        bindDecl(name, nullptr);
        continue;
      }

      forEachChildBlock(s, [&](Block &child) { rewriteBlock(child); });
      if (mayExitBlock(s))
        ++laneEpoch_;
    }

    if (blockInserted) {
      Block rebuilt;
      rebuilt.reserve(b.size() * 2);
      for (std::size_t i = 0; i < b.size(); ++i) {
        for (Stmt *ins : insertBefore[i])
          rebuilt.push_back(ins);
        rebuilt.push_back(b[i]);
      }
      b = std::move(rebuilt);
    }

    for (auto it = savedDecls.rbegin(); it != savedDecls.rend(); ++it) {
      if (it->second)
        decls_[it->first] = *it->second;
      else
        decls_.erase(it->first);
    }
  }

  Context &c_;
  Str laneName_;
  const PtrSet<Str> shared_;
  PtrSet<Str> changing_;
  PtrSet<Str> usedNames_;
  const Decl *laneDecl_ = nullptr;
  int laneDeclCount_ = 0;
  bool laneShadowed_ = false;
  bool hasShuffleXor_ = false;
  std::unordered_map<Str, const Decl *> decls_;
  std::uint64_t laneEpoch_ = 0;
  std::uint64_t seq_ = 0;
  bool changed_ = false;
};

} // namespace detail

inline bool collapseMaskedShuffleSums(Context &c, Block &body,
                                      const Str &laneName = "lane") {
  return detail::MaskedShuffleCollapser(c, body, laneName).run(body);
}

} // namespace agpu::msl

#endif // AGPU_MSL_SHUFFLE_SELECT_H
