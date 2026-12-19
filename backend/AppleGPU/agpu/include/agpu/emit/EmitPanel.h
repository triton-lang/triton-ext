// EmitPanel.h - one panel tile, emitted.
#ifndef AGPU_EMIT_PANEL_H
#define AGPU_EMIT_PANEL_H

#include "agpu/core/Names.h"
#include "agpu/cost/CodeSize.h"
#include "agpu/emit/Emit.h"
#include "agpu/emit/primitives/FragLane.h"
#include "agpu/emit/primitives/OperandSource.h"
#include "agpu/emit/primitives/SlotExpr.h"
#include "agpu/msl/Builtins.h"
#include "agpu/msl/Context.h"
#include "agpu/plan/CanonicalFragment.h"
#include "agpu/plan/PanelSchedule.h"
#include "agpu/plan/ReadbackPlan.h"
#include "agpu/plan/WarpSlots.h"

#include <functional>

#include <array>
#include <map>

namespace agpu {

struct MmaNames : ThreadNames {
  // The accumulator is float on every path Metal offers. Operands follow the
  // dot's own element type.
  msl::Str accElem = "float";
  msl::Str opElem = "half";

  msl::Str poolA = "pA";
  msl::Str poolB = "pB";
  msl::Str poolC = "pC";
  msl::Str poolE = "pE";
  msl::Str acc = "acc";
  msl::Str kVar = "kv";
};

struct PanelNames : MmaNames {
  msl::Str fragA = "fa";
  msl::Str fragB = "fb";
};

// Everything one tile needs that this file does not decide.
struct PanelInputs {
  msl::SmallVec<StageAction, 8> aActions, bActions;
  msl::SmallVec<msl::Str, 8> aNames, bNames;

  ElemType aElem = f16(), bElem = f16(), cElem = f32();

  // What C's registers hold: i32 for the lifted integer dot, whose pool stays
  // f32. The readback converts before adding `cBases`.
  ElemType cRegElem = f32();

  // `cBases` are the incoming accumulator names; the readback adds to them.
  // An empty entry means no incoming value.
  msl::SmallVec<StageAction, 8> cActions;
  msl::SmallVec<msl::Str, 8> cNames, cBases;
  ReadbackPlan cRename;

  // Where the MMA reads A's fragments: the staged pool tile, or the device
  // tensor with this tile's corner as origin.
  OperandSource a;

  bool rollK = false;
};

// A, B and C have three different layouts, so they need separate CoordSources.
struct PanelCoords {
  CoordSource a, b, c;

  static PanelCoords forAll(const CoordSource &s) { return {s, s, s}; }
};

struct DirectNames : MmaNames {
  msl::Str frag = "f";
};

struct PanelMmaSize {
  int decls = 0;
  int fragDecls = 0;
  int mma = 0;

  int load() const { return decls + mma; }

  msl::FuncSize funcSize() const {
    msl::FuncSize s;
    s.decls = decls;
    s.fragDecls = fragDecls;
    s.mma = mma;
    return s;
  }
};

// A and B each need their own instance; the keyspace is not shared.
class FragCache {
public:
  msl::Str lookup(SlotCoord pos, int64_t k) {
    auto it = names_.find(Key{pos, k});
    return it == names_.end() ? msl::Str() : it->second;
  }
  void put(SlotCoord pos, int64_t k, const msl::Str &name) {
    names_[Key{pos, k}] = name;
  }

private:
  struct Key {
    SlotCoord pos;
    int64_t k;
    bool operator<(const Key &o) const {
      if (!(pos == o.pos))
        return pos < o.pos;
      return k < o.k;
    }
  };
  std::map<Key, msl::Str> names_;
};

struct FragShare {
  msl::Block *decls = nullptr;
  FragCache *a = nullptr;
  FragCache *b = nullptr;
  int *counter = nullptr;

  bool active() const { return decls != nullptr; }
};

class FragReuse {
public:
  explicit FragReuse(msl::Block &decls) : decls_(decls) {}

  FragShare shareFor(const PanelTile &t, int64_t block) {
    return {&decls_, &a_[{block, t.batch, t.m.lo, t.k.lo, t.n.lo}],
            &b_[{block, t.batch, t.n.lo, t.k.lo, 0}], &counter_};
  }

private:
  msl::Block &decls_;
  std::map<std::array<int64_t, 5>, FragCache> a_, b_;
  int counter_ = 0;
};

// A fragment of threadgroup memory read as the two elements each lane holds:
// `simdgroup_load` rebuilds the lane's address on every call and never folds a
// constant offset into the load. With an even leading dimension every lane's
// pair starts at an even element, so it reads as one aligned 2-vector.
inline msl::Scalar opScalarOf(const msl::Str &opElem) {
  if (opElem == "half")
    return msl::Scalar::F16;
  if (opElem == "bfloat")
    return msl::Scalar::BF16;
  return msl::Scalar::F32;
}

inline bool loadsByLane(const OperandSource &src, const msl::Str &opElem) {
  return !src.transpose && src.space == msl::AddrSpace::Threadgroup &&
         src.leadingDim.isConst() && src.leadingDim.constant() % 2 == 0 &&
         (opElem == "float" || opElem == "half" || opElem == "bfloat");
}

inline msl::Str loadFrag(msl::Context &c, msl::Block &into, msl::Block &decls,
                         FragCache &cache, const OperandSource &src,
                         SlotCoord pos, int64_t kIndex, msl::Expr *kTerm,
                         const DirectNames &nm, int &counter) {
  const SlotCoord row = pos;
  if (msl::Str hit = cache.lookup(row, kIndex); !hit.empty())
    return hit;

  const msl::Str name = nm.frag + std::to_string(counter++);
  decls.push_back(c.declStmt(kSimdgroup8x8.mslTypeNode(nm.opElem), name));
  const auto fragAt = [&] {
    msl::Expr *off = src.fragOffsetOf(c, row, nm.warpId);
    if (kTerm)
      off = c.binary(msl::BinOp::Add, off, kTerm);
    return c.binary(msl::BinOp::Add, c.var(src.buffer), off);
  };
  if (!src.rowsLeft.empty()) {
    // Each lane reads its own pair at a row clamped into the tensor, so no
    // address leaves it, and takes the fill where the row is past the bound.
    const msl::Str laneRow = name + "_row", inRows = name + "_in";
    const msl::Type rowTy = src.wideBound ? msl::Type::scalar(msl::Scalar::I64)
                                          : msl::Context::i32();
    into.push_back(c.declStmt(
        rowTy, laneRow,
        c.binary(msl::BinOp::Add,
                 c.binary(msl::BinOp::Add,
                          c.binary(msl::BinOp::Mul, coordOf(c, row, nm.warpId),
                                   c.lit(kSgFragDim)),
                          c.lit(src.rowOrigin)),
                 c.var(nm.fragRow))));
    into.push_back(c.declStmt(
        msl::Context::boolTy(), inRows,
        c.binary(msl::BinOp::Lt, c.var(laneRow), c.var(src.rowsLeft))));
    const auto at = [&](int64_t i) {
      msl::Expr *clamped =
          c.call(msl::builtin::math::Min, {c.var(laneRow), c.var(src.lastRow)});
      msl::Expr *col = c.binary(msl::BinOp::Add, c.lit(src.colOrigin + i),
                                c.var(nm.fragCol));
      if (kTerm)
        col = c.binary(msl::BinOp::Add, col, kTerm);
      return c.binary(
          msl::BinOp::Add, c.var(src.buffer),
          c.binary(msl::BinOp::Add, src.leadingDim.scale(c, clamped), col));
    };
    const auto keep = [&](int64_t i, msl::Expr *v) {
      into.push_back(c.assign(fragElemExpr(c, name, i),
                              c.ternary(c.var(inRows), v, c.litF(src.fill))));
    };
    if (src.pairAligned) {
      const msl::Str pair = name + "_v";
      const msl::Type pairTy = msl::Type::vector(opScalarOf(nm.opElem), 2);
      into.push_back(c.declStmt(
          pairTy, pair, c.deref(c.cast(pairTy.pointerTo(src.space), at(0)))));
      keep(0, c.member(c.var(pair), "x"));
      keep(1, c.member(c.var(pair), "y"));
    } else {
      keep(0, c.deref(at(0)));
      keep(1, c.deref(at(1)));
    }
  } else if (loadsByLane(src, nm.opElem)) {
    const msl::Type pair = msl::Type::vector(opScalarOf(nm.opElem), 2);
    // One read per element keeps the declaration count `predictPanelDotSize`
    // forecasts; the two reads of one address merge into a single load.
    const auto pairAt = [&] {
      msl::Expr *lane = c.binary(msl::BinOp::Add,
                                 c.binary(msl::BinOp::Mul, c.var(nm.fragRow),
                                          c.lit(src.leadingDim.constant())),
                                 c.var(nm.fragCol));
      return c.deref(c.cast(pair.pointerTo(msl::AddrSpace::Threadgroup),
                            c.binary(msl::BinOp::Add, fragAt(), lane)));
    };
    into.push_back(c.assign(fragElemExpr(c, name, 0), c.member(pairAt(), "x")));
    into.push_back(c.assign(fragElemExpr(c, name, 1), c.member(pairAt(), "y")));
  } else if (src.transpose) {
    into.push_back(
        c.exprStmt(c.call(msl::builtin::sg::Load,
                          {c.var(name), fragAt(), src.leadingDim.expr(c),
                           c.call("ulong2", {c.lit(0)}), c.litBool(true)})));
  } else {
    into.push_back(
        c.exprStmt(c.call(msl::builtin::sg::Load,
                          {c.var(name), fragAt(), src.leadingDim.expr(c)})));
  }
  cache.put(row, kIndex, name);
  return name;
}

inline msl::Expr *kTermExpr(msl::Context &c, KStep::Offset o,
                            const msl::Str &loopVar) {
  if (!o.fromLoopVar)
    return c.lit(o.constant);
  return c.binary(msl::BinOp::Mul, c.var(loopVar), c.lit(o.scale));
}

inline msl::Stmt *sgStore(msl::Context &c, const msl::Str &frag,
                          const msl::Str &buf, msl::Expr *off, int64_t ld) {
  return c.exprStmt(c.call(
      msl::builtin::sg::Store,
      {c.var(frag), c.binary(msl::BinOp::Add, c.var(buf), off), c.lit(ld)}));
}

inline msl::Stmt *sgMma(msl::Context &c, const msl::Str &acc, const msl::Str &a,
                        const msl::Str &b) {
  return c.exprStmt(c.call(msl::builtin::sg::MultiplyAccumulate,
                           {c.var(acc), c.var(a), c.var(b), c.var(acc)}));
}

inline void emitAccumStore(msl::Context &c, msl::Block &body,
                           const PanelTile &t, const PanelNames &nm,
                           const WarpSlot &s, const msl::Str &accName) {
  const TileView cv = t.cView();
  msl::Expr *off = fragOffset(c, cv, {s.mi, s.ni}, nullptr, nm.warpId);
  body.push_back(sgStore(c, accName, nm.poolC, off, cv.strideAt(0)));
}

// Empty for the single-tile case. Includes the batch, since two slices' tiles
// share m/n/k.
inline msl::Str tileTag(const PanelTile &t) {
  msl::Str tag;
  if (t.batch != 0)
    tag = "_s" + std::to_string(t.batch);
  if (t.m.lo == 0 && t.n.lo == 0 && t.k.lo == 0)
    return tag;
  return tag + "_" + std::to_string(t.m.lo) + "_" + std::to_string(t.n.lo) +
         "_" + std::to_string(t.k.lo);
}

inline msl::Str panelAccName(const PanelTile &t, const PanelNames &nm,
                             int acc) {
  msl::Str tag;
  if (t.batch != 0)
    tag = "_s" + std::to_string(t.batch);
  if (t.m.lo != 0 || t.n.lo != 0)
    tag += "_" + std::to_string(t.m.lo) + "_" + std::to_string(t.n.lo);
  const msl::Str join = tag.empty() ? msl::Str() : tag + "_";
  return nm.acc + join + std::to_string(acc);
}

// Distinct accumulator count a panel tile declares across all warp blocks.
// Shared by emitPanelAccumDecls and predictPanelDotSize so they never drift.
inline int panelAccCount(const WarpProgram &prog, const WarpGrid &grid) {
  int accCount = 0;
  for (int64_t w = 0; w < prog.blockCount(grid.numWarps); ++w)
    for (const WarpSlot &s : prog.slots(w, grid.mT, grid.nT, grid.numWarps))
      accCount = std::max(accCount, s.acc + 1);
  return accCount;
}

// Unified rolled/unrolled K-loop emitter shared by EmitDirect and EmitPanel.
template <class StepFn>
inline void emitMmaKLoop(msl::Context &c, msl::Block &body,
                         const std::vector<WarpSlot> &slots, int64_t kSteps,
                         int64_t kLimitElems, bool rollK, const msl::Str &kVar,
                         StepFn &&emitStep) {
  if (rollK) {
    msl::Block inner;
    emitStep(inner, KStep::rolled(), 0);
    msl::For *loop =
        c.forStmt(c.declStmt(msl::Context::i32(), kVar, c.lit(0)),
                  c.binary(msl::BinOp::Lt, c.var(kVar), c.lit(kLimitElems)),
                  c.assignOp(msl::BinOp::Add, c.var(kVar), c.lit(kSgFragDim)),
                  std::move(inner));
    const int64_t perTrip = std::max<int64_t>(1, (int64_t)slots.size());
    loop->unrollCount = std::min<int64_t>(
        std::max<int64_t>(1, cost::kUnrollCount / perTrip), kSteps);
    body.push_back(loop);
  } else {
    for (int64_t ki = 0; ki < kSteps; ++ki)
      emitStep(body, KStep::unrolled(ki), ki);
  }
}

// Individually named because an array of fragments defeats SROA and lands in
// stack memory.
inline void emitPanelAccumDecls(msl::Context &c, msl::Block &body,
                                const PanelTile &t, const PanelNames &nm,
                                const WarpProgram &prog, const WarpGrid &grid) {
  const int accCount = panelAccCount(prog, grid);
  for (int a = 0; a < accCount; ++a)
    body.push_back(c.declStmt(
        kSimdgroup8x8.mslTypeNode(nm.accElem), panelAccName(t, nm, a),
        c.call(kSimdgroup8x8.zeroCtor(nm.accElem), {c.litF(0.0)})));
}

// K steps outermost, slots within. An A fragment serves every slot in its row,
// a B fragment every slot in its column.
inline void emitPanelMma(msl::Context &c, msl::Block &body, const PanelTile &t,
                         const PanelNames &nm, const OperandSource &a,
                         const std::vector<WarpSlot> &slots, bool rollK,
                         FragShare share = {}) {
  const msl::Str tag = tileTag(t);
  const msl::Str join = tag.empty() ? msl::Str() : tag + "_";
  const auto accNameOf = [&](const WarpSlot &s) {
    return panelAccName(t, nm, s.acc);
  };

  // B's K axis is its row axis, so its fragments move along columns.
  const TileView bv = t.bView();
  OperandSource b;
  b.buffer = nm.poolB;
  b.leadingDim = Stride(bv.strideAt(0));
  b.fragAxis = OperandSource::FragAxis::Cols;

  DirectNames na, nb;
  static_cast<MmaNames &>(na) = nm;
  static_cast<MmaNames &>(nb) = nm;
  na.frag = nm.fragA + join;
  nb.frag = nm.fragB + join;

  const bool shared = share.active() && !rollK;
  FragCache localA, localB;
  int localCounter = 0;
  FragCache &aCache = shared ? *share.a : localA;
  FragCache &bCache = shared ? *share.b : localB;
  int &counter = shared ? *share.counter : localCounter;

  auto step = [&](msl::Block &into, KStep k, int64_t kIndex) {
    msl::Block &decls = shared ? *share.decls : into;
    // Two passes: issue every distinct fragment load before the MMAs to hide
    // threadgroup load latency, matching EmitDirect's schedule. The second pass
    // hits the fragment cache populated by the first.
    const auto frags = [&](const WarpSlot &s) {
      msl::Expr *kFrags = kTermExpr(c, k.kOffset(1), nm.kVar);
      const msl::Str fa = loadFrag(c, into, decls, aCache, a, s.mi, kIndex,
                                   a.kOffsetOf(c, kFrags), na, counter);
      const msl::Str fb = loadFrag(c, into, decls, bCache, b, s.ni, kIndex,
                                   b.kOffsetOf(c, kFrags), nb, counter);
      return std::pair(fa, fb);
    };
    for (const WarpSlot &s : slots)
      frags(s);
    for (const WarpSlot &s : slots) {
      const auto [fa, fb] = frags(s);
      into.push_back(sgMma(c, accNameOf(s), fa, fb));
    }
  };

  emitMmaKLoop(c, body, slots, t.kSteps(), t.k.size(), rollK, nm.kVar, step);
}

// Must count exactly what the emitDot panel walk makes emitPanelMma emit for
// this form; emitKernel infers the unrolled size from these counts and a
// measured rolled body.
inline PanelMmaSize predictPanelDotSize(const DotFacts &f, const Panel &p,
                                        bool rollK) {
  PanelMmaSize out;
  std::map<std::array<int64_t, 5>, FragCache> sharedA, sharedB;
  const msl::Str mark = "x";
  forEachPanelTile(f, p, [&](const PanelTile &t) {
    const WarpGrid grid = panelWarpGrid(t, warpsFor(f), f.numWarps);
    const WarpProgram prog = planWarpProgram(grid);
    if (t.k.lo == 0) {
      const int accCount = panelAccCount(prog, grid);
      out.decls += accCount;
      out.fragDecls += accCount;
    }
    for (int64_t w = 0; w < prog.blockCount(grid.numWarps); ++w) {
      const std::vector<WarpSlot> slots =
          prog.slots(w, grid.mT, grid.nT, grid.numWarps);
      if (slots.empty())
        continue;
      const int64_t block = prog.guardWarp(w).value_or(-1);
      FragCache localA, localB;
      FragCache &a =
          rollK ? localA : sharedA[{block, t.batch, t.m.lo, t.k.lo, t.n.lo}];
      FragCache &b =
          rollK ? localB : sharedB[{block, t.batch, t.n.lo, t.k.lo, 0}];
      const int64_t steps = rollK ? 1 : t.kSteps();
      if (rollK)
        out.decls += 1;
      for (int64_t ki = 0; ki < steps; ++ki)
        for (const WarpSlot &sl : slots) {
          if (a.lookup(sl.mi, ki).empty()) {
            a.put(sl.mi, ki, mark);
            out.decls += 1;
            out.fragDecls += 1;
          }
          if (b.lookup(sl.ni, ki).empty()) {
            b.put(sl.ni, ki, mark);
            out.decls += 1;
            out.fragDecls += 1;
          }
          out.mma += 1;
        }
    }
  });
  return out;
}

inline void
emitFragmentReadback(msl::Context &c, msl::Block &body,
                     const ReadbackPlan &plan,
                     const msl::SmallVec<msl::Str, 8> &names,
                     const msl::SmallVec<msl::Str, 8> &bases, ElemType regElem,
                     const std::function<msl::Str(int64_t)> &accName) {
  for (std::size_t r = 0; r < plan.regs.size() && r < names.size(); ++r) {
    if (plan.regs[r].acc < 0)
      continue;
    msl::Expr *value =
        fragElemExpr(c, accName(plan.regs[r].acc), plan.regs[r].elem);
    if (regElem.kind == ElemType::Kind::Int)
      value = c.cast(mslTypeOf(regElem), value);
    if (r < bases.size() && !bases[r].empty())
      value = c.binary(msl::BinOp::Add, value, c.var(bases[r]));
    body.push_back(c.assign(c.var(names[r]), value));
  }
}

// The reverse of the readback's add: a C that arrives in registers seeds the
// fragment elements it would have been added to, so the MMAs accumulate onto it
// and it is not held live beside them.
inline void emitFragmentSeed(msl::Context &c, msl::Block &body,
                             const ReadbackPlan &plan,
                             const msl::SmallVec<msl::Str, 8> &bases,
                             const std::function<msl::Str(int64_t)> &accName) {
  for (std::size_t r = 0; r < plan.regs.size() && r < bases.size(); ++r) {
    if (plan.regs[r].acc < 0 || bases[r].empty())
      continue;
    body.push_back(
        c.assign(fragElemExpr(c, accName(plan.regs[r].acc), plan.regs[r].elem),
                 c.var(bases[r])));
  }
}

// Every read-back register has an f32 base, as float fragments hold.
inline bool seedsFromBases(const ReadbackPlan &plan,
                           const msl::SmallVec<msl::Str, 8> &bases,
                           ElemType regElem, const msl::Str &accElem) {
  if (!(regElem == f32()) || accElem != "float" || bases.empty())
    return false;
  for (std::size_t r = 0; r < plan.regs.size(); ++r)
    if (plan.regs[r].acc >= 0 && (r >= bases.size() || bases[r].empty()))
      return false;
  return true;
}

inline std::function<msl::Str(int64_t)> directAccName(const MmaNames &nm) {
  return [acc = nm.acc](int64_t a) { return acc + std::to_string(a); };
}

inline void emitPanelTile(msl::Context &c, msl::Block &body, const PanelTile &t,
                          const PanelNames &nm, const PanelInputs &in,
                          const PanelCoords &coords, const WarpGrid &grid,
                          const WarpProgram &prog, FragReuse *reuse = nullptr) {
  for (PanelPhase ph : phasesOf(t)) {
    if (needsBarrierBefore(ph))
      body.push_back(c.barrier());

    switch (ph) {
    // Staging and readback use the staged views; the MMA uses the plain ones.
    case PanelPhase::StageA:
      emitStage(c, body, t.aStagedView(), nm.poolA, in.aActions, in.aNames,
                coords.a, in.aElem);
      break;
    case PanelPhase::StageB:
      emitStage(c, body, t.bStagedView(), nm.poolB, in.bActions, in.bNames,
                coords.b, in.bElem);
      break;
    case PanelPhase::Mma:
      if (t.k.lo == 0)
        emitPanelAccumDecls(c, body, t, nm, prog, grid);
      emitWarpBlocks(
          c, body, prog, grid, nm.warpId,
          [&](msl::Block &inner, const std::vector<WarpSlot> &slots,
              int64_t w) {
            FragShare share;
            if (reuse)
              share = reuse->shareFor(t, prog.guardWarp(w).value_or(-1));
            emitPanelMma(c, inner, t, nm, in.a, slots, in.rollK, share);
          });
      break;
    case PanelPhase::Drain:
      emitWarpBlocks(
          c, body, prog, grid, nm.warpId,
          [&](msl::Block &inner, const std::vector<WarpSlot> &slots, int64_t) {
            for (const WarpSlot &s : slots)
              emitAccumStore(c, inner, t, nm, s, panelAccName(t, nm, s.acc));
          });
      break;
    case PanelPhase::Readback:
      emitReadback(c, body, t.cStagedView(), nm.poolC, in.cActions, in.cNames,
                   in.cBases, coords.c, in.cElem, in.cRegElem);
      break;
    case PanelPhase::Rename:
      emitWarpBlocks(
          c, body, prog, grid, nm.warpId,
          [&](msl::Block &inner, const std::vector<WarpSlot> &, int64_t) {
            emitFragmentReadback(
                c, inner, in.cRename, in.cNames, in.cBases, in.cRegElem,
                [&](int64_t a) { return panelAccName(t, nm, (int)a); });
          });
      break;
    }
  }
}

} // namespace agpu

#endif // AGPU_EMIT_PANEL_H
