/// LowerWaveVote: lower tlx.wave_vote to llvm.amdgcn.ballot.
///
/// tlx.wave_vote is uTLX's stand-in for fbtriton's ttg.warp_vote: a vote that
/// stays inside the executing wavefront, with no cross-wave reduction and no
/// workgroup barrier. Upstream Triton has no such op and no plugin hook into
/// its TritonGPU-to-LLVM patterns, so the op passes through that conversion
/// untouched (the AMD conversion is partial and leaves the tlx dialect
/// legal): a tensor predicate becomes an unrealized_conversion_cast of the
/// lowered register struct, a scalar predicate stays an i1. This pass runs
/// right after the conversion and emits
///
///   lane = OR (any) / AND (all) of the struct elements this lane holds
///   any: ballot(lane) != 0          all: ballot(!lane) == 0
///
/// The result is uniform within the wavefront, so a branch on it is a scalar
/// branch the whole wavefront takes or skips (fbtriton's
/// warp_predicate(wave_uniform=True) and FlyDSL's lazy-rescale ballot).

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace tlx = mlir::triton::tlx;
namespace ttg = mlir::triton::gpu;

namespace {

/// The i1 lane values the predicate holds in this lane, or empty on failure.
llvm::SmallVector<mlir::Value>
laneValues(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value pred) {
  llvm::SmallVector<mlir::Value> values;
  auto toI1 = [&](mlir::Value v) -> mlir::Value {
    auto intTy = mlir::dyn_cast<mlir::IntegerType>(v.getType());
    if (!intTy)
      return {};
    if (intTy.getWidth() == 1)
      return v;
    auto zero = mlir::LLVM::ConstantOp::create(
        builder, loc, intTy, builder.getIntegerAttr(intTy, 0));
    return mlir::LLVM::ICmpOp::create(builder, loc,
                                      mlir::LLVM::ICmpPredicate::ne, v, zero);
  };
  if (pred.getType().isInteger(1)) {
    values.push_back(pred);
    return values;
  }
  auto cast = pred.getDefiningOp<mlir::UnrealizedConversionCastOp>();
  if (!cast || cast.getNumOperands() != 1)
    return values;
  mlir::Value lowered = cast.getOperand(0);
  if (auto structTy =
          mlir::dyn_cast<mlir::LLVM::LLVMStructType>(lowered.getType())) {
    for (unsigned i = 0, e = structTy.getBody().size(); i < e; ++i) {
      mlir::Value elem =
          mlir::LLVM::ExtractValueOp::create(builder, loc, lowered, i);
      mlir::Value bit = toI1(elem);
      if (!bit)
        return {};
      values.push_back(bit);
    }
    return values;
  }
  if (mlir::Value bit = toI1(lowered))
    values.push_back(bit);
  return values;
}

class UTLXLowerWaveVotePass
    : public mlir::PassWrapper<UTLXLowerWaveVotePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXLowerWaveVotePass)

  llvm::StringRef getArgument() const override {
    return "utlx-lower-wave-vote";
  }
  llvm::StringRef getDescription() const override {
    return "Lower tlx.wave_vote to llvm.amdgcn.ballot after TritonGPU-to-LLVM "
           "conversion";
  }

  void runOnOperation() override {
    mlir::ModuleOp mod = getOperation();
    llvm::SmallVector<tlx::WaveVoteOp> votes;
    mod.walk([&](tlx::WaveVoteOp op) { votes.push_back(op); });
    if (votes.empty())
      return;

    unsigned waveSize = 64;
    if (auto attr =
            mod->getAttrOfType<mlir::IntegerAttr>(ttg::AttrNumThreadsPerWarp))
      waveSize = attr.getInt();
    auto *ctx = mod.getContext();
    auto i1 = mlir::IntegerType::get(ctx, 1);
    auto maskTy = mlir::IntegerType::get(ctx, waveSize);

    for (auto op : votes) {
      mlir::OpBuilder builder(op);
      auto loc = op.getLoc();
      bool isAny = op.getKind() == "any";
      auto values = laneValues(builder, loc, op.getPred());
      if (values.empty()) {
        op.emitError("utlx-lower-wave-vote must run right after "
                     "TritonGPU-to-LLVM conversion; the predicate is not a "
                     "lowered i1 value or register struct");
        return signalPassFailure();
      }
      mlir::Value lane = values.front();
      for (mlir::Value v : llvm::drop_begin(values))
        lane =
            isAny
                ? mlir::LLVM::OrOp::create(builder, loc, lane, v).getResult()
                : mlir::LLVM::AndOp::create(builder, loc, lane, v).getResult();
      if (!isAny) {
        auto one = mlir::LLVM::ConstantOp::create(builder, loc, i1,
                                                  builder.getBoolAttr(true));
        lane = mlir::LLVM::XOrOp::create(builder, loc, lane, one);
      }
      // rocdl.ballot by registered name, as ops/NewOps.cpp builds ROCDL ops:
      // the plugin links no ROCDL op definitions of its own.
      auto ballotName =
          mlir::RegisteredOperationName::lookup("rocdl.ballot", ctx);
      if (!ballotName) {
        op.emitError("uTLX: rocdl.ballot is not registered");
        return signalPassFailure();
      }
      mlir::OperationState ballotState(loc, *ballotName);
      ballotState.addOperands(lane);
      ballotState.addTypes(maskTy);
      mlir::Value ballot = builder.create(ballotState)->getResult(0);
      auto zero = mlir::LLVM::ConstantOp::create(
          builder, loc, maskTy, builder.getIntegerAttr(maskTy, 0));
      mlir::Value result = mlir::LLVM::ICmpOp::create(
          builder, loc,
          isAny ? mlir::LLVM::ICmpPredicate::ne : mlir::LLVM::ICmpPredicate::eq,
          ballot, zero);

      mlir::Operation *cast = op.getPred().getDefiningOp();
      op.getResult().replaceAllUsesWith(result);
      op.erase();
      if (cast && mlir::isa<mlir::UnrealizedConversionCastOp>(cast) &&
          cast->use_empty())
        cast->erase();
    }
  }
};

} // namespace

namespace utlx {

std::unique_ptr<mlir::Pass> createLowerWaveVotePass() {
  return std::make_unique<UTLXLowerWaveVotePass>();
}

void registerLowerWaveVotePass() {
  mlir::PassRegistration<UTLXLowerWaveVotePass>();
}

} // namespace utlx
