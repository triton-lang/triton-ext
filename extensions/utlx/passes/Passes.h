#ifndef UTLX_PASSES_PASSES_H
#define UTLX_PASSES_PASSES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
class LLVMTypeConverter;
class PatternBenefit;
class RewritePatternSet;
} // namespace mlir

namespace utlx {

// NVIDIA passes
std::unique_ptr<mlir::Pass> createPruneUnusedBarriersPass();
void registerPruneUnusedBarriersPass();

std::unique_ptr<mlir::Pass> createPingPongPrepPass();
void registerPingPongPrepPass();

std::unique_ptr<mlir::Pass> createPingPongSyncPass();
void registerPingPongSyncPass();

std::unique_ptr<mlir::Pass> createLowerWarpBarrierArrivePass();
void registerLowerWarpBarrierArrivePass();

std::unique_ptr<mlir::Pass> createOptimizeDescriptorEncodingPass();
void registerOptimizeDescriptorEncodingPass();

// Give the kernel-argument descriptor `desc` the NVMMA layout of the shared
// view a TMA op copies through, updating the function signature. Returns
// whether the descriptor now matches.
bool matchTensorDescToSharedLayout(mlir::Value desc,
                                   mlir::Attribute sharedEncoding,
                                   bool allowDeviceRowDesc = false);

// Layout passes
std::unique_ptr<mlir::Pass> createDotOperandLocalLoadPass();
void registerDotOperandLocalLoadPass();
std::unique_ptr<mlir::Pass> createKeepLoadLayoutPass();
void registerKeepLoadLayoutPass();
std::unique_ptr<mlir::Pass> createRematDotOperandSlicesPass();
void registerRematDotOperandSlicesPass();
std::unique_ptr<mlir::Pass> createRecordPinnedLayoutsPass();
void registerRecordPinnedLayoutsPass();
std::unique_ptr<mlir::Pass> createKeepPinnedLayoutsPass();
void registerKeepPinnedLayoutsPass();
std::unique_ptr<mlir::Pass> createLinearReductionsPass();
void registerLinearReductionsPass();
std::unique_ptr<mlir::Pass> createContractToFmaPass();
void registerContractToFmaPass();

// AMD passes
std::unique_ptr<mlir::Pass> createOptimizeAMDDescriptorEncodingPass();
void registerOptimizeAMDDescriptorEncodingPass();
std::unique_ptr<mlir::Pass> createScaledDotRegisterClassPass(bool record);

std::unique_ptr<mlir::Pass> createFallbackAsyncCopyPass();
void registerFallbackAsyncCopyPass();

std::unique_ptr<mlir::Pass> createWidenUnalignedLoadsPass();
void registerWidenUnalignedLoadsPass();

std::unique_ptr<mlir::Pass> createWidenUnalignedBufferLoadsPass();
void registerWidenUnalignedBufferLoadsPass();

std::unique_ptr<mlir::Pass> createValidateAMDContiguityPass();
void registerValidateAMDContiguityPass();

std::unique_ptr<mlir::Pass> createKeepBufferOpLayoutPass();
void registerKeepBufferOpLayoutPass();
std::unique_ptr<mlir::Pass> createHideVolatileLoadsPass();
void registerHideVolatileLoadsPass();
std::unique_ptr<mlir::Pass> createRestoreVolatileLoadsPass();
void registerRestoreVolatileLoadsPass();
std::unique_ptr<mlir::Pass> createHideBufferOpBasesPass();
void registerHideBufferOpBasesPass();
std::unique_ptr<mlir::Pass> createRestoreBufferOpBasesPass();
void registerRestoreBufferOpBasesPass();
std::unique_ptr<mlir::Pass> createMarkBufferAccessesPass();
void registerMarkBufferAccessesPass();
std::unique_ptr<mlir::Pass> createLowerBufferAccessesPass();
void registerLowerBufferAccessesPass();

std::unique_ptr<mlir::Pass> createLowerWaveVotePass();
void registerLowerWaveVotePass();
std::unique_ptr<mlir::Pass> createContractFloatOpsPass();
void registerContractFloatOpsPass();
std::unique_ptr<mlir::Pass> createLowerRematerializedRangePass();
void registerLowerRematerializedRangePass();

std::unique_ptr<mlir::Pass> createAMDLowerBarrierOpsPass();
void registerAMDLowerBarrierOpsPass();

// AMD conversion patterns (not a standalone pass)
void populateAMDBarrierOpToLLVMPatterns(mlir::LLVMTypeConverter &typeConverter,
                                        mlir::RewritePatternSet &patterns,
                                        mlir::PatternBenefit benefit);

} // namespace utlx

#endif // UTLX_PASSES_PASSES_H
