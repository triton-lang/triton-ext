// Exports the Apple GPU passes and dialect through the Triton plugin API.

#include "Dialect/TritonAppleGPU/IR/Dialect.h"
#include "TritonAppleGPUToMSL/Passes.h"
#include "TritonAppleGPUTransforms/Passes.h"
#include "triton/Tools/PluginUtils.h"

#include <iterator>

namespace {

template <auto CreateFn>
void addZeroArgPass(mlir::PassManager *pm, const std::vector<std::string> &) {
  pm->addPass(CreateFn());
}

template <auto CreateFn> void registerZeroArgPass() {
  ::mlir::registerPass(
      []() -> std::unique_ptr<::mlir::Pass> { return CreateFn(); });
}

void addPrefetchLoads(mlir::PassManager *pm,
                      const std::vector<std::string> &args) {
  pm->addPass(mlir::triton::applegpu::createPrefetchLoadsPass(
      args.empty() ? 1 : std::stoi(args[0])));
}

void registerPrefetchLoads() {
  ::mlir::registerPass([]() -> std::unique_ptr<::mlir::Pass> {
    return mlir::triton::applegpu::createPrefetchLoadsPass(1);
  });
}

void addRollBatchAxis(mlir::PassManager *pm,
                      const std::vector<std::string> &args) {
  pm->addPass(mlir::triton::applegpu::createRollBatchAxisPass(
      args.empty() ? 1 : std::stoi(args[0])));
}

void registerRollBatchAxis() {
  ::mlir::registerPass([]() -> std::unique_ptr<::mlir::Pass> {
    return mlir::triton::applegpu::createRollBatchAxisPass();
  });
}

void addEmitMSL(mlir::PassManager *pm, const std::vector<std::string> &args) {
  pm->addPass(mlir::triton::applegpu::createEmitMSLPass(
      args.empty() ? std::string() : args[0]));
}

void registerEmitMSL() {
  ::mlir::registerPass([]() -> std::unique_ptr<::mlir::Pass> {
    return mlir::triton::applegpu::createEmitMSLPass();
  });
}

void insertAppleGPUDialect(mlir::DialectRegistry *registry) {
  registry->insert<mlir::triton::applegpu::TritonAppleGPUDialect>();
}

template <auto CreateFn>
constexpr mlir::triton::plugin::PassInfo simplePass(const char *name) {
  return {name, "0.1.0", addZeroArgPass<CreateFn>,
          registerZeroArgPass<CreateFn>};
}

} // namespace

using namespace mlir::triton;

TRITON_PLUGIN_API plugin::PluginInfo *tritonGetPluginInfo() {
  namespace agpu_p = mlir::triton::applegpu;
  static plugin::PassInfo passes[] = {
      simplePass<agpu_p::createAccelerateAppleMatmulPass>("accelerate_matmul"),
      simplePass<agpu_p::createStoreShuffleLayoutPass>("store_shuffle_layout"),
      simplePass<agpu_p::createMaskSelectArmLoadsPass>("mask_select_arm_loads"),
      simplePass<agpu_p::createAtomicLaneLayoutPass>("atomic_lane_layout"),
      simplePass<agpu_p::createReduceThroughLayoutChangePass>(
          "reduce_through_layout_change"),
      {"prefetch_loads", "0.1.0", addPrefetchLoads, registerPrefetchLoads},
      {"roll_batch_axis", "0.1.0", addRollBatchAxis, registerRollBatchAxis},
      {"emit_msl", "0.1.0", addEmitMSL, registerEmitMSL},
  };

  static plugin::DialectInfo dialects[] = {
      {"TritonAppleGPU", "0.1.0", insertAppleGPUDialect},
  };

  static plugin::PluginInfo info = {
      TRITON_PLUGIN_API_VERSION,
      "TritonAppleGPUBackend",
      "0.1.0",
      passes,
      std::size(passes),
      dialects,
      std::size(dialects),
      nullptr,
      0, // numOps
      TRITON_VERSION,
  };
  return &info;
}
