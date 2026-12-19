// Preserve upstream's descriptor heuristics, then reconcile explicit TDM
// consumers with their LDS allocations before the enclosing pass is verified.
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "passes/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/Transforms/DescriptorMemoryLayouts.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/SetVector.h"

// AMD dialect/pass headers are not installed in Triton release wheels. The
// factory is exported by libtriton; use operation names below, as the plugin's
// TTIR conversion does, rather than requiring private AMD headers.
namespace mlir {
std::unique_ptr<Pass> createTritonAMDGPUOptimizeDescriptorEncoding();
}

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;
using namespace mlir;

namespace {

LogicalResult alignTDMDescriptors(ModuleOp mod) {
  // Descriptor updates and structured control flow preserve the same encoded
  // layout. Build undirected edges so an LDS use constrains both its producer
  // and every other value carrying that descriptor.
  DenseMap<Value, SmallVector<Value>> edges;
  auto tie = [&](ArrayRef<Value> values) {
    for (Value value : values) {
      if (!isa<tt::TensorDescType>(value.getType()))
        continue;
      for (Value other : values)
        if (other != value)
          edges[value].push_back(other);
    }
  };
  mod.walk([&](Operation *op) {
    if (op->getName().getStringRef() == "amdg.update_tensor_descriptor")
      tie({op->getOperand(0), op->getResult(0)});
    if (auto loop = dyn_cast<scf::WhileOp>(op)) {
      for (unsigned i = 0; i < loop.getNumOperands(); ++i)
        tie({loop.getOperand(i), loop.getBeforeArguments()[i],
             loop.getYieldOp().getOperand(i)});
      for (unsigned i = 0; i < loop.getNumResults(); ++i)
        tie({loop.getResult(i), loop.getAfterArguments()[i],
             loop.getConditionOp().getArgs()[i]});
    } else if (isa<scf::ForOp, scf::IfOp>(op)) {
      for (auto [i, result] : llvm::enumerate(op->getResults()))
        if (isa<tt::TensorDescType>(result.getType()))
          tie(tt::getTiedArgs(op, i));
    } else if (auto call = dyn_cast<tt::CallOp>(op)) {
      auto callee = SymbolTable::lookupNearestSymbolFrom<tt::FuncOp>(
          call, call.getCalleeAttr());
      if (!callee || callee.getBody().empty())
        return;
      for (auto [actual, formal] : llvm::zip_equal(
               call.getOperands(), callee.getBody().front().getArguments()))
        tie({actual, formal});
      callee.walk([&](tt::ReturnOp ret) {
        for (auto [result, returned] :
             llvm::zip_equal(call.getResults(), ret.getOperands()))
          tie({result, returned});
      });
    }
  });

  DenseMap<Value, Attribute> desired;
  bool failed = false;
  auto constrain = [&](Value descriptor, Value allocation, Operation *op) {
    auto memory = cast<ttg::MemDescType>(allocation.getType());
    Attribute layout = memory.getEncoding();
    // Unsupported encodings must continue to be rejected by the TDM verifier,
    // rather than inventing a descriptor for an incompatible allocation.
    if (!isa<ttg::PaddedSharedEncodingAttr, ttg::SwizzledSharedEncodingAttr>(
            layout))
      return;
    auto descType = cast<tt::TensorDescType>(descriptor.getType());
    auto tensor =
        RankedTensorType::get(descType.getShape(), descType.getElementType());
    layout = ttg::updateEncodingForShape(
        op, cast<ttg::SharedEncodingTrait>(layout), tensor);
    llvm::SetVector<Value> component;
    component.insert(descriptor);
    for (unsigned i = 0; i < component.size(); ++i)
      for (Value neighbor : edges[component[i]])
        component.insert(neighbor);
    for (Value value : component) {
      auto [it, inserted] = desired.try_emplace(value, layout);
      if (!inserted && it->second != layout) {
        op->emitError("TDM descriptor has incompatible LDS allocation layouts");
        failed = true;
        return;
      }
    }
  };
  mod.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    if (name == "amdg.async_tdm_copy_global_to_local" ||
        name == "amdg.async_tdm_copy_local_to_global") {
      constrain(op->getOperand(0), op->getOperand(1), op);
    } else if (name == "amdg.async_tdm_fused_copy_global_to_local") {
      // SameVariadicOperandSize: descriptors followed by destinations.
      unsigned members = op->getNumOperands() / 2;
      for (unsigned i = 0; i < members; ++i)
        constrain(op->getOperand(i), op->getOperand(members + i), op);
    } else if (name == "amdg.async_tdm_gather" ||
               name == "amdg.async_tdm_scatter") {
      constrain(op->getOperand(0), op->getOperand(2), op);
    }
  });
  if (failed)
    return failure();
  for (auto [value, layout] : desired) {
    auto type = cast<tt::TensorDescType>(value.getType());
    value.setType(tt::TensorDescType::get(type.getShape(),
                                          type.getElementType(), layout));
  }
  for (auto func : mod.getOps<tt::FuncOp>()) {
    if (func.getBody().empty())
      continue;
    SmallVector<Type> resultTypes(func.getResultTypes());
    func.walk([&](tt::ReturnOp ret) {
      resultTypes.assign(ret.getOperandTypes().begin(),
                         ret.getOperandTypes().end());
    });
    func.setFunctionType(FunctionType::get(
        func.getContext(), func.getBody().front().getArgumentTypes(),
        resultTypes));
  }
  return success();
}

class OptimizeAMDDescriptorEncodingPass
    : public PassWrapper<OptimizeAMDDescriptorEncodingPass,
                         OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(
      OptimizeAMDDescriptorEncodingPass)
  StringRef getArgument() const override {
    return "utlx-optimize-amd-descriptor-encoding";
  }
  StringRef getDescription() const override {
    return "Assign AMD descriptor layouts from explicit TDM allocations";
  }
  void runOnOperation() override {
    ModuleOp mod = getOperation();
    PassManager upstream(&getContext());
    // The upstream pass does not know explicit TDM allocations and can create
    // a temporary descriptor/allocation mismatch. Defer ONLY its intermediate
    // verification until reconciliation. Never disable the outer verifier.
    upstream.enableVerifier(false);
    upstream.addPass(createTritonAMDGPUOptimizeDescriptorEncoding());
    if (mlir::failed(upstream.run(mod))) {
      signalPassFailure();
      return;
    }
    if (mlir::failed(alignTDMDescriptors(mod))) {
      signalPassFailure();
      return;
    }
    if (mlir::failed(verify(mod)))
      signalPassFailure();
  }
};
} // namespace

namespace utlx {
std::unique_ptr<Pass> createOptimizeAMDDescriptorEncodingPass() {
  return std::make_unique<OptimizeAMDDescriptorEncodingPass>();
}
void registerOptimizeAMDDescriptorEncodingPass() {
  PassRegistration<OptimizeAMDDescriptorEncodingPass>();
}
} // namespace utlx
