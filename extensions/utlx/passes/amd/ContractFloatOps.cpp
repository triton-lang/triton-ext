/// Mark LLVM float adds, subtracts and multiplies as contractable, as fork TLX
/// does before the LLVM optimizer when FP fusion is on.
///
/// Stock Triton 3.9 allows FP fusion only through TargetOptions in the code
/// generator; the fork's createTargetMachine also sets `contract` on every
/// fadd / fsub / fmul before optimize_module (and later LLVM ignores the
/// option). Without the flags LLVM does not move a multiply next to the add in
/// another block that consumes it, so e.g.
/// tlx.ops.all_reduce_norm_residual_norm computes `alpha * stream + beta *
/// normed` (alpha * stream issued before its spin-wait loop) without an FMA,
/// where the fork fuses the first product, and its new residual stream differs
/// in its last bit from norm_residual_norm's. make_llir's wrapper tags the
/// module `utlx.contract_fp` when FP fusion is on; this pass, right after the
/// TritonGPU-to-LLVM conversion, sets the flags and removes the tag.

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

namespace {

constexpr llvm::StringLiteral kContractAttr = "utlx.contract_fp";

template <typename OpT> void contract(OpT op) {
  op.setFastmathFlagsAttr(mlir::LLVM::FastmathFlagsAttr::get(
      op.getContext(),
      op.getFastmathFlags() | mlir::LLVM::FastmathFlags::contract));
}

class UTLXContractFloatOpsPass
    : public mlir::PassWrapper<UTLXContractFloatOpsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXContractFloatOpsPass)

  llvm::StringRef getArgument() const override {
    return "utlx-contract-float-ops";
  }
  llvm::StringRef getDescription() const override {
    return "Set `contract` on LLVM float adds, subtracts and multiplies";
  }

  void runOnOperation() override {
    mlir::ModuleOp mod = getOperation();
    if (!mod->hasAttr(kContractAttr))
      return;
    mod->removeAttr(kContractAttr);
    mod.walk([](mlir::Operation *op) {
      if (auto add = dyn_cast<mlir::LLVM::FAddOp>(op))
        contract(add);
      else if (auto sub = dyn_cast<mlir::LLVM::FSubOp>(op))
        contract(sub);
      else if (auto mul = dyn_cast<mlir::LLVM::FMulOp>(op))
        contract(mul);
    });
  }
};

} // namespace

namespace utlx {

std::unique_ptr<mlir::Pass> createContractFloatOpsPass() {
  return std::make_unique<UTLXContractFloatOpsPass>();
}
void registerContractFloatOpsPass() {
  mlir::PassRegistration<UTLXContractFloatOpsPass>();
}

} // namespace utlx
