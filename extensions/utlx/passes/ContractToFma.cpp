/// Fuse `a * b + c` into `math.fma` the way fork TLX's LLVM does, when FP
/// fusion is on.
///
/// With FP fusion on, the fork's LLVM contracts a float multiply into the add
/// or subtract that takes it, the first operand's multiply when both are
/// multiplies (DAGCombiner's fadd/fsub FMA folds); e.g. norm_residual_norm's
/// `alpha * stream + beta * normed` becomes fma(alpha, stream, beta * normed).
/// Stock Triton 3.9's LLVM decides on IR the SLP vectorizer has already
/// reshaped: it can pack both products of such a sum into one vector multiply,
/// and then fuses neither. Kernels that must agree bit for bit (the fused
/// all_reduce_norm_residual_norm boundary and norm_residual_norm) then differ
/// in the last bit. Forming the FMAs here, on TTGIR, makes the choice the
/// fork's whatever the vectorizer does.
///
///   addf(mulf(a, b), c) -> fma(a, b, c)        (also when c is a mulf)
///   addf(c, mulf(a, b)) -> fma(a, b, c)
///   subf(mulf(a, b), c) -> fma(a, b, -c)
///   subf(c, mulf(a, b)) -> fma(-a, b, c)
///
/// Only multiplies in the same block as the add, whose result has no other use
/// (possibly through a convert_layout that only renames registers).

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"

namespace {

namespace ttg = mlir::triton::gpu;

// A convert_layout that only renames registers: LLVM sees straight through it.
bool isTrivial(ttg::ConvertLayoutOp cvt) {
  auto src = cast<mlir::RankedTensorType>(cvt.getSrc().getType());
  auto dst = cast<mlir::RankedTensorType>(cvt.getType());
  return ttg::toLinearLayout(src) == ttg::toLinearLayout(dst);
}

// The single-use multiply `v` is computed by in `user`'s block, possibly
// behind a register-renaming convert_layout, and the ops to erase with it.
struct Product {
  mlir::arith::MulFOp mul;
  ttg::ConvertLayoutOp cvt;
};

std::optional<Product> fusableMul(mlir::Value v, mlir::Operation *user) {
  ttg::ConvertLayoutOp cvt = v.getDefiningOp<ttg::ConvertLayoutOp>();
  if (cvt) {
    if (!cvt->hasOneUse() || !isTrivial(cvt))
      return std::nullopt;
    v = cvt.getSrc();
  }
  auto mul = v.getDefiningOp<mlir::arith::MulFOp>();
  if (!mul || mul->getBlock() != user->getBlock() || !mul->hasOneUse())
    return std::nullopt;
  return Product{mul, cvt};
}

// `x` in `type`'s layout (a register renaming, as the product's conversion).
mlir::Value as(mlir::OpBuilder &b, mlir::Location loc, mlir::Value x,
               mlir::Type type) {
  if (x.getType() == type)
    return x;
  return ttg::ConvertLayoutOp::create(b, loc, type, x);
}

class UTLXContractToFmaPass
    : public mlir::PassWrapper<UTLXContractToFmaPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXContractToFmaPass)

  llvm::StringRef getArgument() const override {
    return "utlx-contract-to-fma";
  }
  llvm::StringRef getDescription() const override {
    return "Fuse float multiply-adds into math.fma as fork TLX's LLVM does";
  }

  void runOnOperation() override {
    llvm::SmallVector<mlir::Operation *> candidates;
    getOperation().walk([&](mlir::Operation *op) {
      if (isa<mlir::arith::AddFOp, mlir::arith::SubFOp>(op))
        candidates.push_back(op);
    });
    for (mlir::Operation *op : candidates) {
      mlir::Value lhs = op->getOperand(0), rhs = op->getOperand(1);
      bool isSub = isa<mlir::arith::SubFOp>(op);
      std::optional<Product> product = fusableMul(lhs, op);
      bool fromLhs = product.has_value();
      if (!product)
        product = fusableMul(rhs, op);
      if (!product)
        continue;
      mlir::OpBuilder b(op);
      auto loc = op->getLoc();
      mlir::Type type = op->getResult(0).getType();
      mlir::Value a = as(b, loc, product->mul.getLhs(), type);
      mlir::Value c = as(b, loc, product->mul.getRhs(), type);
      mlir::Value other = fromLhs ? rhs : lhs;
      if (isSub && fromLhs)
        other = mlir::arith::NegFOp::create(b, loc, other);
      if (isSub && !fromLhs)
        a = mlir::arith::NegFOp::create(b, loc, a);
      mlir::Value fused = mlir::math::FmaOp::create(b, loc, a, c, other);
      op->getResult(0).replaceAllUsesWith(fused);
      op->erase();
      if (product->cvt)
        product->cvt->erase();
      product->mul->erase();
    }
  }
};

} // namespace

namespace utlx {

std::unique_ptr<mlir::Pass> createContractToFmaPass() {
  return std::make_unique<UTLXContractToFmaPass>();
}
void registerContractToFmaPass() {
  mlir::PassRegistration<UTLXContractToFmaPass>();
}

} // namespace utlx
