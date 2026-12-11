/// Keep reductions and scans in the layout a kernel pinned.
///
/// Fork TLX wraps the layout of tlx.require_layout(..., pin=True) (the
/// default) and of tlx.local_load(..., layout=...) as #tlx.user_layout, which
/// the fork's layout passes treat as fixed. Kernels rely on that for bits, not
/// just speed: a reduction's order follows its operand's layout, so two kernels
/// that sum the same values in the same pinned layout get the same result
/// (e.g. tlx.ops.moe_finalize_sharded and the finalize inside tpmoe_mxfp4).
///
/// Stock RemoveLayoutConversions treats every convert_layout as removable and
/// may move a reduction into the layout of its producers. Here the frontend
/// marks pinned tlx.require_layout ops with `utlx.pinned`;
/// utlx-record-pinned-layouts, run on TTIR right before the uTLX conversion
/// lowers them (explicit layouts are already in the types), records on each
/// tt.reduce / tt.scan whose operand is computed from such a value (through
/// region-free ops in that layout or in none) that layout as
/// `utlx.pinned_layout`.
/// utlx-keep-pinned-layouts, run after the last layout pass, puts back each
/// reduction or scan that moved, converting its operands and results around it,
/// in place of the element-reordering tt.reshape tl.sum(x) puts in front of it.
/// Elementwise ops do not depend on the layout and are left where the layout
/// passes put them.

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {

constexpr llvm::StringLiteral kPinnedAttr = "utlx.pinned";
constexpr llvm::StringLiteral kPinnedLayoutAttr = "utlx.pinned_layout";

mlir::Attribute encodingOf(mlir::Value v) {
  auto tensorTy = dyn_cast<mlir::RankedTensorType>(v.getType());
  return tensorTy ? tensorTy.getEncoding() : mlir::Attribute();
}

// The layout of the pinned tlx.require_layout `v` is computed from, through
// region-free ops on tensors of `v`'s shape that are in that layout or in
// none (the frontend leaves e.g. tl.inline_asm_elementwise results without
// one); null if there is none, or more than one.
mlir::Attribute pinnedSource(mlir::Value v) {
  auto shape = cast<mlir::RankedTensorType>(v.getType()).getShape();
  mlir::Attribute encoding = encodingOf(v);
  auto follows = [&](mlir::Value w) {
    auto tensorTy = dyn_cast<mlir::RankedTensorType>(w.getType());
    return tensorTy && tensorTy.getShape() == shape &&
           (!tensorTy.getEncoding() || !encoding ||
            tensorTy.getEncoding() == encoding);
  };
  llvm::SmallVector<mlir::Value> worklist = {v};
  llvm::SmallPtrSet<mlir::Operation *, 16> seen;
  mlir::Attribute found;
  while (!worklist.empty()) {
    mlir::Operation *op = worklist.pop_back_val().getDefiningOp();
    if (!op || !seen.insert(op).second)
      continue;
    // Unpinned requires (the frontend's own layout plumbing) are followed.
    if (op->getName().getStringRef() == "tlx.require_layout" &&
        op->hasAttr(kPinnedAttr)) {
      mlir::Attribute pinned = encodingOf(op->getResult(0));
      if (encoding && pinned != encoding)
        continue;
      if (found && found != pinned)
        return {};
      found = pinned;
      continue;
    }
    if (op->getNumRegions() != 0 || !llvm::all_of(op->getResults(), follows))
      continue;
    for (mlir::Value operand : op->getOperands())
      if (follows(operand))
        worklist.push_back(operand);
  }
  return found;
}

class UTLXRecordPinnedLayoutsPass
    : public mlir::PassWrapper<UTLXRecordPinnedLayoutsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXRecordPinnedLayoutsPass)

  llvm::StringRef getArgument() const override {
    return "utlx-record-pinned-layouts";
  }
  llvm::StringRef getDescription() const override {
    return "Record the pinned layout of each reduction and scan";
  }

  void runOnOperation() override {
    getOperation().walk([](mlir::Operation *op) {
      if (!isa<tt::ReduceOp, tt::ScanOp>(op) || op->getNumOperands() == 0)
        return;
      if (mlir::Attribute encoding = pinnedSource(op->getOperand(0)))
        op->setAttr(kPinnedLayoutAttr, encoding);
    });
  }
};

// The type `result` of `op` has with its operands in `encoding`.
mlir::Type resultTypeIn(mlir::Operation *op, mlir::Value result,
                        mlir::Attribute encoding) {
  auto tensorTy = dyn_cast<mlir::RankedTensorType>(result.getType());
  if (!tensorTy)
    return result.getType();
  if (auto reduce = dyn_cast<tt::ReduceOp>(op))
    return tensorTy.cloneWithEncoding(ttg::SliceEncodingAttr::get(
        op->getContext(), reduce.getAxis(),
        cast<ttg::DistributedEncodingTrait>(encoding)));
  return tensorTy.cloneWithEncoding(encoding);
}

// Whether `op`'s operands and results already have the types they have in
// `encoding`.
bool inLayout(mlir::Operation *op, mlir::Attribute encoding) {
  return llvm::all_of(
             op->getOperands(),
             [&](mlir::Value v) { return encodingOf(v) == encoding; }) &&
         llvm::all_of(op->getResults(), [&](mlir::Value r) {
           return r.getType() == resultTypeIn(op, r, encoding);
         });
}

void rebuildInLayout(mlir::Operation *op, mlir::Attribute encoding) {
  mlir::OpBuilder b(op);
  for (mlir::OpOperand &operand : op->getOpOperands()) {
    auto tensorTy = cast<mlir::RankedTensorType>(operand.get().getType());
    operand.set(ttg::ConvertLayoutOp::create(
        b, op->getLoc(), tensorTy.cloneWithEncoding(encoding), operand.get()));
  }
  b.setInsertionPointAfter(op);
  for (mlir::Value result : op->getResults()) {
    mlir::Type oldTy = result.getType();
    mlir::Type newTy = resultTypeIn(op, result, encoding);
    if (newTy == oldTy)
      continue;
    result.setType(newTy);
    auto back = ttg::ConvertLayoutOp::create(b, op->getLoc(), oldTy, result);
    result.replaceAllUsesExcept(back, back);
  }
  // A scan's combine region takes and yields scalars, a reduce's too; only the
  // op's own tensor types change.
}

class UTLXKeepPinnedLayoutsPass
    : public mlir::PassWrapper<UTLXKeepPinnedLayoutsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXKeepPinnedLayoutsPass)

  llvm::StringRef getArgument() const override {
    return "utlx-keep-pinned-layouts";
  }
  llvm::StringRef getDescription() const override {
    return "Put reductions and scans back in the layout the kernel pinned";
  }

  void runOnOperation() override {
    llvm::SmallVector<std::pair<mlir::Operation *, mlir::Attribute>> moved;
    getOperation().walk([&](mlir::Operation *op) {
      mlir::Attribute encoding = op->getAttr(kPinnedLayoutAttr);
      if (encoding && isa<tt::ReduceOp, tt::ScanOp>(op))
        moved.emplace_back(op, encoding);
    });
    for (auto [op, encoding] : moved) {
      // tl.sum(x) and friends reduce a same-shape tt.reshape of `x` that may
      // reorder elements: one between two layouts lowers to a register
      // renaming that permutes the values, and the canonicalizer folds a
      // convert_layout in front of it into it. Convert `x` to the pinned
      // layout in its place.
      if (auto reshape = op->getOperand(0).getDefiningOp<tt::ReshapeOp>())
        if (reshape.getAllowReorder() &&
            reshape.getSrc().getType().getShape() ==
                reshape.getType().getShape()) {
          mlir::OpBuilder b(op);
          auto src = reshape.getSrc();
          op->setOperand(0,
                         ttg::ConvertLayoutOp::create(
                             b, reshape.getLoc(),
                             src.getType().cloneWithEncoding(encoding), src));
          if (reshape->use_empty())
            reshape->erase();
        }
      if (!inLayout(op, encoding))
        rebuildInLayout(op, encoding);
    }
  }
};

} // namespace

namespace utlx {

std::unique_ptr<mlir::Pass> createRecordPinnedLayoutsPass() {
  return std::make_unique<UTLXRecordPinnedLayoutsPass>();
}
void registerRecordPinnedLayoutsPass() {
  mlir::PassRegistration<UTLXRecordPinnedLayoutsPass>();
}

std::unique_ptr<mlir::Pass> createKeepPinnedLayoutsPass() {
  return std::make_unique<UTLXKeepPinnedLayoutsPass>();
}
void registerKeepPinnedLayoutsPass() {
  mlir::PassRegistration<UTLXKeepPinnedLayoutsPass>();
}

} // namespace utlx
