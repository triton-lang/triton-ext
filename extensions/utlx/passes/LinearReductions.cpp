/// Sum the elements a thread holds along a reduction axis one after the other,
/// as fork TLX does on AMD.
///
/// Fork TLX lowers the in-thread part of a reduction as a linear fold on AMD
/// (`enable_tree_reduction=False` is the fork's AMD default): one add per
/// element, in order along the axis. Stock Triton 3.9 always reduces those
/// elements as a tree of packed adds. A floating-point sum's bits depend on its
/// order, and the packed tree also lets LLVM contract the producer's products
/// into the adds (`v_pk_fma_f32`) where the fork rounds each one. tlx.ops
/// kernels rely on matching bits across kernels (e.g. tpmoe_mxfp4's fused
/// boundary against norm_residual_norm), so uTLX folds those elements here, in
/// the fork's order, and leaves only the cross-lane and cross-warp part to the
/// stock lowering.
///
/// Each float `tt.reduce` with an `arith.addf` combiner and more than two
/// elements per thread along its axis is rewritten as
///   tt.reshape (each register bit of the axis its own dimension)
///   -> tt.trans (those dimensions last) -> tt.split until one element is left
///   -> the fork's fold of the pieces with the combiner
///   -> tt.reshape back -> tt.reduce of what is left.
/// The reshapes, transpose and splits only rename the values each thread holds;
/// each piece goes through an empty inline asm so that, as on the fork, no
/// product is contracted into the fold.
///
/// The fork's order: when warps share the axis, every element of a thread in
/// order of its position along the axis; otherwise in register order, in runs
/// of the contiguous elements per thread when there are more than two runs,
/// each run's sum added to the total in turn.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/ADT/STLExtras.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {

// A dimension of the reshaped operand: one register bit of the axis, or a run
// of the axis's other bits (most significant first).
struct AxisDim {
  int64_t size;
  int regPos; // position among the axis's register bits, or -1
};

mlir::Value combine(mlir::OpBuilder &b, mlir::Operation *combiner,
                    mlir::Block &body, mlir::Value acc, mlir::Value cur) {
  mlir::IRMapping map;
  map.map(body.getArgument(0), acc);
  map.map(body.getArgument(1), cur);
  mlir::Operation *op = b.clone(*combiner, map);
  op->getResult(0).setType(acc.getType());
  return op->getResult(0);
}

// `v` behind an empty inline asm: LLVM cannot contract the product that
// computed it into the add that takes it. The fork's in-thread adds take FP32
// products as halves of packed multiplies, which LLVM does not contract either.
mlir::Value opaque(mlir::OpBuilder &b, mlir::Location loc, mlir::Value v) {
  return tt::ElementwiseInlineAsmOp::create(
             b, loc, mlir::TypeRange{v.getType()}, b.getStringAttr(""),
             b.getStringAttr("=v,0"), b.getBoolAttr(true),
             b.getI32IntegerAttr(1), mlir::ValueRange{v})
      ->getResult(0);
}

// The fold of `pieces` (indexed by register bits, bit t = the t-th register
// bit of the axis) in the fork's order.
mlir::Value foldInForkOrder(mlir::OpBuilder &b, mlir::Operation *combiner,
                            mlir::Block &body,
                            llvm::ArrayRef<mlir::Value> pieces,
                            llvm::ArrayRef<int64_t> axisOffsetOfBit,
                            bool warpsShareAxis, unsigned contig) {
  unsigned count = pieces.size();
  llvm::SmallVector<mlir::Value> opaquePieces;
  for (mlir::Value piece : pieces)
    opaquePieces.push_back(opaque(b, piece.getLoc(), piece));
  pieces = opaquePieces;
  llvm::SmallVector<unsigned> order(count);
  for (unsigned i = 0; i < count; ++i)
    order[i] = i;
  auto offset = [&](unsigned i) {
    int64_t off = 0;
    for (auto [t, bitOff] : llvm::enumerate(axisOffsetOfBit))
      if (i & (1u << t))
        off += bitOff;
    return off;
  };
  if (warpsShareAxis) {
    llvm::stable_sort(
        order, [&](unsigned l, unsigned r) { return offset(l) < offset(r); });
    mlir::Value acc = pieces[order[0]];
    for (unsigned i = 1; i < count; ++i)
      acc = combine(b, combiner, body, acc, pieces[order[i]]);
    return acc;
  }
  unsigned chunk = std::max(contig, 1u);
  bool chunked = llvm::divideCeil(count, chunk) > 2;
  if (!chunked)
    chunk = count;
  mlir::Value total;
  for (unsigned begin = 0; begin < count; begin += chunk) {
    mlir::Value part = pieces[order[begin]];
    for (unsigned i = begin + 1; i < std::min(begin + chunk, count); ++i)
      part = combine(b, combiner, body, part, pieces[order[i]]);
    total = total ? combine(b, combiner, body, total, part) : part;
  }
  return total;
}

// Rewrites `op` if it is a float sum with more than two elements per thread
// along its axis; returns whether it did.
bool linearize(tt::ReduceOp op) {
  if (op->getNumOperands() != 1)
    return false;
  mlir::Operation *combiner = op.getSingleCombiner();
  if (!combiner || !isa<mlir::arith::AddFOp>(combiner))
    return false;
  auto srcTy = cast<mlir::RankedTensorType>(op->getOperand(0).getType());
  if (!isa_and_nonnull<ttg::DistributedEncodingTrait>(srcTy.getEncoding()))
    return false;
  unsigned axis = op.getAxis();
  int64_t axisSize = srcTy.getShape()[axis];
  if (!llvm::isPowerOf2_64(axisSize))
    return false;
  auto *ctx = op.getContext();
  auto ll = ttg::toLinearLayout(srcTy);
  auto kReg = mlir::StringAttr::get(ctx, "register");
  auto kWarp = mlir::StringAttr::get(ctx, "warp");
  auto kBlock = mlir::StringAttr::get(ctx, "block");

  // Register bits along the axis, in register order. Bail on broadcast
  // registers and on bases that move more than the axis or more than one bit.
  llvm::SmallVector<int> regBitOfAxisBit(llvm::Log2_64(axisSize), -1);
  llvm::SmallVector<int64_t> axisOffsetOfRegBit;
  for (const auto &basis : ll.getBases().lookup(kReg)) {
    if (llvm::all_of(basis, [](int32_t v) { return v == 0; }))
      return false;
    if (basis[axis] == 0)
      continue;
    for (auto [d, v] : llvm::enumerate(basis))
      if (d != axis && v != 0)
        return false;
    if (!llvm::isPowerOf2_32(basis[axis]))
      return false;
    regBitOfAxisBit[llvm::Log2_32(basis[axis])] = axisOffsetOfRegBit.size();
    axisOffsetOfRegBit.push_back(basis[axis]);
  }
  unsigned numRegBits = axisOffsetOfRegBit.size();
  if (numRegBits < 2)
    return false;
  bool warpsShareAxis = false;
  for (auto dim : {kWarp, kBlock})
    for (const auto &basis : ll.getBases().lookup(dim))
      warpsShareAxis |= basis[axis] != 0;
  unsigned contig = ttg::toLinearEncoding(srcTy).getContigPerThread()[axis];

  // The axis as dimensions, most significant bit first.
  llvm::SmallVector<AxisDim> axisDims;
  for (int bit = regBitOfAxisBit.size() - 1; bit >= 0; --bit) {
    if (regBitOfAxisBit[bit] >= 0) {
      axisDims.push_back({2, regBitOfAxisBit[bit]});
    } else if (!axisDims.empty() && axisDims.back().regPos < 0) {
      axisDims.back().size *= 2;
    } else {
      axisDims.push_back({2, -1});
    }
  }
  llvm::SmallVector<int64_t> shape1;
  llvm::SmallVector<int> regPosOfDim;
  for (auto [d, size] : llvm::enumerate(srcTy.getShape())) {
    if (d != axis) {
      shape1.push_back(size);
      regPosOfDim.push_back(-1);
      continue;
    }
    for (const AxisDim &ad : axisDims) {
      shape1.push_back(ad.size);
      regPosOfDim.push_back(ad.regPos);
    }
  }
  // The register dimensions last, the first register bit of the axis at the
  // end (split peels it first).
  llvm::SmallVector<int32_t> transOrder;
  for (auto [d, pos] : llvm::enumerate(regPosOfDim))
    if (pos < 0)
      transOrder.push_back(d);
  for (int t = numRegBits - 1; t >= 0; --t)
    transOrder.push_back(llvm::find(regPosOfDim, t) - regPosOfDim.begin());

  mlir::OpBuilder b(op);
  auto loc = op.getLoc();
  auto reshaped = tt::ReshapeOp::create(b, loc, shape1, op->getOperand(0));
  reshaped.setEfficientLayout(true);
  mlir::Value moved =
      tt::TransOp::create(b, loc, reshaped.getResult(), transOrder);

  llvm::SmallVector<mlir::Value> pieces = {moved};
  for (unsigned t = 0; t < numRegBits; ++t) {
    // After t splits, piece i holds register bits 0..t-1 = the bits of i.
    llvm::SmallVector<mlir::Value> next(pieces.size() * 2);
    for (auto [i, piece] : llvm::enumerate(pieces)) {
      auto split = tt::SplitOp::create(b, loc, piece);
      next[i] = split.getOutLHS();
      next[i | (1u << t)] = split.getOutRHS();
    }
    pieces = std::move(next);
  }

  mlir::Block &body = op.getCombineOp().front();
  mlir::Value folded = foldInForkOrder(
      b, combiner, body, pieces, axisOffsetOfRegBit, warpsShareAxis, contig);

  llvm::SmallVector<int64_t> shape2(srcTy.getShape());
  shape2[axis] = axisSize >> numRegBits;
  auto restored = tt::ReshapeOp::create(b, loc, shape2, folded);
  restored.setEfficientLayout(true);

  mlir::IRMapping map;
  map.map(op->getOperand(0), restored.getResult());
  auto newOp = cast<tt::ReduceOp>(b.clone(*op, map));
  auto restoredEnc = cast<ttg::DistributedEncodingTrait>(
      cast<mlir::RankedTensorType>(restored.getType()).getEncoding());
  for (auto [oldRes, newRes] :
       llvm::zip(op->getResults(), newOp->getResults())) {
    auto resTy = dyn_cast<mlir::RankedTensorType>(oldRes.getType());
    if (!resTy) {
      oldRes.replaceAllUsesWith(newRes);
      continue;
    }
    newRes.setType(resTy.cloneWithEncoding(
        ttg::SliceEncodingAttr::get(ctx, axis, restoredEnc)));
    mlir::Value back = newRes;
    if (newRes.getType() != resTy)
      back = ttg::ConvertLayoutOp::create(b, loc, resTy, newRes);
    oldRes.replaceAllUsesWith(back);
  }
  op->erase();
  return true;
}

class UTLXLinearReductionsPass
    : public mlir::PassWrapper<UTLXLinearReductionsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXLinearReductionsPass)

  llvm::StringRef getArgument() const override {
    return "utlx-linear-reductions";
  }
  llvm::StringRef getDescription() const override {
    return "Sum each thread's elements of a reduction in order, as fork TLX "
           "does on AMD";
  }

  void runOnOperation() override {
    llvm::SmallVector<tt::ReduceOp> reduces;
    getOperation().walk([&](tt::ReduceOp op) { reduces.push_back(op); });
    for (tt::ReduceOp op : reduces)
      linearize(op);
  }
};

} // namespace

namespace utlx {

std::unique_ptr<mlir::Pass> createLinearReductionsPass() {
  return std::make_unique<UTLXLinearReductionsPass>();
}
void registerLinearReductionsPass() {
  mlir::PassRegistration<UTLXLinearReductionsPass>();
}

} // namespace utlx
