/// Carry the amdg buffer ops uTLX creates at TTIR level through the stock
/// AMD TTGIR pipeline.
///
/// tlx.buffer_load, buffer_store and buffer_load_to_local lower to the amdg
/// buffer ops directly, as in the fork, so that the trusted `contiguity` and
/// the offsets' register layout reach the backend. Two stock passes need help.
///
/// Layout passes may rebuild a buffer op in another register layout (stock
/// Triton treats it as cheap to rematerialize), but `contiguity` is a promise
/// about the layout the kernel chose. The fork pins that layout
/// (tlx.preserve_layout). Here op creation records it in
/// `utlx.buffer_layout`, and utlx-keep-buffer-op-layout, run after the last
/// layout pass, rebuilds any op that moved in its recorded layout, converting
/// operands and results around it.
///
/// The fork's
/// CanonicalizePointers has patterns that rewrite those ops' scalar base when
/// it derives from a pointer argument the pass canonicalizes; stock Triton's
/// does not, and fails to legalize them. (Stock Triton only creates buffer
/// ops later, in ConvertToBufferOps.)
///
/// The pass collects the ops to rewrite by following pointer-typed values
/// from the arguments, so it stops at an integer:
///
/// - utlx-hide-buffer-op-bases, run directly before CanonicalizePointers,
///   routes each buffer op's base through tt.ptr_to_int / tt.int_to_ptr.
///   CanonicalizePointers then materializes the canonical pointer at the
///   ptr_to_int and leaves the buffer op alone.
/// - utlx-restore-buffer-op-bases, run directly after it, before anything
///   can fold the round trip, feeds the materialized pointer to the buffer op
///   again, so axis analysis sees the base as before.
///
/// The calls that cannot create the ops at TTIR level (e.g. offsets without an
/// explicit layout, which Coalesce has to lay out) are a tt.load / tt.store of
/// `base + offsets`, left to the stock
/// ConvertToBufferOps. That pass only converts an access whose pointer operand
/// is `splat(base) + offsets` itself and whose offsets it can prove below
/// 2 GB. It skips one whose pointer RemoveLayoutConversions or OptimizeEpilogue
/// put behind a ttg.convert_layout, or whose offsets are runtime values with
/// no `tt.pointer_range = 32` base. Such an access stays global, and a `.cv`
/// load or `.wt` store then lowers to a volatile access, which the backend
/// follows with `s_waitcnt vmcnt(0)`. The caller already promised a scalar
/// base and int32 offsets, so, as the fork does, uTLX makes it a buffer op
/// anyway:
///
/// - The frontend marks that `base + offsets` tt.addptr `utlx.buffer_ptr`.
/// - utlx-mark-buffer-accesses sets `utlx.buffer_access` on each tt.load /
///   tt.store whose pointer is a marked addptr, looking through layout
///   conversions. It runs right after ConvertTritonToTritonGPU and again right
///   before CanonicalizePointers: OptimizeEpilogue rebuilds stores without
///   their attributes, and CanonicalizePointers rebuilds the addptrs.
/// - utlx-lower-buffer-accesses, right after ConvertToBufferOps, makes each
///   marked access the stock pass left whose pointer is `splat(base) + i32
///   offsets` (possibly behind conversions) an amdg buffer op, with the
///   offsets converted to the access's layout and the contiguity the stock
///   pass would have given it.

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"

namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {

constexpr llvm::StringLiteral kHiddenBaseAttr = "utlx.hidden_buffer_base";
// Set when ops/NewOps.cpp creates the op.
constexpr llvm::StringLiteral kBufferLayoutAttr = "utlx.buffer_layout";

// The buffer ops uTLX creates. Each takes exactly one scalar pointer, its base.
bool isUTLXBufferOp(mlir::Operation *op) {
  llvm::StringRef name = op->getName().getStringRef();
  return name == "amdg.buffer_load" || name == "amdg.buffer_store" ||
         name == "amdg.buffer_load_to_local";
}

mlir::OpOperand *getBaseOperand(mlir::Operation *op) {
  for (mlir::OpOperand &operand : op->getOpOperands())
    if (mlir::isa<tt::PointerType>(operand.get().getType()))
      return &operand;
  return nullptr;
}

// The offsets operand: the first tensor operand after the base.
mlir::Value getOffsets(mlir::Operation *op) {
  mlir::OpOperand *base = getBaseOperand(op);
  if (!base)
    return {};
  for (mlir::Value operand :
       op->getOperands().drop_front(base->getOperandNumber() + 1))
    if (mlir::isa<mlir::RankedTensorType>(operand.getType()))
      return operand;
  return {};
}

// Rebuild `op` with every tensor operand and result in `encoding`.
void rebuildInLayout(mlir::Operation *op, mlir::Attribute encoding) {
  mlir::OpBuilder b(op);
  mlir::Location loc = op->getLoc();
  auto relaid = [&](mlir::Type type) -> mlir::Type {
    if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(type))
      return tensorTy.cloneWithEncoding(encoding);
    return type;
  };
  llvm::SmallVector<mlir::Value> operands;
  for (mlir::Value operand : op->getOperands()) {
    mlir::Type type = relaid(operand.getType());
    if (type != operand.getType())
      operand = ttg::ConvertLayoutOp::create(b, loc, type, operand);
    operands.push_back(operand);
  }
  llvm::SmallVector<mlir::Type> resultTypes;
  for (mlir::Type type : op->getResultTypes())
    resultTypes.push_back(relaid(type));
  mlir::Operation *newOp = b.create(loc, op->getName().getIdentifier(),
                                    operands, resultTypes, op->getAttrs());
  for (auto [oldResult, newResult] :
       llvm::zip(op->getResults(), newOp->getResults())) {
    mlir::Value replacement = newResult;
    if (newResult.getType() != oldResult.getType())
      replacement =
          ttg::ConvertLayoutOp::create(b, loc, oldResult.getType(), newResult);
    oldResult.replaceAllUsesWith(replacement);
  }
  op->erase();
}

class UTLXKeepBufferOpLayoutPass
    : public mlir::PassWrapper<UTLXKeepBufferOpLayoutPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXKeepBufferOpLayoutPass)

  llvm::StringRef getArgument() const override {
    return "utlx-keep-buffer-op-layout";
  }
  llvm::StringRef getDescription() const override {
    return "Restore the register layout buffer op contiguity was given for";
  }

  void runOnOperation() override {
    llvm::SmallVector<std::pair<mlir::Operation *, mlir::Attribute>> moved;
    auto result = getOperation().walk([&](mlir::Operation *op) {
      mlir::Attribute encoding = op->getAttr(kBufferLayoutAttr);
      if (!encoding || !isUTLXBufferOp(op))
        return mlir::WalkResult::advance();
      mlir::Value offsets = getOffsets(op);
      auto offsetsTy =
          offsets ? mlir::dyn_cast<mlir::RankedTensorType>(offsets.getType())
                  : nullptr;
      if (!offsetsTy)
        return mlir::WalkResult::advance();
      if (auto group =
              op->getAttrOfType<mlir::IntegerAttr>("utlx.buffer_store_group")) {
        unsigned regs =
            ttg::getTotalElemsPerThread(encoding, offsetsTy.getShape());
        if (regs % group.getInt() != 0) {
          op->emitOpError() << "contiguity " << group.getInt()
                            << " must divide the explicit layout's " << regs
                            << " elements per thread";
          return mlir::WalkResult::interrupt();
        }
        op->removeAttr("utlx.buffer_store_group");
      }
      if (offsetsTy.getEncoding() != encoding)
        moved.emplace_back(op, encoding);
      return mlir::WalkResult::advance();
    });
    if (result.wasInterrupted())
      return signalPassFailure();
    for (auto [op, encoding] : moved)
      rebuildInLayout(op, encoding);
  }
};

// Validate the full register group, not the eventual hardware transaction
// width. Lowering takes the maximum of the stated width and its own analysis;
// once a layout has split the promised group, narrowing it is not a fix.
class UTLXValidateAMDContiguityPass
    : public mlir::PassWrapper<UTLXValidateAMDContiguityPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXValidateAMDContiguityPass)

  llvm::StringRef getArgument() const override {
    return "utlx-validate-amd-contiguity";
  }
  llvm::StringRef getDescription() const override {
    return "Validate contiguity against final AMD memory layouts";
  }

  void runOnOperation() override {
    auto result = getOperation().walk([](mlir::Operation *op) {
      // Only the distributed side determines the grouping. Look up AMD ops
      // by name as elsewhere in this file: not every supported Triton wheel
      // exposes the same AMD dialect headers.
      auto name = op->getName().getStringRef();
      unsigned index;
      if (name == "amdg.buffer_load" ||
          name == "amdg.async_copy_local_to_global")
        index = 1;
      else if (name == "amdg.buffer_load_to_local")
        index = 2;
      else if (name == "ttg.async_copy_global_to_local")
        index = 0;
      else
        return mlir::WalkResult::advance();

      auto width = op->getAttrOfType<mlir::IntegerAttr>("contiguity");
      if (!width || width.getInt() <= 1 || index >= op->getNumOperands())
        return mlir::WalkResult::advance();
      auto type = mlir::dyn_cast<mlir::RankedTensorType>(
          op->getOperand(index).getType());
      if (!type || !mlir::isa_and_nonnull<ttg::DistributedEncodingTrait>(
                       type.getEncoding()))
        return mlir::WalkResult::advance();

      // Builder-created buffer ops can promise physical contiguity in a
      // user-chosen register layout, even across logical tensor gaps. Only
      // trust the promise if the recorded encoding still matches.
      if (isUTLXBufferOp(op) &&
          op->getAttr(kBufferLayoutAttr) == type.getEncoding())
        return mlir::WalkResult::advance();

      auto order = ttg::getOrder(type);
      if (order.empty())
        return mlir::WalkResult::advance();
      unsigned actual = ttg::getContigPerThread(type)[order.front()];
      if (width.getInt() <= actual)
        return mlir::WalkResult::advance();
      op->emitOpError() << "contiguity " << width.getInt()
                        << " exceeds final layout contiguity " << actual
                        << " along the fastest dimension ("
                        << type.getEncoding()
                        << "); use a compatible layout or reduce contiguity";
      return mlir::WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

class UTLXHideBufferOpBasesPass
    : public mlir::PassWrapper<UTLXHideBufferOpBasesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXHideBufferOpBasesPass)

  llvm::StringRef getArgument() const override {
    return "utlx-hide-buffer-op-bases";
  }
  llvm::StringRef getDescription() const override {
    return "Route buffer op bases through an integer for CanonicalizePointers";
  }

  void runOnOperation() override {
    mlir::OpBuilder builder(&getContext());
    auto i64 = builder.getI64Type();
    getOperation().walk([&](mlir::Operation *op) {
      if (!isUTLXBufferOp(op))
        return;
      mlir::OpOperand *base = getBaseOperand(op);
      if (!base)
        return;
      builder.setInsertionPoint(op);
      mlir::Location loc = op->getLoc();
      auto asInt = builder.create<tt::PtrToIntOp>(loc, i64, base->get());
      auto asPtr =
          builder.create<tt::IntToPtrOp>(loc, base->get().getType(), asInt);
      asPtr->setAttr(kHiddenBaseAttr, builder.getUnitAttr());
      base->set(asPtr);
    });
  }
};

class UTLXRestoreBufferOpBasesPass
    : public mlir::PassWrapper<UTLXRestoreBufferOpBasesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXRestoreBufferOpBasesPass)

  llvm::StringRef getArgument() const override {
    return "utlx-restore-buffer-op-bases";
  }
  llvm::StringRef getDescription() const override {
    return "Undo utlx-hide-buffer-op-bases";
  }

  void runOnOperation() override {
    llvm::SmallVector<tt::IntToPtrOp> hidden;
    getOperation().walk([&](tt::IntToPtrOp op) {
      if (op->hasAttr(kHiddenBaseAttr))
        hidden.push_back(op);
    });
    for (tt::IntToPtrOp asPtr : hidden) {
      auto asInt = asPtr.getSrc().getDefiningOp<tt::PtrToIntOp>();
      if (!asInt || asInt.getSrc().getType() != asPtr.getType()) {
        asPtr->removeAttr(kHiddenBaseAttr);
        continue;
      }
      asPtr.replaceAllUsesWith(asInt.getSrc());
      asPtr.erase();
      if (asInt->use_empty())
        asInt.erase();
    }
  }
};

// Volatile tt.load pointers hidden from the stock ConvertToBufferOps. Stock
// triton-rocm 3.9 converts a volatile load like any other, but amdg.buffer_load
// cannot represent volatile semantics: the load becomes side-effect free, and a
// spin-wait loop around it (a cross-rank barrier) is erased as dead code.
// fbtriton's pass refuses volatile loads ("volatile access cannot use buffer
// ops"); routing the pointer through an integer gives the same result here.
// A fallback load's full frontend requirement; do not let the stock
// ConvertToBufferOps replace the load and discard this attribute.
constexpr llvm::StringLiteral kBufferLoadContiguityAttr =
    "utlx.buffer_load_contiguity";
constexpr llvm::StringLiteral kHiddenVolatileAttr = "utlx.hidden_volatile_ptr";

class UTLXHideVolatileLoadsPass
    : public mlir::PassWrapper<UTLXHideVolatileLoadsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXHideVolatileLoadsPass)

  llvm::StringRef getArgument() const override {
    return "utlx-hide-volatile-loads";
  }
  llvm::StringRef getDescription() const override {
    return "Hide volatile and explicitly sized tt.load pointers from "
           "ConvertToBufferOps";
  }

  void runOnOperation() override {
    mlir::OpBuilder builder(&getContext());
    getOperation().walk([&](tt::LoadOp op) {
      if (!op.getIsVolatile() && !op->hasAttr(kBufferLoadContiguityAttr))
        return;
      mlir::Value ptr = op.getPtr();
      mlir::Type intType = builder.getI64Type();
      if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(ptr.getType()))
        intType = tensorTy.clone(builder.getI64Type());
      builder.setInsertionPoint(op);
      auto asInt = builder.create<tt::PtrToIntOp>(op.getLoc(), intType, ptr);
      auto asPtr =
          builder.create<tt::IntToPtrOp>(op.getLoc(), ptr.getType(), asInt);
      asPtr->setAttr(kHiddenVolatileAttr, builder.getUnitAttr());
      op.getPtrMutable().assign(asPtr);
    });
  }
};

class UTLXRestoreVolatileLoadsPass
    : public mlir::PassWrapper<UTLXRestoreVolatileLoadsPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXRestoreVolatileLoadsPass)

  llvm::StringRef getArgument() const override {
    return "utlx-restore-volatile-loads";
  }
  llvm::StringRef getDescription() const override {
    return "Undo utlx-hide-volatile-loads";
  }

  void runOnOperation() override {
    llvm::SmallVector<tt::IntToPtrOp> hidden;
    getOperation().walk([&](tt::IntToPtrOp op) {
      if (op->hasAttr(kHiddenVolatileAttr))
        hidden.push_back(op);
    });
    for (tt::IntToPtrOp asPtr : hidden) {
      auto asInt = asPtr.getSrc().getDefiningOp<tt::PtrToIntOp>();
      if (!asInt || asInt.getSrc().getType() != asPtr.getType()) {
        asPtr->removeAttr(kHiddenVolatileAttr);
        continue;
      }
      asPtr.replaceAllUsesWith(asInt.getSrc());
      asPtr.erase();
      if (asInt->use_empty())
        asInt.erase();
    }
  }
};

// Set by the frontend on the `base + offsets` of a tlx.buffer_load /
// buffer_store it built as a tt.load / tt.store.
constexpr llvm::StringLiteral kBufferPtrAttr = "utlx.buffer_ptr";
constexpr llvm::StringLiteral kBufferAccessAttr = "utlx.buffer_access";

// `ptr` with layout conversions of the pointer tensor looked through.
mlir::Value throughConversions(mlir::Value ptr) {
  while (mlir::Operation *def = ptr.getDefiningOp()) {
    llvm::StringRef name = def->getName().getStringRef();
    if (def->getNumOperands() != 1 || def->getNumResults() != 1 ||
        (name != "ttg.convert_layout" && name != "tlx.require_layout" &&
         name != "tlx.release_layout"))
      break;
    ptr = def->getOperand(0);
  }
  return ptr;
}

// The pointer operand of a tensor tt.load / tt.store, or null.
mlir::Value getAccessPtr(mlir::Operation *op) {
  if (auto load = mlir::dyn_cast<tt::LoadOp>(op))
    return mlir::isa<mlir::RankedTensorType>(load.getType()) ? load.getPtr()
                                                             : mlir::Value();
  if (auto store = mlir::dyn_cast<tt::StoreOp>(op))
    return mlir::isa<mlir::RankedTensorType>(store.getValue().getType())
               ? store.getPtr()
               : mlir::Value();
  return {};
}

// The `splat(base) + offsets` with int32 offsets behind `ptr`, or null.
tt::AddPtrOp getBufferPtr(mlir::Value ptr) {
  auto addPtr = throughConversions(ptr).getDefiningOp<tt::AddPtrOp>();
  if (!addPtr)
    return {};
  auto splat = addPtr.getPtr().getDefiningOp<tt::SplatOp>();
  if (!splat || !mlir::isa<tt::PointerType>(splat.getSrc().getType()))
    return {};
  auto offsetsTy =
      mlir::dyn_cast<mlir::RankedTensorType>(addPtr.getOffset().getType());
  if (!offsetsTy || !offsetsTy.getElementType().isInteger(32))
    return {};
  return addPtr;
}

bool isSplatTrue(mlir::Value v) {
  mlir::DenseIntElementsAttr attr;
  return v && mlir::matchPattern(v, mlir::m_Constant(&attr)) &&
         attr.isSplat() && attr.getSplatValue<llvm::APInt>().isOne();
}

bool isZero(mlir::Value v) {
  return v && (mlir::matchPattern(v, mlir::m_Zero()) ||
               mlir::matchPattern(v, mlir::m_AnyZeroFloat()));
}

class UTLXMarkBufferAccessesPass
    : public mlir::PassWrapper<UTLXMarkBufferAccessesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXMarkBufferAccessesPass)

  llvm::StringRef getArgument() const override {
    return "utlx-mark-buffer-accesses";
  }
  llvm::StringRef getDescription() const override {
    return "Mark the tt.load / tt.store of tlx.buffer_load / buffer_store";
  }

  void runOnOperation() override {
    mlir::UnitAttr unit = mlir::UnitAttr::get(&getContext());
    getOperation().walk([&](mlir::Operation *op) {
      mlir::Value ptr = getAccessPtr(op);
      if (!ptr)
        return;
      auto addPtr = throughConversions(ptr).getDefiningOp<tt::AddPtrOp>();
      if (addPtr && addPtr->hasAttr(kBufferPtrAttr))
        op->setAttr(kBufferAccessAttr, unit);
    });
  }
};

// The frontend promises adjacency along the last dimension for offsets
// without an explicit layout. Layout selection happens here, once the normal
// layout passes are done, so they cannot move the buffer access afterward.
mlir::FailureOr<mlir::Attribute>
getRequiredLoadLayout(mlir::Operation *op, mlir::RankedTensorType type,
                      unsigned width) {
  unsigned dim = type.getRank() - 1;
  auto encoding = type.getEncoding();
  auto blocked = mlir::dyn_cast<ttg::BlockedEncodingAttr>(encoding);
  auto shapePerCTA = ttg::getShapePerCTA(type);
  unsigned warps = ttg::lookupNumWarps(op);
  unsigned warpSize = ttg::TritonGPUDialect::getThreadsPerWarp(
      op->getParentOfType<mlir::ModuleOp>());
  auto fitsLayout = [&](mlir::RankedTensorType tensor) {
    return ttg::getOrder(tensor).front() == dim &&
           ttg::getContigPerThread(tensor)[dim] >= width;
  };
  if (fitsLayout(type))
    return encoding;
  if (blocked && shapePerCTA[dim] >= width &&
      mlir::product<int64_t>(shapePerCTA) / (warps * warpSize) >= width) {
    llvm::SmallVector<unsigned> order{dim};
    for (unsigned axis : blocked.getOrder())
      if (axis != dim)
        order.push_back(axis);
    llvm::SmallVector<unsigned> sizePerThread(type.getRank(), 1);
    sizePerThread[dim] = width;
    auto layout = ttg::BlockedEncodingAttr::get(
        op->getContext(), type.getShape(), sizePerThread, order, warps,
        warpSize, blocked.getCGALayout());
    if (fitsLayout(type.cloneWithEncoding(layout)))
      return mlir::Attribute(layout);
  }
  op->emitOpError() << "buffer_load contiguity " << width
                    << " cannot be established along the last dimension of "
                    << type << "; reduce contiguity or choose a layout with "
                    << "tlx.require_layout";
  return mlir::failure();
}

class UTLXLowerBufferAccessesPass
    : public mlir::PassWrapper<UTLXLowerBufferAccessesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UTLXLowerBufferAccessesPass)

  llvm::StringRef getArgument() const override {
    return "utlx-lower-buffer-accesses";
  }
  llvm::StringRef getDescription() const override {
    return "Make the marked accesses ConvertToBufferOps left amdg buffer ops";
  }

  void runOnOperation() override {
    mlir::ModuleOp mod = getOperation();
    // Contiguity as ConvertToBufferOps gives it, from the analysis of the IR
    // before any rewrite.
    tt::ModuleAxisInfoAnalysis axisInfo(mod);
    llvm::SmallVector<std::pair<mlir::Operation *, unsigned>> accesses;
    auto result = mod.walk([&](mlir::Operation *op) {
      auto required =
          op->getAttrOfType<mlir::IntegerAttr>(kBufferLoadContiguityAttr);
      if (!op->hasAttr(kBufferAccessAttr) && !required)
        return mlir::WalkResult::advance();
      op->removeAttr(kBufferAccessAttr);
      mlir::Value ptr = getAccessPtr(op);
      if (!ptr || !getBufferPtr(ptr)) {
        if (required) {
          op->emitOpError("cannot preserve buffer_load contiguity: expected "
                          "a scalar base with i32 tensor offsets");
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      }
      auto ptrTy = mlir::cast<mlir::RankedTensorType>(ptr.getType());
      unsigned contiguity = std::min<unsigned>(
          128 / tt::getPointeeBitWidth(ptrTy), axisInfo.getContiguity(ptr));
      auto load = mlir::dyn_cast<tt::LoadOp>(op);
      mlir::Value mask =
          load ? load.getMask() : mlir::cast<tt::StoreOp>(op).getMask();
      if (mask && !isSplatTrue(mask))
        contiguity = std::min(contiguity, axisInfo.getMaskAlignment(mask));
      accesses.emplace_back(op, contiguity);
      return mlir::WalkResult::advance();
    });
    if (result.wasInterrupted())
      return signalPassFailure();
    // The marks are spent; keep them out of the IR that follows.
    mod.walk([](tt::AddPtrOp addPtr) { addPtr->removeAttr(kBufferPtrAttr); });

    for (auto [op, contiguity] : accesses)
      if (mlir::failed(lower(op, contiguity)))
        return signalPassFailure();
  }

private:
  // `op` (a tensor tt.load / tt.store on `splat(base) + offsets`) as the amdg
  // buffer op, created by name: uTLX does not link the AMD dialect.
  mlir::LogicalResult lower(mlir::Operation *op, unsigned contiguity) {
    mlir::OpBuilder b(op);
    mlir::Location loc = op->getLoc();
    tt::AddPtrOp addPtr = getBufferPtr(getAccessPtr(op));
    mlir::Value base = addPtr.getPtr().getDefiningOp<tt::SplatOp>().getSrc();
    auto load = mlir::dyn_cast<tt::LoadOp>(op);
    auto store = mlir::dyn_cast<tt::StoreOp>(op);
    auto accessTy = mlir::cast<mlir::RankedTensorType>(
        load ? load.getType() : store.getValue().getType());

    mlir::Attribute requiredLayout = accessTy.getEncoding();
    if (auto required =
            op->getAttrOfType<mlir::IntegerAttr>(kBufferLoadContiguityAttr)) {
      unsigned width = required.getInt();
      auto layout = getRequiredLoadLayout(op, accessTy, width);
      if (mlir::failed(layout))
        return mlir::failure();
      requiredLayout = *layout;
      // The layout must establish the whole group even if stock LLVM lowering
      // needs several 128-bit transactions to load it.
      unsigned elemBits = tt::getPointeeBitWidth(getAccessPtr(op).getType());
      contiguity = std::min(width, 128 / elemBits);
    }

    // The offsets in the access's layout: the pointer may have been laid out
    // anew after the addptr.
    mlir::Value offsets = addPtr.getOffset();
    auto offsetsTy = mlir::cast<mlir::RankedTensorType>(offsets.getType());
    if (offsetsTy.getEncoding() != accessTy.getEncoding())
      offsets = ttg::ConvertLayoutOp::create(
          b, loc, offsetsTy.cloneWithEncoding(accessTy.getEncoding()), offsets);

    mlir::Value mask = load ? load.getMask() : store.getMask();
    if (isSplatTrue(mask))
      mask = {};
    mlir::Value other = load ? load.getOther() : mlir::Value();
    if (isZero(other))
      other = {};

    // Operand segments: [value,] ptr, offsets, stride, mask[, other].
    llvm::SmallVector<mlir::Value> operands;
    llvm::SmallVector<int32_t> segments;
    if (store) {
      operands.push_back(store.getValue());
      segments.push_back(1);
    }
    operands.append({base, offsets});
    segments.append({1, 1, 0, mask ? 1 : 0});
    if (mask)
      operands.push_back(mask);
    if (load) {
      segments.push_back(other ? 1 : 0);
      if (other)
        operands.push_back(other);
    }

    llvm::StringRef name = load ? "amdg.buffer_load" : "amdg.buffer_store";
    auto opName = mlir::RegisteredOperationName::lookup(name, b.getContext());
    if (!opName)
      return op->emitError("uTLX: ") << name << " is not registered";
    mlir::OperationState state(loc, *opName);
    state.addOperands(operands);
    if (load)
      state.addTypes(load.getType());
    state.addAttribute("operandSegmentSizes", b.getDenseI32ArrayAttr(segments));
    if (std::optional<mlir::Attribute> cachePolicy =
            op->getInherentAttr("cachePolicy");
        cachePolicy && *cachePolicy)
      state.addAttribute("cachePolicy", *cachePolicy);
    state.addAttribute("contiguity", b.getI32IntegerAttr(contiguity));
    mlir::Operation *bufferOp = b.create(state);
    if (load)
      load.getResult().replaceAllUsesWith(bufferOp->getResult(0));
    op->erase();
    if (requiredLayout != accessTy.getEncoding())
      rebuildInLayout(bufferOp, requiredLayout);
    return mlir::success();
  }
};

} // namespace

namespace utlx {

std::unique_ptr<mlir::Pass> createValidateAMDContiguityPass() {
  return std::make_unique<UTLXValidateAMDContiguityPass>();
}

void registerValidateAMDContiguityPass() {
  mlir::PassRegistration<UTLXValidateAMDContiguityPass>();
}

std::unique_ptr<mlir::Pass> createKeepBufferOpLayoutPass() {
  return std::make_unique<UTLXKeepBufferOpLayoutPass>();
}

void registerKeepBufferOpLayoutPass() {
  mlir::PassRegistration<UTLXKeepBufferOpLayoutPass>();
}

std::unique_ptr<mlir::Pass> createHideVolatileLoadsPass() {
  return std::make_unique<UTLXHideVolatileLoadsPass>();
}

void registerHideVolatileLoadsPass() {
  mlir::PassRegistration<UTLXHideVolatileLoadsPass>();
}

std::unique_ptr<mlir::Pass> createRestoreVolatileLoadsPass() {
  return std::make_unique<UTLXRestoreVolatileLoadsPass>();
}

void registerRestoreVolatileLoadsPass() {
  mlir::PassRegistration<UTLXRestoreVolatileLoadsPass>();
}

std::unique_ptr<mlir::Pass> createHideBufferOpBasesPass() {
  return std::make_unique<UTLXHideBufferOpBasesPass>();
}

void registerHideBufferOpBasesPass() {
  mlir::PassRegistration<UTLXHideBufferOpBasesPass>();
}

std::unique_ptr<mlir::Pass> createRestoreBufferOpBasesPass() {
  return std::make_unique<UTLXRestoreBufferOpBasesPass>();
}

void registerRestoreBufferOpBasesPass() {
  mlir::PassRegistration<UTLXRestoreBufferOpBasesPass>();
}

std::unique_ptr<mlir::Pass> createMarkBufferAccessesPass() {
  return std::make_unique<UTLXMarkBufferAccessesPass>();
}

void registerMarkBufferAccessesPass() {
  mlir::PassRegistration<UTLXMarkBufferAccessesPass>();
}

std::unique_ptr<mlir::Pass> createLowerBufferAccessesPass() {
  return std::make_unique<UTLXLowerBufferAccessesPass>();
}

void registerLowerBufferAccessesPass() {
  mlir::PassRegistration<UTLXLowerBufferAccessesPass>();
}

} // namespace utlx
