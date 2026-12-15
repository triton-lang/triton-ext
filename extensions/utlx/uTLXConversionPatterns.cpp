/// uTLX plugin: ConvertTritonToTritonGPU (plugin-local copy)
///
/// This is a complete plugin-local copy of the ConvertTritonToTritonGPU pass
/// from lib/Conversion/TritonToTritonGPU/TritonToTritonGPUPass.cpp and
/// lib/Conversion/TritonToTritonGPU/TritonGPUConversion.cpp, with additional
/// addDynamicallyLegalOp and GenericOpPattern entries for
/// ttg.local_store, ttg.local_load, ttg.async_copy_global_to_local, and (on
/// NVIDIA targets) ttng.warp_group_dot_wait.
///
/// Exports pass functions used by tritonGetPluginInfo() in
/// uTLXPlugin.cpp.

// ---------------------------------------------------------------------------
// Includes from TritonToTritonGPUPass.cpp
// ---------------------------------------------------------------------------
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/Triton/Transforms/FunctionTypeConversion.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/TritonGPUConversion.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Tools/LayoutUtils.h"

// ---------------------------------------------------------------------------
// Includes from TritonGPUConversion.cpp
// ---------------------------------------------------------------------------
#include "mlir/IR/IRMapping.h"
#include "mlir/Support/LLVM.h"

// TLX dialect (tlx.require_layout / tlx.release_layout conversion)
#include "tlx/dialect/include/IR/Dialect.h"

// ---------------------------------------------------------------------------
// Plugin API (pass functions referenced from TLXLocalAllocPlugin.cpp)
// ---------------------------------------------------------------------------
#include "mlir/Pass/PassManager.h"

// ===========================================================================
// Begin: copied from TritonToTritonGPUPass.cpp (entire file-local namespace)
// ===========================================================================

namespace {

using namespace mlir;
using namespace mlir::triton;
using namespace mlir::triton::gpu;

// pass named attrs (e.g., tt.contiguity) from Triton to Triton
static void addNamedAttrs(Operation *op, DictionaryAttr dictAttrs) {
  for (const NamedAttribute attr : dictAttrs.getValue())
    if (!op->hasAttr(attr.getName()))
      op->setAttr(attr.getName(), attr.getValue());
}

template <class Op> struct GenericOpPattern : public OpConversionPattern<Op> {
  using OpConversionPattern<Op>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> retTypes;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      retTypes)))
      return failure();
    rewriter.replaceOpWithNewOp<Op>(op, retTypes, adaptor.getOperands(),
                                    op->getAttrs());

    return success();
  }
};

// AMD headers are not shipped in every Triton wheel. These registered runtime
// ops still need type conversion: gather/scatter row indices are tensors, and
// leaving the ops legal with their original unencoded operands prevents the
// conversion from resolving its source materializations.
struct TDMRowIndicesPattern : public ConversionPattern {
  TDMRowIndicesPattern(TypeConverter &converter, StringRef name,
                       MLIRContext *context)
      : ConversionPattern(converter, name, 1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(), types)))
      return failure();
    auto *converter = getTypeConverter<TritonGPUTypeConverter>();
    auto indicesTy = cast<RankedTensorType>(operands[1].getType());
    // The layout the AMD backend gives these ops when it creates them itself
    // (getTDMGatherScatterIndexEncoding): one instruction reads up to 256 bits
    // of indices from SGPRs, so every lane holds the same indices, and each
    // warp holds runs of consecutive rows that one instruction covers.
    unsigned rowsPerInstr = 256 / indicesTy.getElementTypeBitWidth();
    auto parent = BlockedEncodingAttr::get(
        getContext(), ArrayRef<unsigned>{1, rowsPerInstr},
        ArrayRef<unsigned>{
            static_cast<unsigned>(converter->getThreadsPerWarp()), 1},
        ArrayRef<unsigned>{1, static_cast<unsigned>(converter->getNumWarps())},
        ArrayRef<unsigned>{0, 1},
        CGAEncodingAttr::get1CTALayout(getContext(), /*rank=*/2));
    auto encoding = SliceEncodingAttr::get(getContext(), 0, parent);
    SmallVector<Value> converted(operands);
    converted[1] = ConvertLayoutOp::create(
        rewriter, op->getLoc(), indicesTy.cloneWithEncoding(encoding),
        operands[1]);
    OperationState state(op->getLoc(), op->getName());
    state.addOperands(converted);
    state.addTypes(types);
    state.addAttributes(op->getAttrs());
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

// The amdg buffer ops the plugin creates at TTIR level (utlx_buffer_load and
// friends), matched by name for the same reason as TDMRowIndicesPattern. The
// frontend only creates them for offsets with a layout and gives mask, other
// and a stored value that layout too, so this is a safety net: operands and
// results only need their types converted.
struct BufferOpTypesPattern : public ConversionPattern {
  BufferOpTypesPattern(TypeConverter &converter, StringRef name,
                       MLIRContext *context)
      : ConversionPattern(converter, name, 1, context) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<Value> operands,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> types;
    if (failed(getTypeConverter()->convertTypes(op->getResultTypes(), types)))
      return failure();
    OperationState state(op->getLoc(), op->getName());
    state.addOperands(operands);
    state.addTypes(types);
    state.addAttributes(op->getAttrs());
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

// --- TLX explicit register-layout ops -------------------------------------
//
// tlx.require_layout carries the encoding the kernel asked for in its *result*
// type, so that type must survive the conversion untouched; only the operand is
// remapped. tlx.release_layout is the reverse: its result is unencoded, so the
// type converter picks the default blocked encoding. Both become
// ttg.convert_layout.
//
// Without these the ops are left unconverted with original-typed operands,
// which newer MLIR reports as "failed to legalize unresolved source
// materialization ... that remained live after conversion".
//
// MemDesc-typed require_layout is left alone: shared-memory encodings are
// settled later by tlx-insert-and-propagate-layout.
struct TlxRequireLayoutPattern
    : public OpConversionPattern<mlir::triton::tlx::RequireLayoutOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::triton::tlx::RequireLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resTy = dyn_cast<RankedTensorType>(op.getType());
    if (!resTy || !resTy.getEncoding())
      return failure();
    rewriter.replaceOpWithNewOp<triton::gpu::ConvertLayoutOp>(op, resTy,
                                                              adaptor.getSrc());
    return success();
  }
};

struct TlxReleaseLayoutPattern
    : public OpConversionPattern<mlir::triton::tlx::ReleaseLayoutOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::triton::tlx::ReleaseLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resTy = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getType()));
    if (!resTy)
      return failure();
    rewriter.replaceOpWithNewOp<triton::gpu::ConvertLayoutOp>(op, resTy,
                                                              adaptor.getSrc());
    return success();
  }
};

class ArithConstantPattern : public OpConversionPattern<arith::ConstantOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type retType = getTypeConverter()->convertType(op.getType());
    auto retShapedType = cast<ShapedType>(retType);
    auto value = dyn_cast<DenseElementsAttr>(adaptor.getValue());
    if (isa<RankedTensorType>(retShapedType)) {
      assert(value && "expected a dense elements attribute");
      // This is a hack. We just want to add encoding.
      value = value.reshape(retShapedType);
    }
    addNamedAttrs(rewriter.replaceOpWithNewOp<arith::ConstantOp>(
                      op, retShapedType, value),
                  adaptor.getAttributes());
    return success();
  }
};

void populateArithPatternsAndLegality(TritonGPUTypeConverter &typeConverter,
                                      RewritePatternSet &patterns,
                                      TritonGPUConversionTarget &target) {
  // --------------
  // Add legality and rewrite pattern rules for operations
  // from the Arith dialect. The basic premise is that
  // Arith operations require both inputs to have the same
  // non-null encoding
  // --------------
  MLIRContext *context = patterns.getContext();
  // TODO: there's probably a better way to avoid adding all ops one-by-one
  patterns.add<
      ArithConstantPattern, GenericOpPattern<arith::AddIOp>,
      GenericOpPattern<arith::SubIOp>, GenericOpPattern<arith::MulIOp>,
      GenericOpPattern<arith::DivUIOp>, GenericOpPattern<arith::DivSIOp>,
      GenericOpPattern<arith::CeilDivUIOp>,
      GenericOpPattern<arith::CeilDivSIOp>,
      GenericOpPattern<arith::FloorDivSIOp>, GenericOpPattern<arith::RemUIOp>,
      GenericOpPattern<arith::RemSIOp>, GenericOpPattern<arith::AndIOp>,
      GenericOpPattern<arith::OrIOp>, GenericOpPattern<arith::XOrIOp>,
      GenericOpPattern<arith::ShLIOp>, GenericOpPattern<arith::ShRUIOp>,
      GenericOpPattern<arith::ShRSIOp>, GenericOpPattern<arith::NegFOp>,
      // Floating point
      GenericOpPattern<arith::AddFOp>, GenericOpPattern<arith::SubFOp>,
      // MaxMin
      GenericOpPattern<arith::MaximumFOp>, GenericOpPattern<arith::MaxNumFOp>,
      GenericOpPattern<arith::MaxSIOp>, GenericOpPattern<arith::MaxUIOp>,
      GenericOpPattern<arith::MinimumFOp>, GenericOpPattern<arith::MinNumFOp>,
      GenericOpPattern<arith::MinSIOp>, GenericOpPattern<arith::MinUIOp>,
      // Floating point
      GenericOpPattern<arith::MulFOp>, GenericOpPattern<arith::DivFOp>,
      GenericOpPattern<arith::RemFOp>,
      // Cmp
      GenericOpPattern<arith::CmpIOp>, GenericOpPattern<arith::CmpFOp>,
      // Select
      GenericOpPattern<arith::SelectOp>,
      // Cast Ops
      GenericOpPattern<arith::TruncIOp>, GenericOpPattern<arith::TruncFOp>,
      GenericOpPattern<arith::ExtUIOp>, GenericOpPattern<arith::ExtSIOp>,
      GenericOpPattern<arith::ExtFOp>, GenericOpPattern<arith::SIToFPOp>,
      GenericOpPattern<arith::FPToSIOp>, GenericOpPattern<arith::FPToUIOp>,
      GenericOpPattern<arith::UIToFPOp>>(typeConverter, context);
}

void populateMathPatternsAndLegality(TritonGPUTypeConverter &typeConverter,
                                     RewritePatternSet &patterns,
                                     TritonGPUConversionTarget &target) {
  MLIRContext *context = patterns.getContext();
  // Rewrite rule
  patterns.add<GenericOpPattern<math::ExpOp>, GenericOpPattern<math::Exp2Op>,
               GenericOpPattern<math::FloorOp>, GenericOpPattern<math::CeilOp>,
               GenericOpPattern<math::CosOp>, GenericOpPattern<math::SinOp>,
               GenericOpPattern<math::LogOp>, GenericOpPattern<math::Log2Op>,
               GenericOpPattern<math::ErfOp>, GenericOpPattern<math::AbsFOp>,
               GenericOpPattern<math::AbsIOp>, GenericOpPattern<math::SqrtOp>,
               GenericOpPattern<math::RsqrtOp>, GenericOpPattern<math::FmaOp>>(
      typeConverter, context);
}

//
// Triton patterns
//
struct TritonExpandDimsPattern
    : public OpConversionPattern<triton::ExpandDimsOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ExpandDimsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Type retType = op.getType());
    RankedTensorType argType =
        cast<RankedTensorType>(adaptor.getSrc().getType());
    Attribute _argEncoding = argType.getEncoding();
    if (!_argEncoding)
      return failure();
    auto argEncoding = cast<triton::gpu::BlockedEncodingAttr>(_argEncoding);
    // return shape
    auto retShape = argType.getShape().vec();
    retShape.insert(retShape.begin() + op.getAxis(), 1);
    auto newRank = retShape.size();
    // return encoding
    auto retSizePerThread = llvm::to_vector(argEncoding.getSizePerThread());
    retSizePerThread.insert(retSizePerThread.begin() + op.getAxis(), 1);
    auto retThreadsPerWarp = to_vector(argEncoding.getThreadsPerWarp());
    retThreadsPerWarp.insert(retThreadsPerWarp.begin() + op.getAxis(), 1);
    auto retWarpsPerCTA = to_vector(argEncoding.getWarpsPerCTA());
    retWarpsPerCTA.insert(retWarpsPerCTA.begin() + op.getAxis(), 1);
    SmallVector<unsigned, 4> retOrder(retShape.size());
    std::iota(retOrder.begin(), retOrder.end(), 0);

    auto ctaLl = argEncoding.getCGALayout().getLinearLayout();
    auto kBlock = *ctaLl.getInDimNames().begin();
    auto *ctx = kBlock.getContext();
    auto newDim = standardOutDimNames(ctx, newRank)[newRank - 1];
    ctaLl *= LinearLayout::identity1D(1, kBlock, newDim);
    // Move last dim to op.getAxis(). nb is this a std::rotate?
    auto newOrder = to_vector(llvm::seq<int32_t>(newRank));
    for (int i = newRank - 1; i >= op.getAxis() + 1; --i) {
      std::swap(newOrder[i], newOrder[i - 1]);
    }
    ctaLl = transposeLinearLayout(ctaLl, newOrder);
    auto retCGALayout = CGAEncodingAttr::get(ctx, std::move(ctaLl));
    triton::gpu::BlockedEncodingAttr retEncoding =
        triton::gpu::BlockedEncodingAttr::get(getContext(), retSizePerThread,
                                              retThreadsPerWarp, retWarpsPerCTA,
                                              retOrder, retCGALayout);
    // convert operand to slice of return type
    Attribute newArgEncoding = triton::gpu::SliceEncodingAttr::get(
        getContext(), op.getAxis(), retEncoding);
    RankedTensorType newArgType = argType.cloneWithEncoding(newArgEncoding);
    // construct new op
    auto newSrc = triton::gpu::ConvertLayoutOp::create(
        rewriter, op.getLoc(), newArgType, adaptor.getSrc());
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::ExpandDimsOp>(
                      op, newSrc, adaptor.getAxis()),
                  adaptor.getAttributes());
    return success();
  }

private:
  template <typename T>
  SmallVector<T> insertOne(ArrayRef<T> vec, unsigned axis) const {
    SmallVector<T> res(vec.begin(), vec.end());
    res.insert(res.begin() + axis, 1);
    return res;
  }
};

struct TritonDotPattern : public OpConversionPattern<triton::DotOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::DotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    RankedTensorType origType = op.getType();
    auto origShape = origType.getShape();
    auto typeConverter = getTypeConverter<TritonGPUTypeConverter>();
    int numWarps = typeConverter->getNumWarps();
    int threadsPerWarp = typeConverter->getThreadsPerWarp();
    int numCTAs = typeConverter->getNumCTAs();
    auto rank = origShape.size();
    SmallVector<unsigned> retSizePerThread(rank, 1);
    auto numElements = product<int64_t>(origShape);
    if (numElements / (numWarps * threadsPerWarp) >= 4) {
      retSizePerThread[rank - 1] = 2;
      retSizePerThread[rank - 2] = 2;
    }
    if (numElements / (numWarps * threadsPerWarp) >= 16) {
      retSizePerThread[rank - 1] = 4;
      retSizePerThread[rank - 2] = 4;
    }
    retSizePerThread[rank - 1] = std::min(
        retSizePerThread[rank - 1], static_cast<unsigned>(origShape[rank - 1]));
    retSizePerThread[rank - 2] = std::min(
        retSizePerThread[rank - 2], static_cast<unsigned>(origShape[rank - 2]));

    SmallVector<unsigned> retOrder(rank);
    for (unsigned i = 0; i < rank; ++i)
      retOrder[i] = rank - 1 - i;
    Attribute dEncoding = triton::gpu::BlockedEncodingAttr::get(
        getContext(), origShape, retSizePerThread, retOrder, numWarps,
        threadsPerWarp, numCTAs);
    RankedTensorType retType = origType.cloneWithEncoding(dEncoding);
    // a & b must be of smem layout
    auto aType = cast<RankedTensorType>(adaptor.getA().getType());
    auto bType = cast<RankedTensorType>(adaptor.getB().getType());
    Type aEltType = aType.getElementType();
    Type bEltType = bType.getElementType();
    Attribute aEncoding = aType.getEncoding();
    Attribute bEncoding = bType.getEncoding();
    if (!aEncoding || !bEncoding)
      return failure();
    Value a = adaptor.getA();
    Value b = adaptor.getB();
    Value c = adaptor.getC();
    if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(aEncoding)) {
      Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
          getContext(), 0, dEncoding, aEltType);
      auto dstType = aType.cloneWithEncoding(encoding);
      a = triton::gpu::ConvertLayoutOp::create(rewriter, a.getLoc(), dstType,
                                               a);
    }
    if (!mlir::isa<triton::gpu::DotOperandEncodingAttr>(bEncoding)) {
      Attribute encoding = triton::gpu::DotOperandEncodingAttr::get(
          getContext(), 1, dEncoding, bEltType);
      auto dstType = bType.cloneWithEncoding(encoding);
      b = triton::gpu::ConvertLayoutOp::create(rewriter, b.getLoc(), dstType,
                                               b);
    }
    c = triton::gpu::ConvertLayoutOp::create(rewriter, c.getLoc(), retType, c);

    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::DotOp>(
                      op, retType, a, b, c, adaptor.getInputPrecision(),
                      adaptor.getMaxNumImpreciseAcc()),
                  adaptor.getAttributes());
    return success();
  }
};

// Triton main removed triton::CatOp (triton-lang/triton#11293); release/3.8
// still emits it for tl.cat. CMake defines UTLX_TRITON_HAS_CAT_OP when it does.
#ifdef UTLX_TRITON_HAS_CAT_OP
struct TritonCatPattern : public OpConversionPattern<triton::CatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::CatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The cat op satisfy two conditions:
    // 1. output.numel = lhs.numel + rhs.numel
    // 2. output.total_elems_per_thread =
    // next_power_of_2(lhs.total_elems_per_thread + rhs.total_elems_per_thread)
    // For now, this behaves like generic, but this
    // will evolve when we add support for `can_reorder=False`.
    auto retType = cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getType()));
    auto retEncoding =
        cast<triton::gpu::BlockedEncodingAttr>(retType.getEncoding());
    auto lhsType = adaptor.getLhs().getType();
    auto rhsType = adaptor.getRhs().getType();
    auto lhsTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(lhsType);
    auto rhsTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(rhsType);
    auto retTotalElemsPerThread = triton::gpu::getTotalElemsPerThread(retType);
    auto retOrder = retEncoding.getOrder();
    auto retThreadsPerWarp = retEncoding.getThreadsPerWarp();
    auto retWarpsPerCTA = retEncoding.getWarpsPerCTA();
    // Get new retSizePerThread if ret elems per thread is not enough.
    // We have to round it up to the next power of 2 due to triton's tensor size
    // constraint.
    auto newRetTotalElemsPerThread =
        nextPowOf2(lhsTotalElemsPerThread + rhsTotalElemsPerThread);
    auto newRetSizePerThread = llvm::to_vector(retEncoding.getSizePerThread());
    newRetSizePerThread[retOrder[0]] *=
        newRetTotalElemsPerThread / retTotalElemsPerThread;
    triton::gpu::BlockedEncodingAttr newRetEncoding =
        triton::gpu::BlockedEncodingAttr::get(
            getContext(), newRetSizePerThread, retThreadsPerWarp,
            retWarpsPerCTA, retOrder, retEncoding.getCGALayout());
    auto newRetType = retType.cloneWithEncoding(newRetEncoding);
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::CatOp>(
                      op, newRetType, adaptor.getOperands()),
                  adaptor.getAttributes());
    return success();
  }
};
#endif

struct TritonJoinOpPattern : public OpConversionPattern<triton::JoinOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(JoinOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    // Simply rely on type inference for this op.  (Notably, GenericOpPattern
    // does not do this, instead it assigns the default layout to the ins and
    // outs.)
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::JoinOp>(
                      op, adaptor.getLhs(), adaptor.getRhs()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonSplitOpPattern : public OpConversionPattern<triton::SplitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(SplitOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
    auto src = adaptor.getSrc();
    auto srcTy = cast<RankedTensorType>(src.getType());
    auto srcEnc = dyn_cast<BlockedEncodingAttr>(srcTy.getEncoding());
    int rank = srcEnc.getOrder().size();
    auto typeConverter = getTypeConverter<TritonGPUTypeConverter>();

    // The operand to split must have:
    //  - a blocked layout, with
    //  - sizePerThread = 2 in the last dimension,
    //  - threadsPerWarp, warpsPerCTA, and CTAsPerCGA = 1 in the last dim, and
    //  - the last dimension minor.
    // If that's not the case, add a convert before the split.
    if (!srcEnc || srcEnc.getSizePerThread().back() != 2 ||
        srcEnc.getOrder().front() != rank - 1) {
      // If we take the default encoding for the op's result (i.e. post-split)
      // and add 1 to the end of each dim, that gives us what we want.  Other
      // than making a legal src encoding, our choice of layout doesn't matter;
      // it'll get fixed by RemoveLayoutConversions.
      auto defaultEnc = getDefaultBlockedEncoding(
          getContext(),
          cast<RankedTensorType>(op.getResult(0).getType()).getShape(),
          typeConverter->getNumWarps(), typeConverter->getThreadsPerWarp(),
          typeConverter->getNumCTAs());

      auto append = [&](ArrayRef<unsigned> vals, unsigned val) {
        SmallVector<unsigned> res(vals);
        res.push_back(val);
        return res;
      };
      auto prepend = [&](ArrayRef<unsigned> vals, unsigned val) {
        SmallVector<unsigned> res;
        res.push_back(val);
        res.append(vals.begin(), vals.end());
        return res;
      };

      auto layout = defaultEnc.getCGALayout().getLinearLayout();
      auto kBlock = StringAttr::get(getContext(), "block");
      auto newDim = standardOutDimNames(getContext(), rank)[rank - 1];
      layout *= LinearLayout::identity1D(1, kBlock, newDim);
      srcEnc = BlockedEncodingAttr::get(
          getContext(), append(defaultEnc.getSizePerThread(), 2),
          append(defaultEnc.getThreadsPerWarp(), 1),
          append(defaultEnc.getWarpsPerCTA(), 1),
          prepend(defaultEnc.getOrder(), rank - 1),
          CGAEncodingAttr::get(getContext(), std::move(layout)));
      srcTy = srcTy.cloneWithEncoding(srcEnc);
      src = ConvertLayoutOp::create(rewriter, op.getLoc(), srcTy, src);
    }

    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::SplitOp>(op, src),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonTransPattern : public OpConversionPattern<TransOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TransOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value src = adaptor.getSrc();
    auto srcTy = cast<RankedTensorType>(src.getType());
    auto srcEnc = srcTy.getEncoding();
    if (!srcEnc)
      return failure();
    addNamedAttrs(rewriter.replaceOpWithNewOp<TransOp>(op, src, op.getOrder()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonBroadcastPattern
    : public OpConversionPattern<triton::BroadcastOp> {
  using OpConversionPattern::OpConversionPattern;

  // This creates a tensor with the new shape but the argument's layout
  LogicalResult
  matchAndRewrite(BroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto srcType = cast<RankedTensorType>(adaptor.getSrc().getType());
    auto srcEncoding = srcType.getEncoding();
    if (!srcEncoding)
      return failure();
    Type retType = op.getType().cloneWithEncoding(srcEncoding);
    // Type retType = this->getTypeConverter()->convertType(op.getType());
    addNamedAttrs(rewriter.replaceOpWithNewOp<triton::BroadcastOp>(
                      op, retType, adaptor.getOperands()),
                  adaptor.getAttributes());
    return success();
  }
};

struct TritonReducePattern : public OpConversionPattern<triton::ReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newReduce = triton::ReduceOp::create(
        rewriter, op.getLoc(), adaptor.getOperands(), adaptor.getAxis());
    addNamedAttrs(newReduce, adaptor.getAttributes());

    auto &newCombineOp = newReduce.getCombineOp();
    rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                               newCombineOp.end());
    rewriter.replaceOp(op, newReduce.getResult());
    return success();
  }
};

struct TritonScanPattern : public OpConversionPattern<triton::ScanOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::ScanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newScan =
        triton::ScanOp::create(rewriter, op.getLoc(), adaptor.getOperands(),
                               adaptor.getAxis(), op.getReverse());
    addNamedAttrs(newScan, adaptor.getAttributes());

    auto &newCombineOp = newScan.getCombineOp();
    rewriter.cloneRegionBefore(op.getCombineOp(), newCombineOp,
                               newCombineOp.end());
    rewriter.replaceOp(op, newScan.getResult());
    return success();
  }
};

struct TritonMapElementwisePattern
    : public OpConversionPattern<triton::MapElementwiseOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::MapElementwiseOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    SmallVector<Type> resultTys;
    auto err = converter->convertTypes(op.getResults().getType(), resultTys);
    if (failed(err)) {
      return err;
    }

    auto newMapOp = triton::MapElementwiseOp::create(
        rewriter, op.getLoc(), resultTys, adaptor.getOperands(), op.getPack());
    addNamedAttrs(newMapOp, adaptor.getAttributes());

    auto &newScalarOp = newMapOp.getScalarOp();
    rewriter.cloneRegionBefore(op.getScalarOp(), newScalarOp,
                               newScalarOp.end());
    rewriter.replaceOp(op, newMapOp.getResult());
    return success();
  }
};

class TritonCallOpPattern : public OpConversionPattern<triton::CallOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp = rewriter.replaceOpWithNewOp<triton::CallOp>(
        op, op.getCallee(), op.getResultTypes(), adaptor.getOperands());
    addNamedAttrs(newOp, adaptor.getAttributes());
    return success();
  }
};

class TritonReturnOpPattern : public OpConversionPattern<ReturnOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ReturnOp op, ReturnOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

// tlx.release_layout exists to hand a value back to the layout-free world of
// TTIR, where tensors carry no encoding. In TTGIR every tensor has one, so the
// op has nothing left to express: rewrite it to a convert_layout into whatever
// the type converter chose for its result. Leaving it alone produces a tensor
// with no encoding at all, which downstream passes cannot reason about --
// TritonGPUReduceDataDuplication is the first to fall over.
struct TLXReleaseLayoutPattern
    : public OpConversionPattern<mlir::triton::tlx::ReleaseLayoutOp> {
  using OpConversionPattern<
      mlir::triton::tlx::ReleaseLayoutOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::triton::tlx::ReleaseLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto retType = this->getTypeConverter()->convertType(op.getType());
    if (!retType)
      return failure();
    rewriter.replaceOpWithNewOp<triton::gpu::ConvertLayoutOp>(op, retType,
                                                              adaptor.getSrc());
    return success();
  }
};

void populateTritonPatterns(TritonGPUTypeConverter &typeConverter,
                            RewritePatternSet &patterns, unsigned numCTAs) {
  MLIRContext *context = patterns.getContext();
  patterns.insert< // TODO: view should have custom pattern that views the
                   // layout
      // clang-format off
      GenericOpPattern<triton::ReshapeOp>,
      GenericOpPattern<triton::BitcastOp>,
      GenericOpPattern<triton::FpToFpOp>,
      GenericOpPattern<triton::IntToPtrOp>,
      GenericOpPattern<triton::PtrToIntOp>,
      GenericOpPattern<triton::SplatOp>,
      GenericOpPattern<triton::UnsplatOp>,
      GenericOpPattern<triton::AddPtrOp>,
      TLXReleaseLayoutPattern,
      TritonBroadcastPattern,
      TritonJoinOpPattern,
      TritonSplitOpPattern,
      GenericOpPattern<triton::ClampFOp>,
      GenericOpPattern<triton::PreciseSqrtOp>,
      GenericOpPattern<triton::PreciseDivFOp>,
      GenericOpPattern<triton::MulhiUIOp>,
      GenericOpPattern<triton::ElementwiseInlineAsmOp>,
      TritonReducePattern,
      GenericOpPattern<triton::ReduceReturnOp>,
      TritonScanPattern,
      GenericOpPattern<triton::ScanReturnOp>,
      GenericOpPattern<triton::MakeRangeOp>,
      TritonExpandDimsPattern,
      TritonTransPattern,
      TritonDotPattern,
      TritonMapElementwisePattern,
      GatherScatterOpPattern<DescriptorGatherOp>,
      GatherScatterOpPattern<DescriptorScatterOp>,
      GenericOpPattern<triton::LoadOp>,
      GenericOpPattern<triton::StoreOp>,
      GenericOpPattern<triton::HistogramOp>,
      GenericOpPattern<triton::GatherOp>,
      GenericOpPattern<triton::ExternElementwiseOp>,
      GenericOpPattern<triton::PrintOp>,
      GenericOpPattern<triton::AssertOp>,
      GenericOpPattern<triton::AtomicCASOp>,
      GenericOpPattern<triton::AtomicRMWOp>,
      GenericOpPattern<triton::DescriptorLoadOp>,
      GenericOpPattern<triton::DescriptorStoreOp>,
      GenericOpPattern<triton::DescriptorReduceOp>,
      // this assumes the right layout will be set later for dot scaled.
      GenericOpPattern<triton::DotScaledOp>,
      // TLX plugin additions: legalize ttg ops that may appear with
      // unencoded tensor types from plugin custom ops at TTIR level.
      GenericOpPattern<triton::gpu::AsyncCopyGlobalToLocalOp>,
      GenericOpPattern<triton::gpu::LocalStoreOp>,
      GenericOpPattern<triton::gpu::LocalLoadOp>
      // clang-format on
      >(typeConverter, context);
#ifdef UTLX_TRITON_HAS_LOCAL_GATHER_SCATTER
  patterns.insert<GenericOpPattern<triton::gpu::LocalGatherOp>,
                  GenericOpPattern<triton::gpu::LocalScatterOp>>(typeConverter,
                                                                 context);
#endif
#ifdef UTLX_TRITON_HAS_CAT_OP
  patterns.insert<TritonCatPattern>(typeConverter, context);
#endif
#ifdef UTLX_TRITON_HAS_ATOMIC_LOAD_STORE
  // As upstream's populateTritonPatterns (triton-lang/triton#11591): without
  // these, tl.atomic_load / atomic_poll / atomic_store fail to legalize.
  patterns.insert<GenericOpPattern<triton::AtomicLoadOp>,
                  GenericOpPattern<triton::AtomicPollOp>,
                  GenericOpPattern<triton::AtomicStoreOp>>(typeConverter,
                                                           context);
#endif
}

//
// SCF patterns
//
// This is borrowed from ConvertForOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
struct SCFForPattern : public OpConversionPattern<scf::ForOp> {
  using OpConversionPattern::OpConversionPattern;
  // Ref: ConvertForOpTypes
  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp =
        cast<scf::ForOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().end());

    // Now, update all the types.

    // Convert the types of block arguments within the given region. This
    // replaces each block with a new block containing the updated signature.
    // The entry block may have a special conversion if `entryConversion` is
    // provided. On success, the new entry block to the region is returned for
    // convenience. Otherwise, failure is returned.
    if (failed(rewriter.convertRegionTypes(&newOp.getRegion(),
                                           *getTypeConverter()))) {
      return rewriter.notifyMatchFailure(op, "could not convert body types");
    }
    // Change the clone to use the updated operands. We could have cloned with
    // a IRMapping, but this seems a bit more direct.
    newOp->setOperands(adaptor.getOperands());
    // Update the result types to the new converted types.
    SmallVector<Type> newResultTypes;
    for (Type type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }
    for (auto t : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(t).setType(std::get<1>(t));

    rewriter.replaceOp(op, newOp.getResults());

    return success();
  }
};

// This is borrowed from ConvertFIfOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
class SCFIfPattern : public OpConversionPattern<scf::IfOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // TODO: Generalize this to any type conversion, not just 1:1.
    //
    // We need to implement something more sophisticated here that tracks which
    // types convert to which other types and does the appropriate
    // materialization logic.
    // For example, it's possible that one result type converts to 0 types and
    // another to 2 types, so newResultTypes would at least be the right size to
    // not crash in the llvm::zip call below, but then we would set the the
    // wrong type on the SSA values! These edge cases are also why we cannot
    // safely use the TypeConverter::convertTypes helper here.
    SmallVector<Type> newResultTypes;
    for (auto type : op.getResultTypes()) {
      Type newType = typeConverter->convertType(type);
      if (!newType)
        return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
      newResultTypes.push_back(newType);
    }

    // See comments in the ForOp pattern for why we clone without regions and
    // then inline.
    scf::IfOp newOp =
        cast<scf::IfOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getThenRegion(), newOp.getThenRegion(),
                                newOp.getThenRegion().end());
    rewriter.inlineRegionBefore(op.getElseRegion(), newOp.getElseRegion(),
                                newOp.getElseRegion().end());

    // Update the operands and types.
    newOp->setOperands(adaptor.getOperands());
    for (auto t : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(t).setType(std::get<1>(t));
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

// This is borrowed from ConvertFIfOpTypes in
//    SCF/Transforms/StructuralTypeConversions.cpp
class SCFWhilePattern : public OpConversionPattern<scf::WhileOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::WhileOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *converter = getTypeConverter();
    assert(converter);
    SmallVector<Type> newResultTypes;
    if (failed(converter->convertTypes(op.getResultTypes(), newResultTypes)))
      return failure();

    auto newOp = scf::WhileOp::create(rewriter, op.getLoc(), newResultTypes,
                                      adaptor.getOperands());
    for (auto i : {0u, 1u}) {
      auto &dstRegion = newOp.getRegion(i);
      rewriter.inlineRegionBefore(op.getRegion(i), dstRegion, dstRegion.end());
      if (failed(rewriter.convertRegionTypes(&dstRegion, *converter)))
        return rewriter.notifyMatchFailure(op, "could not convert body types");
    }
    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

class SCFConditionPattern : public OpConversionPattern<scf::ConditionOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(scf::ConditionOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.modifyOpInPlace(op,
                             [&]() { op->setOperands(adaptor.getOperands()); });
    return success();
  }
};

void populateSCFPatterns(TritonGPUTypeConverter &typeConverter,
                         RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<GenericOpPattern<scf::YieldOp>, SCFForPattern, SCFIfPattern,
               SCFWhilePattern, SCFConditionPattern>(typeConverter, context);
}

// CF

class CFBranchPattern : public OpConversionPattern<cf::BranchOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::BranchOp op, cf::BranchOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    auto newOp = rewriter.replaceOpWithNewOp<cf::BranchOp>(
        op, op.getSuccessor(), adaptor.getOperands());
    if (failed(rewriter.convertRegionTypes(newOp.getSuccessor()->getParent(),
                                           *converter)))
      return failure();
    return success();
  }
};

class CFCondBranchPattern : public OpConversionPattern<cf::CondBranchOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(cf::CondBranchOp op, cf::CondBranchOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto converter = getTypeConverter();
    auto newOp = rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        op, adaptor.getCondition(), op.getTrueDest(),
        adaptor.getTrueDestOperands(), op.getFalseDest(),
        adaptor.getFalseDestOperands());
    addNamedAttrs(newOp, adaptor.getAttributes());

    if (failed(rewriter.convertRegionTypes(newOp.getTrueDest()->getParent(),
                                           *converter)))
      return failure();
    if (failed(rewriter.convertRegionTypes(newOp.getFalseDest()->getParent(),
                                           *converter)))
      return failure();
    return success();
  }
};

void populateCFPatterns(TritonGPUTypeConverter &typeConverter,
                        RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<CFCondBranchPattern, CFBranchPattern>(typeConverter, context);
}

// ===========================================================================
// End: copied from TritonToTritonGPUPass.cpp
// ===========================================================================

// ===========================================================================
// TLXConvertTritonToTritonGPU pass — plugin wrapper around the above
// ===========================================================================

class TLXConvertTritonToTritonGPU
    : public PassWrapper<TLXConvertTritonToTritonGPU, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TLXConvertTritonToTritonGPU)

  TLXConvertTritonToTritonGPU(int numWarps, int threadsPerWarp, int numCTAs,
                              StringRef target)
      : numWarps(numWarps), threadsPerWarp(threadsPerWarp), numCTAs(numCTAs),
        target(target.str()) {}

  StringRef getArgument() const override {
    return "tlx-convert-triton-to-tritongpu";
  }

  StringRef getDescription() const override {
    return "Plugin version of ConvertTritonToTritonGPU with additional "
           "legalization for ttg.local_store/local_load/async_copy ops and, "
           "on NVIDIA, ttng.warp_group_dot_wait";
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    // --- Type converter (from TritonGPUConversion.cpp) ---
    TritonGPUTypeConverter typeConverter(context, numWarps, threadsPerWarp,
                                         numCTAs,
                                         /*enableSourceRemat=*/false);

    // --- Conversion target (from TritonGPUConversion.cpp) ---
    TritonGPUConversionTarget convTarget(*context, typeConverter);

    // TLX addition: override blanket TritonGPUDialect (and, below,
    // TritonNvidiaGPUDialect) legality for ops that may appear with unencoded
    // tensor types from plugin custom ops. Op-level legality takes precedence
    // over the dialect-level addLegalDialect.
    auto allTensorsEncoded = [](Operation *op) -> bool {
      for (auto operandType : op->getOperandTypes()) {
        if (auto rtt = dyn_cast<RankedTensorType>(operandType)) {
          if (!rtt.getEncoding())
            return false;
        }
      }
      for (auto resultType : op->getResultTypes()) {
        if (auto rtt = dyn_cast<RankedTensorType>(resultType)) {
          if (!rtt.getEncoding())
            return false;
        }
      }
      return true;
    };
    convTarget.addDynamicallyLegalOp<triton::gpu::AsyncCopyGlobalToLocalOp,
                                     triton::gpu::LocalLoadOp,
                                     triton::gpu::LocalStoreOp>(
        allTensorsEncoded);
#ifdef UTLX_TRITON_HAS_LOCAL_GATHER_SCATTER
    convTarget.addDynamicallyLegalOp<triton::gpu::LocalGatherOp,
                                     triton::gpu::LocalScatterOp>(
        allTensorsEncoded);
#endif

    // TLX addition, NVIDIA only: tlx.async_dot_wait (ttng.warp_group_dot_wait,
    // Hopper wgmma) can wait on a value with no encoding, e.g. an accumulator
    // carried out of a loop through tlx.release_layout. AMD has no wgmma and
    // never emits the op.
    const bool isCuda = target.find("cuda:") == 0;
    if (isCuda) {
      namespace ttng = triton::nvidia_gpu;
      convTarget.addDynamicallyLegalOp<ttng::WarpGroupDotWaitOp,
                                       ttng::AsyncTMAGatherOp,
                                       ttng::AsyncTMAScatterOp>(
          allTensorsEncoded);
    }

    // TLX addition: on AMD targets, rewrite ttng.init_barrier →
    // amdg.init_barrier before the conversion, since the AMD backend
    // marks the ttng dialect as illegal and has no lowering for it.
    // Mark the TritonNvidiaGPU dialect as legal so that ttng ops
    // (e.g. ttng.init_barrier on NVIDIA) pass through unchanged.
    // On AMD, we also mark amdg legal for the rewritten ops.
    convTarget.addLegalDialect<triton::nvidia_gpu::TritonNvidiaGPUDialect>();

    // Built by registered name rather than by linking against
    // triton::amdgpu::InitBarrierOp, the same way ops/NewOps.cpp handles ops it
    // cannot include. The Triton wheel ships no third_party/amd headers -- and
    // none of the generated .h.inc the dialect header needs -- so a wheel-based
    // build can never define UTLX_HAS_AMDGPU, which is what left these ops
    // unlowered. The dialect itself is present at runtime; note its name is
    // `amdg`, not `amdgpu` (that is MLIR's own unrelated dialect).
    if (target.find("hip:") == 0) {
      auto initBarrier =
          RegisteredOperationName::lookup("amdg.init_barrier", context);
      if (initBarrier) {
        OpBuilder builder(context);
        mod.walk([&](triton::nvidia_gpu::InitBarrierOp op) {
          builder.setInsertionPoint(op);
          OperationState state(op.getLoc(), *initBarrier);
          state.addOperands({op.getAlloc()});
          state.addAttribute("count", builder.getI32IntegerAttr(op.getCount()));
          builder.create(state);
          op.erase();
        });
        convTarget.addLegalDialect("amdg");
      }
    }

    // --- Rewrite patterns (from TritonToTritonGPUPass.cpp) ---
    RewritePatternSet patterns(context);
    populateArithPatternsAndLegality(typeConverter, patterns, convTarget);
    populateMathPatternsAndLegality(typeConverter, patterns, convTarget);
    FuncArgRenamer renamer;
    populateFunctionTypeConversions(typeConverter, renamer, patterns);
    populateTritonPatterns(typeConverter, patterns, numCTAs);

    if (target.find("hip:") == 0) {
      for (StringRef name :
           {"amdg.async_tdm_gather", "amdg.async_tdm_scatter"}) {
        convTarget.addDynamicallyLegalOp(
            OperationName(name, context),
            [&](Operation *op) { return typeConverter.isLegal(op); });
        patterns.add<TDMRowIndicesPattern>(typeConverter, name, context);
      }
      for (StringRef name : {"amdg.buffer_load", "amdg.buffer_load_to_local",
                             "amdg.buffer_store"}) {
        convTarget.addDynamicallyLegalOp(
            OperationName(name, context),
            [&](Operation *op) { return typeConverter.isLegal(op); });
        patterns.add<BufferOpTypesPattern>(typeConverter, name, context);
      }
    }
    // TODO: can we use
    //    mlir::scf::populateSCFStructurealTypeConversionsAndLegality(...) here?
    populateSCFPatterns(typeConverter, patterns);
    populateCFPatterns(typeConverter, patterns);
    patterns.insert<GenericOpPattern<ub::PoisonOp>>(typeConverter, context);
    if (isCuda) {
      namespace ttng = triton::nvidia_gpu;
      patterns.add<GenericOpPattern<ttng::WarpGroupDotWaitOp>,
                   GatherScatterOpPattern<ttng::AsyncTMAGatherOp>,
                   GatherScatterOpPattern<ttng::AsyncTMAScatterOp>>(
          typeConverter, context);
    }
    patterns.insert<TlxRequireLayoutPattern, TlxReleaseLayoutPattern>(
        typeConverter, context);
    // Tensor-typed layout ops must be converted; MemDesc-typed require_layout
    // is settled later by tlx-insert-and-propagate-layout, so leave it legal.
    convTarget.addDynamicallyLegalOp<mlir::triton::tlx::RequireLayoutOp>(
        [](mlir::triton::tlx::RequireLayoutOp op) {
          return !isa<RankedTensorType>(op.getType());
        });
    convTarget.addIllegalOp<mlir::triton::tlx::ReleaseLayoutOp>();
    // tlx.wave_vote takes a tensor predicate: give it the encoded operand.
    convTarget.addDynamicallyLegalOp<mlir::triton::tlx::WaveVoteOp,
                                     mlir::triton::tlx::RematerializedRangeOp>(
        allTensorsEncoded);
    patterns.insert<GenericOpPattern<mlir::triton::tlx::WaveVoteOp>,
                    GenericOpPattern<mlir::triton::tlx::RematerializedRangeOp>>(
        typeConverter, context);

    // Set module attributes (same as upstream ConvertTritonToTritonGPU).
    Builder b(&getContext());
    mod->setAttr(AttrNumWarpsName, b.getI32IntegerAttr(numWarps));
    mod->setAttr(AttrNumThreadsPerWarp, b.getI32IntegerAttr(threadsPerWarp));
    mod->setAttr(AttrNumCTAsName, b.getI32IntegerAttr(numCTAs));
    mod->setAttr(AttrTargetName, b.getStringAttr(target));

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();
  }

private:
  int numWarps;
  int threadsPerWarp;
  int numCTAs;
  std::string target;
};

// ===========================================================================
// TLXInsertAndPropagateLayout — combined InsertRequireLayout + PropagateLayout
//
// After accelerate_matmul assigns DotOperandEncodingAttr to dot inputs,
// this pass finds LocalLoadOps feeding DotOps and updates their source
// MemDesc encodings to match what the dots require, propagating backward
// through the MemDesc def chain (MemDescIndexOp → LocalAllocOp) and forward
// to the other views of the same buffer. Across a MemDescTransOp the encoding
// is permuted, as in Meta's fork's LayoutPropagation, so the transposed view
// stays verifier-consistent.
// ===========================================================================

class TLXInsertAndPropagateLayout
    : public PassWrapper<TLXInsertAndPropagateLayout, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TLXInsertAndPropagateLayout)

  StringRef getArgument() const override {
    return "tlx-insert-and-propagate-layout";
  }

  StringRef getDescription() const override {
    return "Updates MemDesc shared encodings to match DotOp operand "
           "requirements (combined InsertRequireLayout + PropagateLayout)";
  }

  // The encoding a MemDescTransOp's source needs for its result to carry
  // `resultEncoding`: the dialect's transpose inference, run with the inverse
  // permutation.
  static FailureOr<Attribute>
  inferTransSourceEncoding(triton::gpu::MemDescTransOp transOp,
                           Attribute resultEncoding) {
    auto order = transOp.getOrder();
    SmallVector<int32_t> inverse(order.size());
    for (auto [i, dim] : llvm::enumerate(order))
      inverse[dim] = i;
    auto *inferLayout = dyn_cast<triton::DialectInferLayoutInterface>(
        &resultEncoding.getDialect());
    Attribute srcEncoding;
    if (!inferLayout || failed(inferLayout->inferTransOpEncoding(
                            resultEncoding, transOp.getType().getShape(),
                            inverse, srcEncoding, transOp.getLoc())))
      return failure();
    return srcEncoding;
  }

  // The encoding a MemDescTransOp's result has when its source carries
  // `srcEncoding`.
  static FailureOr<Attribute>
  inferTransResultEncoding(triton::gpu::MemDescTransOp transOp,
                           Attribute srcEncoding) {
    auto *inferLayout = dyn_cast<triton::DialectInferLayoutInterface>(
        &srcEncoding.getDialect());
    Attribute resultEncoding;
    if (!inferLayout ||
        failed(inferLayout->inferTransOpEncoding(
            srcEncoding, transOp.getSrc().getType().getShape(),
            transOp.getOrder(), resultEncoding, transOp.getLoc())))
      return failure();
    return resultEncoding;
  }

  // Set by tlx.local_alloc(layout=...) on the alloc it creates with the
  // kernel's encoding (mem_ops._PINNED_ALLOC_ATTR).
  static constexpr llvm::StringLiteral kPinnedAllocAttr = "utlx.pinned_layout";

  // Whether the memdesc view chain of `memDesc` starts at such an alloc.
  static bool reachesPinnedAlloc(Value memDesc) {
    DenseSet<Value> seen;
    SmallVector<Value> work{memDesc};
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      Operation *def = v.getDefiningOp();
      if (!def)
        continue;
      if (def->hasAttr(kPinnedAllocAttr))
        return true;
      for (Value operand : def->getOperands())
        if (isa<triton::gpu::MemDescType>(operand.getType()))
          work.push_back(operand);
    }
    return false;
  }

  // Give `memDesc` the encoding `targetEncoding`, then carry it to every view
  // of the same buffer: backward through the def chain to the allocation, and
  // forward from each value to the views taken of it (e.g. the memdesc_index a
  // prologue async_copy writes through), so all of them agree.
  LogicalResult propagateEncoding(Value memDesc, Attribute targetEncoding,
                                  DenseSet<Value> &visited) {
    if (!visited.insert(memDesc).second)
      return success();

    auto memDescType = dyn_cast<triton::gpu::MemDescType>(memDesc.getType());
    if (!memDescType)
      return success();

    auto newType = triton::gpu::MemDescType::get(
        memDescType.getShape(), memDescType.getElementType(), targetEncoding,
        memDescType.getMemorySpace(), memDescType.getMutableMemory());
    memDesc.setType(newType);

    if (auto *defOp = memDesc.getDefiningOp()) {
      if (auto transOp = dyn_cast<triton::gpu::MemDescTransOp>(defOp)) {
        FailureOr<Attribute> srcEncoding =
            inferTransSourceEncoding(transOp, targetEncoding);
        if (failed(srcEncoding))
          return transOp.emitError("cannot infer the source encoding of a "
                                   "transposed view of ")
                 << targetEncoding;
        if (failed(propagateEncoding(transOp.getSrc(), *srcEncoding, visited)))
          return failure();
      } else {
        for (auto operand : defOp->getOperands()) {
          if (isa<triton::gpu::MemDescType>(operand.getType()) &&
              failed(propagateEncoding(operand, targetEncoding, visited)))
            return failure();
        }
      }
    }

    for (Operation *user : llvm::make_early_inc_range(memDesc.getUsers())) {
      if (auto transOp = dyn_cast<triton::gpu::MemDescTransOp>(user)) {
        if (transOp.getSrc() != memDesc)
          continue;
        FailureOr<Attribute> resultEncoding =
            inferTransResultEncoding(transOp, targetEncoding);
        if (failed(resultEncoding))
          return transOp.emitError("cannot infer the encoding of a "
                                   "transposed view of ")
                 << targetEncoding;
        if (failed(propagateEncoding(transOp.getResult(), *resultEncoding,
                                     visited)))
          return failure();
      } else if (isa<triton::gpu::MemDescIndexOp,
                     triton::gpu::MemDescSubsliceOp>(user)) {
        if (failed(
                propagateEncoding(user->getResult(0), targetEncoding, visited)))
          return failure();
      }
    }
    return success();
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();

    WalkResult result = mod.walk([&](triton::DotOp dotOp) {
      SetVector<Operation *> backwardSet;
      BackwardSliceOptions options;
      options.inclusive = false;
      options.omitUsesFromAbove = false;
      if (failed(getBackwardSlice(dotOp.getOperation(), &backwardSet, options)))
        return WalkResult::interrupt();

      for (Operation *op : backwardSet) {
        auto localLoadOp = dyn_cast<triton::gpu::LocalLoadOp>(op);
        if (!localLoadOp)
          continue;

        bool incompatible = false;
        auto encoding = getSharedEncIfAllUsersAreDotEnc(
                            localLoadOp->getResult(0), incompatible)
                            .value_or(nullptr);
        if (!encoding)
          continue;

        // The derived encoding takes its order from the loaded registers.
        // Keep the order the memdesc already has instead, as fbtriton does: for
        // a transposed view of a row-major load (tlx.local_trans) the register
        // order would make the buffer column-major, which no direct-to-LDS
        // async copy can write.
        auto srcType = cast<triton::gpu::MemDescType>(
            localLoadOp->getOperand(0).getType());
        // Padded and shared-linear encodings only come from an explicit
        // tlx.local_alloc(layout=...): the kernel pinned that image (and sized
        // its async copies for it), so it is not ours to retag.
        if (isa_and_nonnull<triton::gpu::PaddedSharedEncodingAttr,
                            triton::gpu::SharedLinearEncodingAttr>(
                srcType.getEncoding()))
          continue;
        // Likewise any alloc the kernel gave a layout (e.g. a swizzled
        // shared layout chosen against bank conflicts). The encoding alone
        // cannot tell: an alloc without layout= is swizzled too (the
        // default), and that one is ours to retag, so mem_ops marks the
        // explicit ones.
        if (reachesPinnedAlloc(localLoadOp->getOperand(0)))
          continue;
        if (isa_and_nonnull<triton::gpu::SharedEncodingTrait>(
                srcType.getEncoding())) {
          SmallVector<unsigned> userOrder = triton::gpu::getOrder(srcType);
          if (ArrayRef<unsigned>(userOrder) != encoding.getOrder())
            encoding = triton::gpu::SwizzledSharedEncodingAttr::get(
                encoding.getContext(), encoding.getVec(),
                encoding.getPerPhase(), encoding.getMaxPhase(), userOrder,
                encoding.getCGALayout());
        }

        DenseSet<Value> visited;
        if (failed(propagateEncoding(localLoadOp->getOperand(0),
                                     cast<Attribute>(encoding), visited)))
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace

static std::unique_ptr<Pass>
createTLXConvertTritonToTritonGPUPass(int numWarps, int threadsPerWarp,
                                      int numCTAs, llvm::StringRef target) {
  return std::make_unique<TLXConvertTritonToTritonGPU>(numWarps, threadsPerWarp,
                                                       numCTAs, target);
}

static std::unique_ptr<Pass> createTLXInsertAndPropagateLayoutPass() {
  return std::make_unique<TLXInsertAndPropagateLayout>();
}

// ===========================================================================
// Plugin pass API
// ===========================================================================

// args layout: [target, numWarps, threadsPerWarp, numCTAs]
// (target is e.g. "hip:gfx950" or "cuda:90")
void addUTLXConversionPass(mlir::PassManager *pm,
                           const std::vector<std::string> &args) {
  std::string target = args.size() > 0 ? args[0] : "";
  int numWarps = args.size() > 1 ? std::atoi(args[1].c_str()) : 4;
  int threadsPerWarp = args.size() > 2 ? std::atoi(args[2].c_str()) : 32;
  int numCTAs = args.size() > 3 ? std::atoi(args[3].c_str()) : 1;
  pm->addPass(createTLXConvertTritonToTritonGPUPass(numWarps, threadsPerWarp,
                                                    numCTAs, target));
}

void registerUTLXConversionPass() {
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createTLXConvertTritonToTritonGPUPass(
        /*numWarps=*/4, /*threadsPerWarp=*/32, /*numCTAs=*/1, /*target=*/"");
  });
}

void addUTLXInsertAndPropagatePass(mlir::PassManager *pm,
                                   const std::vector<std::string> &) {
  pm->addPass(createTLXInsertAndPropagateLayoutPass());
}

void registerUTLXInsertAndPropagatePass() {
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createTLXInsertAndPropagateLayoutPass();
  });
}

// Pass functions are referenced by tritonGetPluginInfo() in
// uTLXPlugin.cpp.
