/// Runtime op wrappers for new/modified MLIR ops introduced in triton-fb.
///
/// All ops are created via runtime op lookup using
/// mlir::RegisteredOperationName::lookup() so the plugin can build against
/// unpatched triton. If the op is not registered (unpatched build), a warning
/// is printed and the call is a no-op.

#include "ops/NewOps.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Parser/Parser.h"
#include "passes/Passes.h"
#include "tlx/dialect/include/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/Support/raw_ostream.h"

namespace ttg = mlir::triton::gpu;
namespace ttng = mlir::triton::nvidia_gpu;
namespace tlx = mlir::triton::tlx;

// ---------------------------------------------------------------------------
// Helper: create an op by runtime name lookup
// ---------------------------------------------------------------------------

static mlir::Operation *
createRuntimeOp(mlir::OpBuilder &builder, mlir::Location loc,
                llvm::StringRef opName, mlir::TypeRange resultTypes,
                mlir::ValueRange operands,
                llvm::ArrayRef<mlir::NamedAttribute> attrs = {}) {
  auto *ctx = builder.getContext();
  auto registeredOp = mlir::RegisteredOperationName::lookup(opName, ctx);
  if (!registeredOp) {
    // Report against the kernel line rather than to bare stderr, so the note
    // names the statement that asked for the op. The plugin is built
    // -fno-exceptions and there is no failure channel back through the op
    // table, so this cannot stop codegen on its own: ops that return a value
    // leave their result slot null, which `_compat.checked_handle` turns into
    // a Python error at the call site.
    mlir::emitError(loc) << "uTLX: '" << opName
                         << "' is not registered in this Triton build";
    return nullptr;
  }
  mlir::OperationState state(loc, *registeredOp);
  state.addTypes(resultTypes);
  state.addOperands(operands);
  state.addAttributes(attrs);
  return builder.create(state);
}

// ---------------------------------------------------------------------------
// TTG ops
// ---------------------------------------------------------------------------

/// utlx_remote_shmem_store(src, dst, ctaRank)
void utlx::createRemoteShmemStore(TritonOpBuilder &self,
                                  std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                  "ttg.remote_shmem_store", {},
                  {operands[0], operands[1], operands[2]});
}

/// utlx_async_remote_shmem_store(src, dst, ctaRank, barrier)
void utlx::createAsyncRemoteShmemStore(TritonOpBuilder &self,
                                       std::vector<mlir::Value> &operands) {
  if (operands.size() < 4)
    return;
  createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                  "ttg.async_remote_shmem_store", {},
                  {operands[0], operands[1], operands[2], operands[3]});
}

/// utlx_clock64() -> i64
void utlx::createClock64(TritonOpBuilder &self,
                         std::vector<mlir::Value> &operands) {
  auto i64Ty = self.getBuilder().getI64Type();
  auto *op = createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                             "ttg.clock64", {i64Ty}, {});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

// ---------------------------------------------------------------------------
// TTNG ops
// ---------------------------------------------------------------------------

/// utlx_async_store(src, dst, size)
void utlx::createAsyncStore(TritonOpBuilder &self,
                            std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  createRuntimeOp(self.getBuilder(), self.getLastLoc(), "ttng.async_store", {},
                  {operands[0], operands[1], operands[2]});
}

/// utlx_fence(scope_str_as_i32_constant)
/// operands[0] = result slot (unused, void op)
/// operands[1] = scope, as an i32 constant: 0="gpu", 1="sys"
void utlx::createFence(TritonOpBuilder &self,
                       std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  auto &builder = self.getBuilder();
  auto loc = self.getLastLoc();

  // Decode scope from i32 constant
  llvm::StringRef scope = "gpu";
  if (auto constOp = mlir::dyn_cast_or_null<mlir::arith::ConstantIntOp>(
          operands[1].getDefiningOp())) {
    if (constOp.value() == 1)
      scope = "sys";
  }

  auto scopeAttr = builder.getNamedAttr("scope", builder.getStringAttr(scope));
  createRuntimeOp(builder, loc, "ttng.fence", {}, {}, {scopeAttr});
}

/// utlx_map_to_remote_buffer(src, ctaRank) -> memdesc
void utlx::createMapToRemoteBuffer(TritonOpBuilder &self,
                                   std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  mlir::Value src = operands[1];
  mlir::Value ctaRank = operands[2];

  auto *op = createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                             "ttng.map_to_remote_buffer", {src.getType()},
                             {src, ctaRank});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_cluster_size_1d() -> i32
void utlx::createClusterSize1D(TritonOpBuilder &self,
                               std::vector<mlir::Value> &operands) {
  auto i32Ty = self.getBuilder().getI32Type();
  auto *op = createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                             "ttng.cluster_size_1d", {i32Ty}, {});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_async_clc_try_cancel(mbarAlloc, clcResAlloc)
void utlx::createAsyncCLCTryCancel(TritonOpBuilder &self,
                                   std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                  "ttng.async_clc_try_cancel", {}, {operands[0], operands[1]});
}

/// utlx_clc_query_cancel(clcResAlloc) -> i32
void utlx::createCLCQueryCancel(TritonOpBuilder &self,
                                std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  auto i32Ty = self.getBuilder().getI32Type();
  auto *op = createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                             "ttng.clc_query_cancel", {i32Ty}, {operands[1]});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_vote_ballot_sync(mask, pred) -> i32 or tensor
void utlx::createVoteBallotSync(TritonOpBuilder &self,
                                std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  mlir::Value mask = operands[1];
  mlir::Value pred = operands[2];

  // Result type: i32 for scalar pred, tensor<i32> for tensor pred
  mlir::Type resultType;
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(pred.getType())) {
    resultType = mlir::RankedTensorType::get(tensorTy.getShape(),
                                             self.getBuilder().getI32Type());
  } else {
    resultType = self.getBuilder().getI32Type();
  }

  auto *op =
      createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                      "ttng.vote_ballot_sync", {resultType}, {mask, pred});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_async_tma_prefetch(desc, coord0, coord1, ..., pred)
/// operands[0] = result slot (unused, void op)
/// operands[1] = desc
/// operands[2..N-1] = coordinates
/// operands[N-1] = pred (i1)
void utlx::createAsyncTMAPrefetch(TritonOpBuilder &self,
                                  std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  // Last operand is pred, middle are coordinates
  mlir::Value desc = operands[1];
  mlir::Value pred = operands.back();
  llvm::SmallVector<mlir::Value> allOperands;
  allOperands.push_back(desc);
  for (size_t i = 2; i < operands.size() - 1; ++i)
    allOperands.push_back(operands[i]);
  allOperands.push_back(pred);

  createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                  "ttng.async_tma_prefetch", {}, allOperands);
}

/// utlx_match_tensor_desc_layout(desc, sharedView)
/// Give a kernel-argument descriptor the NVMMA layout of the shared view a
/// TMA copy is about to go through, so the copy verifies against it; see
/// utlx::matchTensorDescToSharedLayout.
static std::optional<int64_t> extractConstInt(mlir::Value v);

void utlx::createMatchTensorDescLayout(TritonOpBuilder &self,
                                       std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  auto viewType = mlir::dyn_cast<ttg::MemDescType>(operands[2].getType());
  if (!viewType)
    return;
  bool allowDeviceRowDesc =
      operands.size() > 3 && extractConstInt(operands[3]).value_or(0);
  utlx::matchTensorDescToSharedLayout(operands[1], viewType.getEncoding(),
                                      allowDeviceRowDesc);
}

/// utlx_named_barrier_arrive(bar, numThreads)
void utlx::createNamedBarrierArrive(TritonOpBuilder &self,
                                    std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  self.create<tlx::NamedBarrierArriveOp>(operands[1], operands[2]);
}

/// utlx_named_barrier_wait(bar, numThreads)
void utlx::createNamedBarrierWait(TritonOpBuilder &self,
                                  std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  self.create<tlx::NamedBarrierWaitOp>(operands[1], operands[2]);
}

// ---------------------------------------------------------------------------
// AMD ops
// ---------------------------------------------------------------------------

/// utlx_read_barrier_phase(alloc) -> i32
void utlx::createReadBarrierPhase(TritonOpBuilder &self,
                                  std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  auto i32Ty = self.getBuilder().getI32Type();
  auto *op = createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                             "amdg.read_barrier_phase", {i32Ty}, {operands[1]});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// rocdl.sched.barrier with an empty mask: nothing is scheduled across it.
static void createSchedBarrierNone(mlir::OpBuilder &builder,
                                   mlir::Location loc) {
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  if (auto mask = mlir::parseAttribute("#rocdl<sched_group_mask none>",
                                       builder.getContext()))
    attrs.push_back(builder.getNamedAttr("mask", mask));
  createRuntimeOp(builder, loc, "rocdl.sched.barrier", {}, {}, attrs);
}

/// utlx_workgroup_barrier(): TLX's workgroup_barrier. The local barrier orders
/// shared memory; the scheduling barriers keep the scheduler from moving other
/// instructions across it.
void utlx::createWorkgroupBarrier(TritonOpBuilder &self,
                                  std::vector<mlir::Value> &) {
  auto &builder = self.getBuilder();
  auto loc = self.getLastLoc();
  createSchedBarrierNone(builder, loc);
  self.create<ttg::BarrierOp>(ttg::AddrSpace::Local);
  createSchedBarrierNone(builder, loc);
}

/// The amdg buffer ops take their optional operands as AttrSizedOperandSegments
/// and a trusted `contiguity` vector-width attribute. `segments` gives each
/// operand group's size in declaration order; `args` holds the present
/// operands in that order.
///
/// Stock TritonAMDGPUCanonicalizePointers cannot rewrite these ops; the
/// utlx-hide-buffer-op-bases / utlx-restore-buffer-op-bases passes around it
/// take care of that.
static mlir::Operation *
createBufferOp(TritonOpBuilder &self, llvm::StringRef opName,
               mlir::TypeRange resultTypes, mlir::ValueRange args,
               llvm::ArrayRef<int32_t> segments, mlir::Value contiguityVal,
               mlir::Attribute cachePolicy = {}) {
  auto contiguity = extractConstInt(contiguityVal);
  if (!contiguity || *contiguity < 1)
    return nullptr;
  // The register group the caller promised, before the transaction cap below:
  // a cached store checks its layout against the whole group.
  int64_t group = *contiguity;
  // A buffer access moves at most 128 bits; a wider vector cannot be selected
  // (as in ConvertToBufferOps, which takes min(128 / bits, contiguity)).
  for (mlir::Value arg : args)
    if (auto ptrTy = mlir::dyn_cast<mlir::triton::PointerType>(arg.getType())) {
      mlir::Type elementTy = ptrTy.getPointeeType();
      if (elementTy.isIntOrFloat() && elementTy.getIntOrFloatBitWidth() > 0)
        contiguity = std::min<int64_t>(
            *contiguity,
            std::max(128u / elementTy.getIntOrFloatBitWidth(), 1u));
      break;
    }
  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::NamedAttribute> attrs = {
      builder.getNamedAttr("operandSegmentSizes",
                           builder.getDenseI32ArrayAttr(segments)),
      builder.getNamedAttr("contiguity",
                           builder.getI32IntegerAttr(*contiguity)),
  };
  if (cachePolicy) {
    attrs.push_back(builder.getNamedAttr("cachePolicy", cachePolicy));
    attrs.push_back(builder.getNamedAttr("utlx.buffer_store_group",
                                         builder.getI32IntegerAttr(group)));
  }
  // The contiguity holds for the offsets' layout only; record it for
  // utlx-keep-buffer-op-layout. All tensor operands share that layout.
  if (group > 1)
    for (mlir::Value arg : args)
      if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(arg.getType()))
        if (tensorTy.getEncoding()) {
          attrs.push_back(builder.getNamedAttr("utlx.buffer_layout",
                                               tensorTy.getEncoding()));
          break;
        }
  return createRuntimeOp(builder, self.getLastLoc(), opName, resultTypes, args,
                         attrs);
}

/// utlx_buffer_load(result_slot, ptr, offsets, [mask, [other,]] contiguity)
/// -> tensor with the shape and encoding of `offsets`.
void utlx::createBufferLoad(TritonOpBuilder &self,
                            std::vector<mlir::Value> &operands) {
  if (operands.size() < 4 || operands.size() > 6)
    return;
  int32_t numOpt = operands.size() - 4;
  mlir::Value ptr = operands[1], offsets = operands[2];
  auto ptrTy = mlir::dyn_cast<mlir::triton::PointerType>(ptr.getType());
  auto offsetsTy = mlir::dyn_cast<mlir::RankedTensorType>(offsets.getType());
  if (!ptrTy || !offsetsTy)
    return;
  auto resultTy = mlir::RankedTensorType::get(
      offsetsTy.getShape(), ptrTy.getPointeeType(), offsetsTy.getEncoding());
  llvm::SmallVector<mlir::Value> args(operands.begin() + 1, operands.end() - 1);
  // ptr, offsets, stride, mask, other
  auto *op = createBufferOp(self, "amdg.buffer_load", {resultTy}, args,
                            {1, 1, 0, numOpt > 0, numOpt > 1}, operands.back());
  if (op)
    operands[0] = op->getResult(0);
}

/// utlx_buffer_load_to_local(result_slot, dest, ptr, offsets,
///                           [mask, [other,]] contiguity) -> async token
void utlx::createBufferLoadToLocal(TritonOpBuilder &self,
                                   std::vector<mlir::Value> &operands) {
  if (operands.size() < 5 || operands.size() > 7)
    return;
  int32_t numOpt = operands.size() - 5;
  llvm::SmallVector<mlir::Value> args(operands.begin() + 1, operands.end() - 1);
  auto token = self.getBuilder().getType<ttg::AsyncTokenType>();
  // dest, ptr, offsets, mask, other, stride
  auto *op =
      createBufferOp(self, "amdg.buffer_load_to_local", {token}, args,
                     {1, 1, 1, numOpt > 0, numOpt > 1, 0}, operands.back());
  if (op)
    operands[0] = op->getResult(0);
}

/// Apply the layout of a directly pinned stored value to implicit offsets.
/// A plain layout carrier or pin=False is not proof that the value is pinned.
void utlx::createPinnedStoreOffsets(TritonOpBuilder &self,
                                    std::vector<mlir::Value> &operands) {
  if (operands.size() != 4)
    return;
  mlir::Value offsets = operands[1], value = operands[2];
  auto pin = value.getDefiningOp<tlx::RequireLayoutOp>();
  auto ty = mlir::dyn_cast<mlir::RankedTensorType>(value.getType());
  auto offsetTy = mlir::dyn_cast<mlir::RankedTensorType>(offsets.getType());
  auto width = extractConstInt(operands[3]);
  if (!pin || !pin->hasAttr("utlx.pinned") || !ty || !offsetTy ||
      offsetTy.getShape() != ty.getShape() || !width || *width <= 1 ||
      !mlir::isa_and_nonnull<ttg::DistributedEncodingTrait>(ty.getEncoding()))
    return;
  auto order = ttg::getOrder(ty);
  if (order.empty() || *width > ttg::getContigPerThread(ty)[order.front()])
    return;
  operands[0] = self.create<tlx::RequireLayoutOp>(
      offsetTy.cloneWithEncoding(ty.getEncoding()), offsets);
}

/// utlx_buffer_store([cache_modifier,] value, ptr, offsets, [mask,] contiguity)
void utlx::createBufferStore(TritonOpBuilder &self,
                             std::vector<mlir::Value> &operands) {
  if (operands.size() < 5 || operands.size() > 7)
    return;
  // The stored value is always a tensor; a leading scalar is a cache enum.
  bool hasCache = operands[1].getType().isInteger(32);
  size_t firstArg = hasCache ? 2 : 1;
  size_t numArgs = operands.size() - firstArg - 1;
  if (numArgs < 3 || numArgs > 4)
    return;
  mlir::Attribute cachePolicy;
#ifdef UTLX_TRITON_GE_3_9
  if (hasCache) {
    namespace tt = mlir::triton;
    auto code = extractConstInt(operands[1]);
    if (!code)
      return;
    cachePolicy = tt::CachePolicyAttr::get(
        self.getBuilder().getContext(), static_cast<tt::CacheModifier>(*code),
        tt::EvictionPolicy::NORMAL);
  }
#else
  if (hasCache)
    return;
#endif
  llvm::ArrayRef<mlir::Value> args(operands);
  // value, ptr, offsets, stride, mask
  createBufferOp(self, "amdg.buffer_store", {}, args.slice(firstArg, numArgs),
                 {1, 1, 1, 0, numArgs == 4}, operands.back(), cachePolicy);
}

// ---------------------------------------------------------------------------
// Modified ops
// ---------------------------------------------------------------------------

/// utlx_fp_to_fp_with_rbits(result_slot, src, rbits, rounding_mode)
/// rounding_mode: i32 constant encoding TT_RoundingMode
///   (runtime lookup of enum values; 0=RTNE, 1=RTZ, 2=RS for stochastic)
void utlx::createFpToFpWithRbits(TritonOpBuilder &self,
                                 std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  auto &builder = self.getBuilder();
  auto loc = self.getLastLoc();

  mlir::Value src = operands[1];
  mlir::Value rbits = operands.size() > 3 ? operands[2] : mlir::Value();

  // Build attributes
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  if (operands.size() > 3) {
    // Last operand encodes rounding mode as i32 constant
    if (auto constOp = mlir::dyn_cast_or_null<mlir::arith::ConstantIntOp>(
            operands.back().getDefiningOp())) {
      auto *ctx = builder.getContext();
      // Look up the rounding mode enum attr
      auto roundingAttrName = mlir::StringAttr::get(ctx, "rounding");
      int64_t mode = constOp.value();
      // Try to create the enum attr string
      llvm::StringRef modeStr;
      switch (mode) {
      case 0:
        modeStr = "rtne";
        break;
      case 1:
        modeStr = "rtz";
        break;
      case 2:
        modeStr = "rs";
        break;
      default:
        modeStr = "rtne";
        break;
      }
      attrs.push_back(builder.getNamedAttr(
          "rounding", mlir::StringAttr::get(ctx, modeStr)));
    }
  }

  // Build operand list: src, optional rbits
  llvm::SmallVector<mlir::Value> opOperands = {src};
  if (rbits)
    opOperands.push_back(rbits);

  // Result type matches src type (same shape, but potentially different elem)
  // Caller must set up operands[0] type carrier for the desired result type
  mlir::Type resultType = operands[0].getType();

  auto *op = createRuntimeOp(builder, loc, "tt.fp_to_fp", {resultType},
                             opOperands, attrs);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

// ---------------------------------------------------------------------------
// Helper: extract a constant integer from an arith.constant Value
// ---------------------------------------------------------------------------

static std::optional<int64_t> extractConstInt(mlir::Value v) {
  if (auto constIntOp =
          mlir::dyn_cast_or_null<mlir::arith::ConstantIntOp>(v.getDefiningOp()))
    return constIntOp.value();
  if (auto constOp =
          mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(v.getDefiningOp())) {
    if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(constOp.getValue()))
      return intAttr.getInt();
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Combined require-layout ops
// ---------------------------------------------------------------------------

/// utlx_require_nv_mma_shared_layout(result_slot, src, shape..., order...,
///                                     fp4Padded, swizzled)
/// All shape/order/flags are i32 constants.
/// Layout: shape = [rank values], order = [rank values], then fp4Padded,
/// swizzled Total operands = 1(result) + 1(src) + rank(shape) + rank(order) +
/// 2(flags) The rank is inferred: (numOperands - 4) / 2
void utlx::createRequireNvMmaSharedLayout(TritonOpBuilder &self,
                                          std::vector<mlir::Value> &operands) {
  if (operands.size() < 6) // at least rank=1
    return;

  mlir::Value src = operands[1];
  auto srcType = mlir::dyn_cast<ttg::MemDescType>(src.getType());
  if (!srcType)
    return;

  // Last two operands are fp4Padded, swizzled flags
  auto fp4PaddedVal = extractConstInt(operands[operands.size() - 2]);
  auto swizzledVal = extractConstInt(operands[operands.size() - 1]);
  if (!fp4PaddedVal || !swizzledVal)
    return;
  bool fp4Padded = *fp4PaddedVal != 0;
  bool swizzled = *swizzledVal != 0;

  // Remaining operands between src and flags: shape + order
  size_t numShapeOrder =
      operands.size() - 4; // minus result, src, fp4, swizzled
  if (numShapeOrder % 2 != 0)
    return;
  unsigned rank = numShapeOrder / 2;

  llvm::SmallVector<int64_t> shape;
  llvm::SmallVector<unsigned> order;
  for (unsigned i = 0; i < rank; ++i) {
    auto v = extractConstInt(operands[2 + i]);
    if (!v)
      return;
    shape.push_back(*v);
  }
  for (unsigned i = 0; i < rank; ++i) {
    auto v = extractConstInt(operands[2 + rank + i]);
    if (!v)
      return;
    order.push_back(static_cast<unsigned>(*v));
  }

  auto *context = self.getBuilder().getContext();
  auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(context, rank);

  // A view that already carries an NVMMA encoding, e.g. one given explicitly
  // to tlx.local_reinterpret, describes how the bytes really sit in shared
  // memory, and the MMA reads any swizzle width. Nothing runs after this on
  // NVIDIA that could retag the view to the default encoding, so a
  // require_layout to it would survive to LLVM. Keep the view as it is.
  bool transposed = rank > 1 && order[0] == 0;
  if (auto srcEnc =
          mlir::dyn_cast<ttg::NVMMASharedEncodingAttr>(srcType.getEncoding());
      srcEnc &&
      srcEnc.getElementBitWidth() ==
          srcType.getElementType().getIntOrFloatBitWidth() &&
      srcEnc.getFp4Padded() == fp4Padded &&
      srcEnc.getTransposed() == transposed &&
      (srcEnc.getSwizzlingByteWidth() != 0) == swizzled) {
    operands[0] = src;
    return;
  }

  mlir::Attribute encoding;
  if (swizzled) {
    encoding = ttg::NVMMASharedEncodingAttr::get(
        context, shape, order, cgaLayout, srcType.getElementType(), fp4Padded);
  } else {
    encoding = ttg::NVMMASharedEncodingAttr::get(
        context, /*swizzlingByteWidth=*/0,
        /*transposed=*/order[0] == 0,
        srcType.getElementType().getIntOrFloatBitWidth(), fp4Padded, cgaLayout);
  }

  auto newType = ttg::MemDescType::get(
      srcType.getShape(), srcType.getElementType(), encoding,
      srcType.getMemorySpace(), srcType.getMutableMemory(),
      srcType.getAllocShape());
  operands[0] = self.create<tlx::RequireLayoutOp>(newType, src);
}

/// utlx_require_nv_mma_layout(result_slot, opndA, opndAcc, version,
///                              versionMinor, moduleNumWarps)
void utlx::createRequireNvMmaLayout(TritonOpBuilder &self,
                                    std::vector<mlir::Value> &operands) {
  if (operands.size() < 6)
    return;

  mlir::Value opndA = operands[1];
  mlir::Value opndAcc = operands[2];
  auto versionVal = extractConstInt(operands[3]);
  auto versionMinorVal = extractConstInt(operands[4]);
  auto moduleNumWarpsVal = extractConstInt(operands[5]);
  if (!versionVal || !versionMinorVal || !moduleNumWarpsVal)
    return;

  unsigned versionMajor = static_cast<unsigned>(*versionVal);
  unsigned versionMinor = static_cast<unsigned>(*versionMinorVal);
  unsigned moduleNumWarps = static_cast<unsigned>(*moduleNumWarpsVal);

  auto *context = self.getBuilder().getContext();

  // Get element type of A
  mlir::Type dtypeA;
  if (auto memDesc = mlir::dyn_cast<ttg::MemDescType>(opndA.getType()))
    dtypeA = memDesc.getElementType();
  else if (auto tensorTy =
               mlir::dyn_cast<mlir::RankedTensorType>(opndA.getType()))
    dtypeA = tensorTy.getElementType();
  else
    return;

  auto retType = mlir::dyn_cast<mlir::RankedTensorType>(opndAcc.getType());
  if (!retType)
    return;
  auto retShapePerCTA = retType.getShape();

  // Look up contextual num_warps
  mlir::Block *parentBlock = self.getBuilder().getInsertionBlock();
  unsigned numWarps = moduleNumWarps;
  if (parentBlock) {
    if (auto *parentOp = parentBlock->getParentOp()) {
      auto contextualWarps = ttg::maybeLookupNumWarps(parentOp);
      if (contextualWarps)
        numWarps = static_cast<unsigned>(*contextualWarps);
    }
  }

  auto instrShape = mlir::mmaVersionToInstrShape(versionMajor, retShapePerCTA,
                                                 dtypeA, numWarps);

  llvm::SmallVector<unsigned, 2> warpsPerCTA = {numWarps, 1};
  auto CTALayout = ttg::CGAEncodingAttr::get1CTALayout(context, 2);
  auto encoding = ttg::NvidiaMmaEncodingAttr::get(
      context, versionMajor, versionMinor, warpsPerCTA, CTALayout, instrShape);

  auto newType = mlir::RankedTensorType::get(
      retType.getShape(), retType.getElementType(), encoding);
  operands[0] = self.create<tlx::RequireLayoutOp>(newType, opndAcc);
}

/// utlx_require_dot_operand_layout(result_slot, opnd, opIdx, parent_carrier)
/// parent_carrier: a Value whose type has the parent encoding (from
/// require_nv_mma_layout)
void utlx::createRequireDotOperandLayout(TritonOpBuilder &self,
                                         std::vector<mlir::Value> &operands) {
  if (operands.size() < 4)
    return;

  mlir::Value opnd = operands[1];
  auto opIdxVal = extractConstInt(operands[2]);
  if (!opIdxVal)
    return;
  unsigned opIdx = static_cast<unsigned>(*opIdxVal);
  mlir::Value parentCarrier = operands[3];

  auto *context = self.getBuilder().getContext();

  // Get parent encoding from the carrier value's type
  mlir::Attribute parentEnc;
  if (auto tensorTy =
          mlir::dyn_cast<mlir::RankedTensorType>(parentCarrier.getType()))
    parentEnc = tensorTy.getEncoding();
  else
    return;

  if (!parentEnc)
    return;

  auto opndType = mlir::dyn_cast<mlir::RankedTensorType>(opnd.getType());
  if (!opndType)
    return;

  // Optional trailing kWidth operand. AMD MFMA dot operands need it stated
  // explicitly; the element-type overload only infers it for NVIDIA MMA.
  mlir::Attribute encoding;
  std::optional<int64_t> kWidth;
  if (operands.size() >= 5)
    kWidth = extractConstInt(operands[4]);
  if (kWidth && *kWidth > 0)
    encoding = ttg::DotOperandEncodingAttr::get(context, opIdx, parentEnc,
                                                static_cast<unsigned>(*kWidth));
  else
    encoding = ttg::DotOperandEncodingAttr::get(context, opIdx, parentEnc,
                                                opndType.getElementType());

  auto newType = mlir::RankedTensorType::get(
      opndType.getShape(), opndType.getElementType(), encoding);
  operands[0] = self.create<tlx::RequireLayoutOp>(newType, opnd);
}

/// utlx_make_slice_layout(result_slot, parent_carrier, dim)
///
/// Builds a SliceEncodingAttr over the parent carrier's encoding and returns a
/// new carrier holding it. Shape is the parent's with `dim` dropped.
void utlx::createMakeSliceLayout(TritonOpBuilder &self,
                                 std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;

  auto parentTy = mlir::dyn_cast<mlir::RankedTensorType>(operands[1].getType());
  auto dimVal = extractConstInt(operands[2]);
  if (!parentTy || !parentTy.getEncoding() || !dimVal)
    return;
  unsigned dim = static_cast<unsigned>(*dimVal);
  if (dim >= parentTy.getRank())
    return;

  auto *context = self.getBuilder().getContext();
  auto encoding = ttg::SliceEncodingAttr::get(
      context, dim,
      mlir::cast<ttg::DistributedEncodingTrait>(parentTy.getEncoding()));

  llvm::SmallVector<int64_t> shape(parentTy.getShape());
  shape.erase(shape.begin() + dim);
  auto elemTy = parentTy.getElementType();

  auto tensorType = mlir::RankedTensorType::get(shape, elemTy, encoding);
  auto nullVal = self.getBuilder().create<mlir::arith::ConstantOp>(
      self.getLastLoc(),
      mlir::DenseElementsAttr::get(mlir::RankedTensorType::get(shape, elemTy),
                                   self.getBuilder().getZeroAttr(elemTy)));
  operands[0] = self.create<tlx::RequireLayoutOp>(tensorType, nullVal);
}

/// utlx_require_tensor_memory_layout(result_slot, src, blockM, blockN,
///                                     colStride, CTASplitM, CTASplitN)
void utlx::createRequireTensorMemoryLayout(TritonOpBuilder &self,
                                           std::vector<mlir::Value> &operands) {
  if (operands.size() < 7)
    return;

  mlir::Value src = operands[1];
  auto blockMVal = extractConstInt(operands[2]);
  auto blockNVal = extractConstInt(operands[3]);
  auto colStrideVal = extractConstInt(operands[4]);
  // CTASplitM, CTASplitN are unused for now (always 1-CTA)
  if (!blockMVal || !blockNVal || !colStrideVal)
    return;

  auto *context = self.getBuilder().getContext();
  auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(context, 2);
  auto encoding = ttng::TensorMemoryEncodingAttr::get(
      context, static_cast<unsigned>(*blockMVal),
      static_cast<unsigned>(*blockNVal), static_cast<unsigned>(*colStrideVal),
      cgaLayout, /*twoCTAs=*/false);

  auto srcType = mlir::dyn_cast<ttg::MemDescType>(src.getType());
  if (!srcType)
    return;

  auto newType = ttg::MemDescType::get(
      srcType.getShape(), srcType.getElementType(), encoding,
      srcType.getMemorySpace(), srcType.getMutableMemory(),
      srcType.getAllocShape());
  operands[0] = self.create<tlx::RequireLayoutOp>(newType, src);
}

/// utlx_require_tensor_memory_scales_layout(result_slot, src)
void utlx::createRequireTensorMemoryScalesLayout(
    TritonOpBuilder &self, std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;

  mlir::Value src = operands[1];
  auto *context = self.getBuilder().getContext();
  auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(context, 2);
  auto encoding = ttng::TensorMemoryScalesEncodingAttr::get(context, cgaLayout);

  auto srcType = mlir::dyn_cast<ttg::MemDescType>(src.getType());
  if (!srcType)
    return;

  auto newType = ttg::MemDescType::get(
      srcType.getShape(), srcType.getElementType(), encoding,
      srcType.getMemorySpace(), srcType.getMutableMemory(),
      srcType.getAllocShape());
  operands[0] = self.create<tlx::RequireLayoutOp>(newType, src);
}

// ---------------------------------------------------------------------------
// Thread/cluster ops
// ---------------------------------------------------------------------------

/// utlx_cluster_cta_rank() -> i32
void utlx::createClusterCtaRank(TritonOpBuilder &self,
                                std::vector<mlir::Value> &operands) {
  auto i32Ty = self.getBuilder().getI32Type();
  // ClusterCTAIdOp is registered as "nvg.cluster_id"
  auto *op = createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                             "nvg.cluster_id", {i32Ty}, {});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

// ---------------------------------------------------------------------------
// Memory ops
// ---------------------------------------------------------------------------

// Triton main gives AsyncCopyGlobalToLocalOp a cachePolicy attr and isVolatile
// flag; release/3.8 instead has cache/evict enums with defaults. The int
// overload is preferred and drops out via SFINAE when the main signature is
// missing.
template <typename OpT>
static auto createAsyncCopyGlobalToLocal(int, mlir::OpBuilder &builder,
                                         mlir::Location loc, mlir::Type token,
                                         mlir::Value src, mlir::Value result,
                                         mlir::Value mask, mlir::Value other)
    -> decltype(OpT::create(builder, loc, token, src, result, mask, other,
                            mlir::Attribute(), false)) {
  return OpT::create(builder, loc, token, src, result, mask, other,
                     /*cachePolicy=*/mlir::Attribute(), /*isVolatile=*/false);
}

template <typename OpT>
static OpT createAsyncCopyGlobalToLocal(long, mlir::OpBuilder &builder,
                                        mlir::Location loc, mlir::Type token,
                                        mlir::Value src, mlir::Value result,
                                        mlir::Value mask, mlir::Value other) {
  return OpT::create(builder, loc, token, src, result, mask, other);
}

/// utlx_async_load(result_slot, src, result_memdesc, [mask, other,]
/// useBulk_flag,
///                  [bulk_size, barrier])
/// useBulk_flag is always present; if useBulk=1, bulk_size and barrier follow.
/// For non-bulk loads, mask and other may be present before the flag.
void utlx::createAsyncLoad(TritonOpBuilder &self,
                           std::vector<mlir::Value> &operands) {
  if (operands.size() < 4)
    return;

  mlir::Value src = operands[1];
  mlir::Value result = operands[2];

  auto useBulkVal = extractConstInt(operands.back());
  if (!useBulkVal)
    return;
  bool useBulk = *useBulkVal != 0;

  // Optional mask/other sit between `result` and the trailing useBulk flag.
  // (Bulk carries bulk_size/barrier there instead, which this op has no slots
  // for, so they are ignored as before.)
  mlir::Value mask, other;
  if (!useBulk) {
    if (operands.size() > 4)
      mask = operands[3];
    if (operands.size() > 5)
      other = operands[4];
  }

  // Use the typed builder: the generic OperationState path does not populate
  // operandSegmentSizes, so the op fails to verify with
  // "operand count (N) does not match the total size (0) specified in
  // attribute 'operandSegmentSizes'".
  auto token = self.getBuilder().getType<ttg::AsyncTokenType>();
  auto op = createAsyncCopyGlobalToLocal<ttg::AsyncCopyGlobalToLocalOp>(
      0, self.getBuilder(), self.getLastLoc(), token, src, result, mask, other);
  // NB: op->getResult(0), not op.getResult(). This op has an *operand* named
  // `result` (the destination memdesc), so the generated getResult() accessor
  // returns that operand and shadows Operation::getResult() -- which silently
  // handed the memdesc back to async_load's caller instead of the token.
  operands[0] = op->getResult(0);
}

/// utlx_global_scratch_alloc(result_slot, nbytes, alignment) -> ptr
void utlx::createGlobalScratchAlloc(TritonOpBuilder &self,
                                    std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;

  auto nbytesVal = extractConstInt(operands[1]);
  auto alignmentVal = extractConstInt(operands[2]);
  if (!nbytesVal || !alignmentVal)
    return;

  auto *context = self.getBuilder().getContext();
  // Address space 1 == global. Triton main replaced the plain-int overload of
  // PointerType::get with the PtrAddrSpace enum, while release/3.8 still takes
  // an int (UTLX_TRITON_INT_ADDR_SPACE is set by CMake in that case).
#ifdef UTLX_TRITON_INT_ADDR_SPACE
  auto ptrType = mlir::triton::PointerType::get(self.getBuilder().getI8Type(),
                                                /*addressSpace=*/1);
#else
  auto ptrType = mlir::triton::PointerType::get(
      self.getBuilder().getI8Type(), mlir::triton::PtrAddrSpace::Global);
#endif

  auto nbytesAttr =
      self.getBuilder().getI32IntegerAttr(static_cast<int32_t>(*nbytesVal));
  auto alignmentAttr =
      self.getBuilder().getI32IntegerAttr(static_cast<int32_t>(*alignmentVal));

  auto *op = createRuntimeOp(
      self.getBuilder(), self.getLastLoc(), "ttg.global_scratch_alloc",
      {ptrType}, {},
      {self.getBuilder().getNamedAttr("nbytes", nbytesAttr),
       self.getBuilder().getNamedAttr("alignment", alignmentAttr)});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_make_amd_mfma_layout(result_slot, version, instrShapeM, instrShapeN,
///                           instrShapeK, isTransposed, warpsPerCTA0,
///                           warpsPerCTA1)
///
/// Builds an AMDMfmaEncodingAttr and returns a value whose RankedTensorType
/// carries it. The carrier's own shape and element type are immaterial --
/// consumers (utlx_require_with_layout_carrier,
/// utlx_require_dot_operand_layout) read only the encoding off this type and
/// re-apply it to their own operand's shape. This mirrors
/// createMakeDummyRegisterLayout; a carrier value is used rather than an
/// attribute because plugin ops can only pass mlir::Values.
void utlx::createMakeAmdMfmaLayout(TritonOpBuilder &self,
                                   std::vector<mlir::Value> &operands) {
  // version, instrShape[3], transposed, then one warpsPerCTA entry per dim
  // (2 for a matrix, 3 with a leading batch dim).
  if (operands.size() < 8 || operands.size() > 9)
    return;

  llvm::SmallVector<unsigned, 8> args;
  for (size_t i = 1; i < operands.size(); ++i) {
    auto v = extractConstInt(operands[i]);
    if (!v)
      return;
    args.push_back(static_cast<unsigned>(*v));
  }

  unsigned version = args[0];
  llvm::SmallVector<unsigned, 3> instrShape = {args[1], args[2], args[3]};
  bool isTransposed = args[4] != 0;
  llvm::SmallVector<unsigned, 3> warpsPerCTA(args.begin() + 5, args.end());
  unsigned rank = warpsPerCTA.size();

  auto *context = self.getBuilder().getContext();
  auto CGALayout = ttg::CGAEncodingAttr::get1CTALayout(context, rank);
  auto encoding = ttg::AMDMfmaEncodingAttr::get(
      context, version, warpsPerCTA, instrShape, isTransposed, CGALayout);

  // Nominal carrier shape: one full MFMA tile per warp across the CTA (one
  // batch entry per warp on a leading batch dim). Only the encoding is ever
  // read back off this type.
  llvm::SmallVector<int64_t, 3> shape;
  if (rank == 3)
    shape.push_back(warpsPerCTA[0]);
  shape.push_back(static_cast<int64_t>(instrShape[0] * warpsPerCTA[rank - 2]));
  shape.push_back(static_cast<int64_t>(instrShape[1] * warpsPerCTA[rank - 1]));
  auto elemTy = self.getBuilder().getF32Type();

  auto tensorType = mlir::RankedTensorType::get(shape, elemTy, encoding);
  auto nullVal = self.getBuilder().create<mlir::arith::ConstantOp>(
      self.getLastLoc(),
      mlir::DenseElementsAttr::get(mlir::RankedTensorType::get(shape, elemTy),
                                   self.getBuilder().getZeroAttr(elemTy)));
  operands[0] = self.create<tlx::RequireLayoutOp>(tensorType, nullVal);
}

/// utlx_make_dummy_register_layout(result_slot, shape..., type_carrier,
/// tmemCompatible) Creates a DummyRegisterLayoutAttr and returns it as a
/// RequireLayoutOp result. NOTE: This returns an attribute-carrying value, not
/// a real layout transform. It's used only to create a type carrier for
/// create_tmem_load/create_tmem_store.
void utlx::createMakeDummyRegisterLayout(TritonOpBuilder &self,
                                         std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;

  // Last operand is tmemCompatible flag, second-to-last is type carrier
  auto tmemVal = extractConstInt(operands.back());
  if (!tmemVal)
    return;
  bool tmemCompatible = *tmemVal != 0;

  mlir::Type elementType = operands[operands.size() - 2].getType();

  llvm::SmallVector<int64_t> shape;
  for (size_t i = 1; i < operands.size() - 2; ++i) {
    auto v = extractConstInt(operands[i]);
    if (!v)
      return;
    shape.push_back(*v);
  }

  auto *context = self.getBuilder().getContext();
  auto encoding = tlx::DummyRegisterLayoutAttr::get(context, shape, elementType,
                                                    tmemCompatible);

  // Return a Value that carries the encoding as a RankedTensorType
  auto tensorType = mlir::RankedTensorType::get(shape, elementType, encoding);
  // Create an arith.constant as a type carrier - the value doesn't matter,
  // only the type matters for create_tmem_load/create_tmem_store
  auto nullVal = self.getBuilder().create<mlir::arith::ConstantOp>(
      self.getLastLoc(), mlir::DenseElementsAttr::get(
                             mlir::RankedTensorType::get(shape, elementType),
                             self.getBuilder().getZeroAttr(elementType)));
  // Wrap in RequireLayoutOp to attach the encoding
  operands[0] = self.create<tlx::RequireLayoutOp>(tensorType, nullVal);
}

/// utlx_require_with_layout_carrier(result_slot, src, layout_carrier, [pin])
/// Applies the layout encoding from layout_carrier's type to src via
/// RequireLayoutOp. A nonzero `pin` marks a register layout `utlx.pinned`
/// (see utlx-record-pinned-layouts).
void utlx::createRequireWithLayoutCarrier(TritonOpBuilder &self,
                                          std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;

  mlir::Value src = operands[1];
  mlir::Value layoutCarrier = operands[2];

  // Extract encoding from the carrier's type
  mlir::Attribute encoding;
  if (auto tensorTy =
          mlir::dyn_cast<mlir::RankedTensorType>(layoutCarrier.getType()))
    encoding = tensorTy.getEncoding();
  else if (auto memTy =
               mlir::dyn_cast<ttg::MemDescType>(layoutCarrier.getType()))
    encoding = memTy.getEncoding();

  if (!encoding) {
    operands[0] = src;
    return;
  }

  // Apply encoding to src
  if (auto tensorTy = mlir::dyn_cast<mlir::RankedTensorType>(src.getType())) {
    auto newType = mlir::RankedTensorType::get(
        tensorTy.getShape(), tensorTy.getElementType(), encoding);
    auto require = self.create<tlx::RequireLayoutOp>(newType, src);
    if (operands.size() > 3)
      if (auto pin = extractConstInt(operands[3]); pin && *pin)
        require->setAttr("utlx.pinned", self.getBuilder().getUnitAttr());
    operands[0] = require;
  } else if (auto memTy = mlir::dyn_cast<ttg::MemDescType>(src.getType())) {
    auto newType =
        ttg::MemDescType::get(memTy.getShape(), memTy.getElementType(),
                              encoding, memTy.getMemorySpace(),
                              memTy.getMutableMemory(), memTy.getAllocShape());
    operands[0] = self.create<tlx::RequireLayoutOp>(newType, src);
  } else {
    operands[0] = src;
  }
}

/// utlx_alloc_clc_responses(result_slot, numResponses) -> MemDesc
/// Allocates a shared memory buffer for CLC responses (128-bit entries).
void utlx::createAllocClcResponses(TritonOpBuilder &self,
                                   std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;

  auto numResponsesVal = extractConstInt(operands[1]);
  if (!numResponsesVal)
    return;
  int64_t numResponses = *numResponsesVal;

  auto *context = self.getBuilder().getContext();
  auto memorySpace = ttg::SharedMemorySpaceAttr::get(context);
  // CLC responses are 128-bit (i128) entries
  auto i128Type = self.getBuilder().getIntegerType(128, /*signed=*/false);

  auto cgaLayout = ttg::CGAEncodingAttr::get1CTALayout(context, 1);
  auto encoding =
      ttg::SwizzledSharedEncodingAttr::get(context, 1, 1, 1, {0}, cgaLayout);

  auto memDescType = ttg::MemDescType::get({numResponses}, i128Type, encoding,
                                           memorySpace, /*mutableMemory=*/true);

  operands[0] = self.create<ttg::LocalAllocOp>(memDescType);
}

/// utlx_clc_query(result_slot, clcResAlloc) -> i32
/// Queries CLC response and offsets by cluster CTA rank.
void utlx::createClcQuery(TritonOpBuilder &self,
                          std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;

  auto &builder = self.getBuilder();
  auto loc = self.getLastLoc();
  auto i32Ty = builder.getI32Type();

  // First query the cancel status
  auto *queryOp = createRuntimeOp(builder, loc, "ttng.clc_query_cancel",
                                  {i32Ty}, {operands[1]});
  if (!queryOp || queryOp->getNumResults() == 0)
    return;

  mlir::Value tileId = queryOp->getResult(0);

  // Get cluster CTA rank
  auto *rankOp = createRuntimeOp(builder, loc, "nvg.cluster_id", {i32Ty}, {});
  if (!rankOp || rankOp->getNumResults() == 0) {
    operands[0] = tileId;
    return;
  }

  mlir::Value ctaRank = rankOp->getResult(0);

  // tileId == -1 ? tileId : tileId + ctaRank
  mlir::Value negOne = mlir::arith::ConstantIntOp::create(builder, loc, -1, 32);
  mlir::Value isNegOne = mlir::arith::CmpIOp::create(
      builder, loc, mlir::arith::CmpIPredicate::eq, tileId, negOne);
  mlir::Value offset =
      mlir::arith::AddIOp::create(builder, loc, tileId, ctaRank);
  mlir::Value result =
      mlir::arith::SelectOp::create(builder, loc, isNegOne, tileId, offset);

  operands[0] = result;
}

// ---------------------------------------------------------------------------

/// utlx_thread_id(axis_constant) -> i32
void utlx::createThreadId(TritonOpBuilder &self,
                          std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;

  auto axisVal = extractConstInt(operands[1]);
  if (!axisVal)
    return;
  unsigned axis = static_cast<unsigned>(*axisVal);

  static constexpr mlir::gpu::Dimension dims[] = {mlir::gpu::Dimension::x,
                                                  mlir::gpu::Dimension::y,
                                                  mlir::gpu::Dimension::z};
  if (axis > 2)
    return;

  auto &builder = self.getBuilder();
  auto loc = self.getLastLoc();
  auto indexType = builder.getIndexType();
  auto threadId =
      mlir::gpu::ThreadIdOp::create(builder, loc, indexType, dims[axis]);
  auto i32Val = mlir::arith::IndexCastOp::create(
      builder, loc, builder.getI32Type(), threadId);
  operands[0] = i32Val;
}

// ---------------------------------------------------------------------------
// Modified ops
// ---------------------------------------------------------------------------

/// utlx_make_tensor_desc_with_desc_ptr(result_slot, base, shape..., strides...,
///                                      descPtr, rank_constant)
/// The last operand is a constant encoding the rank (number of shape dims).
/// shape dims come first, then stride dims, then optional descPtr.
void utlx::createMakeTensorDescWithDescPtr(TritonOpBuilder &self,
                                           std::vector<mlir::Value> &operands) {
  if (operands.size() < 4)
    return;
  auto &builder = self.getBuilder();
  auto loc = self.getLastLoc();

  // operands layout:
  //   [0] = result slot (type carries TT_TensorDescType)
  //   [1] = base (ptr)
  //   [2..2+rank-1] = shape dims (i32)
  //   [2+rank..2+2*rank-1] = stride dims (i64)
  //   [2+2*rank] = descPtr (optional, ptr) or rank_constant
  //   last = rank_constant (i32)

  // Extract rank from last operand
  auto rankVal = operands.back();
  int64_t rank = 0;
  if (auto constOp = mlir::dyn_cast_or_null<mlir::arith::ConstantIntOp>(
          rankVal.getDefiningOp())) {
    rank = constOp.value();
  } else {
    llvm::errs() << "utlx_make_tensor_desc_with_desc_ptr: "
                    "last operand must be rank constant\n";
    return;
  }

  if (static_cast<int64_t>(operands.size()) < 2 + 2 * rank + 1)
    return;

  mlir::Value base = operands[1];
  llvm::SmallVector<mlir::Value> allOperands = {base};

  // Shape dims
  for (int64_t i = 0; i < rank; ++i)
    allOperands.push_back(operands[2 + i]);
  // Stride dims
  for (int64_t i = 0; i < rank; ++i)
    allOperands.push_back(operands[2 + rank + i]);

  // Check if there's a descPtr (operands.size() == 2 + 2*rank + 1 + 1)
  bool hasDescPtr = static_cast<int64_t>(operands.size()) > 2 + 2 * rank + 1;
  if (hasDescPtr)
    allOperands.push_back(operands[2 + 2 * rank]);

  mlir::Type resultType = operands[0].getType();

  auto *op = createRuntimeOp(builder, loc, "tt.make_tensor_desc", {resultType},
                             allOperands);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_local_slice(result_slot, src, offset0..offsetN-1, shape0..shapeN-1)
///
/// Upstream's create_memdesc_subslice binding takes (result_type, src, offsets)
/// and there is no way to build a MemDescType from Python on upstream Triton,
/// so compute the result type here and emit the op directly.
void utlx::createLocalSlice(TritonOpBuilder &self,
                            std::vector<mlir::Value> &operands) {
  if (operands.size() < 4)
    return;

  mlir::Value src = operands[1];
  auto srcTy = mlir::dyn_cast<ttg::MemDescType>(src.getType());
  if (!srcTy)
    return;

  size_t rank = srcTy.getRank();
  if (operands.size() != 2 + 2 * rank)
    return;

  llvm::SmallVector<int32_t> offsets;
  llvm::SmallVector<int64_t> shape;
  for (size_t i = 0; i < rank; ++i) {
    auto off = extractConstInt(operands[2 + i]);
    auto dim = extractConstInt(operands[2 + rank + i]);
    if (!off || !dim)
      return;
    offsets.push_back(static_cast<int32_t>(*off));
    shape.push_back(*dim);
  }

  auto newType = ttg::MemDescType::get(
      shape, srcTy.getElementType(), srcTy.getEncoding(),
      srcTy.getMemorySpace(), srcTy.getMutableMemory(), srcTy.getAllocShape());
  operands[0] = self.create<ttg::MemDescSubsliceOp>(newType, src,
                                                    llvm::ArrayRef(offsets));
}

// ---------------------------------------------------------------------------
// utlx_reconcile_region_types
// ---------------------------------------------------------------------------
// require_layout gives a value an encoded tensor type while frontend code
// generation is still in progress. A variable that is plain on one control
// flow edge and encoded on another, e.g. an accumulator initialised with
// tl.zeros and reassigned from a require_layout'd value inside a loop, then
// yields a type that differs from the scf.for iter arg or the scf.if result
// in encoding alone. Fork TLX's frontend tolerates this; upstream's emits IR
// that fails verification. The same happens at tt.call and tt.return, whose
// signatures are built from the frontend types, which do not track encodings
// picked up from operands (tl.dot with an encoded acc, arithmetic on one).
// Once the function is finalised, this walks it and casts each such operand to
// the expected type: release_layout when the expected type is plain,
// require_layout when it is encoded.

static mlir::Value castEncoding(mlir::OpBuilder &b, mlir::Value v,
                                mlir::Type expected) {
  auto srcTy = mlir::dyn_cast<mlir::RankedTensorType>(v.getType());
  auto dstTy = mlir::dyn_cast<mlir::RankedTensorType>(expected);
  if (!srcTy || !dstTy || srcTy == dstTy ||
      srcTy.getShape() != dstTy.getShape() ||
      srcTy.getElementType() != dstTy.getElementType())
    return {};
  if (!dstTy.getEncoding())
    return tlx::ReleaseLayoutOp::create(b, v.getLoc(), dstTy, v);
  return tlx::RequireLayoutOp::create(b, v.getLoc(), dstTy, v);
}

static void reconcileOperands(mlir::Operation *terminator,
                              mlir::TypeRange expected) {
  mlir::OpBuilder b(terminator);
  unsigned first = terminator->getNumOperands() - expected.size();
  for (auto [i, type] : llvm::enumerate(expected)) {
    mlir::OpOperand &operand = terminator->getOpOperand(first + i);
    if (mlir::Value cast = castEncoding(b, operand.get(), type))
      operand.set(cast);
  }
}

// ---------------------------------------------------------------------------
// AMD TDM ops (CDNA5 Tensor Data Mover)
// ---------------------------------------------------------------------------
//
// Portable wrappers for the amdg.* data-movement ops that upstream Triton's
// Gluon frontend exposes as triton.experimental.gluon.language.amd.cdna5.tdm
// (python/src/gluon_ir.cc in triton-lang/triton). They follow the same
// convention as the other runtime ops in this file (see createRuntimeOp and,
// as the closest template, createAsyncTMAPrefetch / createReadBarrierPhase):
// the MLIR op is created by registered name, so this file needs no AMD
// dialect headers and the plugin still builds and loads on a Triton without
// the ops; a missing op emits the usual "is not registered" error and leaves
// the result slot null for _compat.checked_handle to report from Python.
//
// Plugin ops only take mlir::Values, so the ops' attributes travel as
// trailing i32 constants (the createFence encoding):
//   cache:  -1 omit (fused/load/store only; the op default is NONE)
//           0 none, 1 .ca, 2 .cg, 3 .wb, 4 .cs, 5 .wt, 6 .cv
//   scope:  -1 omit, 0 cta, 1 gpu, 2 sys
//   policy: -1 omit, 0 regular, 1 none, 2 high, 3 last_use
//           (the temporal hint of #amdg.cache_policy_gfx12<...>; that attr
//           belongs to the AMD dialect, so it is parsed from its assembly
//           form and silently omitted if the dialect is not loaded)
// An optional mbarrier operand is present only when the caller passes one;
// the wrappers tell from the operand count, as createAsyncLoad does for its
// optional mask/other.

static void addTDMCacheAttr(mlir::OpBuilder &builder, int64_t code,
                            llvm::SmallVector<mlir::NamedAttribute> &attrs) {
  if (code < 0)
    return;
  using mlir::triton::CacheModifier;
  CacheModifier modifier = CacheModifier::NONE;
  switch (code) {
  case 0:
    modifier = CacheModifier::NONE;
    break;
  case 1:
    modifier = CacheModifier::CA;
    break;
  case 2:
    modifier = CacheModifier::CG;
    break;
  case 3:
    modifier = CacheModifier::WB;
    break;
  case 4:
    modifier = CacheModifier::CS;
    break;
  case 5:
    modifier = CacheModifier::WT;
    break;
  case 6:
    modifier = CacheModifier::CV;
    break;
  default:
    return;
  }
  attrs.push_back(builder.getNamedAttr(
      "cache",
      mlir::triton::CacheModifierAttr::get(builder.getContext(), modifier)));
}

static void addTDMScopeAttr(mlir::OpBuilder &builder, int64_t code,
                            llvm::SmallVector<mlir::NamedAttribute> &attrs) {
  if (code < 0)
    return;
  using mlir::triton::MemSyncScope;
  MemSyncScope scope = MemSyncScope::GPU;
  switch (code) {
  case 0:
    scope = MemSyncScope::CTA;
    break;
  case 1:
    scope = MemSyncScope::GPU;
    break;
  case 2:
    scope = MemSyncScope::SYSTEM;
    break;
  default:
    return;
  }
  attrs.push_back(builder.getNamedAttr(
      "scope",
      mlir::triton::MemSyncScopeAttr::get(builder.getContext(), scope)));
}

static void
addTDMCachePolicyAttr(mlir::OpBuilder &builder, int64_t code,
                      llvm::SmallVector<mlir::NamedAttribute> &attrs) {
  if (code < 0)
    return;
  llvm::StringRef temporal;
  switch (code) {
  case 0:
    temporal = "regular";
    break;
  case 1:
    temporal = "none";
    break;
  case 2:
    temporal = "high";
    break;
  case 3:
    temporal = "last_use";
    break;
  default:
    return;
  }
  auto policy = mlir::parseAttribute(
      ("#amdg.cache_policy_gfx12<temporal = " + temporal + ">").str(),
      builder.getContext());
  if (policy)
    attrs.push_back(builder.getNamedAttr("cachePolicy", policy));
}

static mlir::Type tdmTokenType(mlir::OpBuilder &builder) {
  return builder.getType<ttg::AsyncTokenType>();
}

/// utlx_async_tdm_copy_global_to_local(result_slot, desc, dest, [barrier,]
///                                     cache, scope, policy, warp_used_hint)
/// warp_used_hint is -1 when all warps participate. Returns an async token.
void utlx::createAsyncTDMCopyGlobalToLocal(TritonOpBuilder &self,
                                           std::vector<mlir::Value> &operands) {
  if (operands.size() != 7 && operands.size() != 8)
    return;
  bool hasBarrier = operands.size() == 8;
  size_t tail = hasBarrier ? 4 : 3;
  auto cache = extractConstInt(operands[tail]);
  auto scope = extractConstInt(operands[tail + 1]);
  auto policy = extractConstInt(operands[tail + 2]);
  auto hint = extractConstInt(operands[tail + 3]);
  if (!cache || !scope || !policy || !hint)
    return;

  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::Value> args = {operands[1], operands[2]};
  if (hasBarrier)
    args.push_back(operands[3]);
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  addTDMCacheAttr(builder, *cache, attrs);
  addTDMScopeAttr(builder, *scope, attrs);
  addTDMCachePolicyAttr(builder, *policy, attrs);
  if (*hint >= 0)
    attrs.push_back(builder.getNamedAttr(
        "warp_used_hint",
        builder.getI32IntegerAttr(static_cast<int32_t>(*hint))));

  auto *op = createRuntimeOp(builder, self.getLastLoc(),
                             "amdg.async_tdm_copy_global_to_local",
                             {tdmTokenType(builder)}, args, attrs);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_async_tdm_fused_copy_global_to_local(result_slot, num_members,
///     desc..., dest..., warp_used_hint..., cache, scope, policy)
/// One fused load for 2-4 members; returns an async token.
void utlx::createAsyncTDMFusedCopyGlobalToLocal(
    TritonOpBuilder &self, std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  auto numVal = extractConstInt(operands[1]);
  if (!numVal || *numVal < 2 || *numVal > 4)
    return;
  size_t num = static_cast<size_t>(*numVal);
  if (operands.size() != 2 + 3 * num + 3)
    return;
  size_t tail = 2 + 3 * num;
  auto cache = extractConstInt(operands[tail]);
  auto scope = extractConstInt(operands[tail + 1]);
  auto policy = extractConstInt(operands[tail + 2]);
  if (!cache || !scope || !policy)
    return;

  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::Value> args;
  llvm::SmallVector<int32_t> hints;
  for (size_t i = 0; i < num; ++i)
    args.push_back(operands[2 + i]);
  for (size_t i = 0; i < num; ++i)
    args.push_back(operands[2 + num + i]);
  for (size_t i = 0; i < num; ++i) {
    auto hint = extractConstInt(operands[2 + 2 * num + i]);
    if (!hint || *hint < 0)
      return;
    hints.push_back(static_cast<int32_t>(*hint));
  }

  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(builder.getNamedAttr("warp_used_hints",
                                       builder.getDenseI32ArrayAttr(hints)));
  // SameVariadicOperandSize reads the group sizes from this attribute; the
  // generic creation path does not populate it (see createAsyncLoad).
  attrs.push_back(builder.getNamedAttr(
      "operandSegmentSizes",
      builder.getDenseI32ArrayAttr(
          {static_cast<int32_t>(num), static_cast<int32_t>(num)})));
  addTDMCacheAttr(builder, *cache, attrs);
  addTDMScopeAttr(builder, *scope, attrs);
  addTDMCachePolicyAttr(builder, *policy, attrs);

  auto *op = createRuntimeOp(builder, self.getLastLoc(),
                             "amdg.async_tdm_fused_copy_global_to_local",
                             {tdmTokenType(builder)}, args, attrs);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_async_tdm_copy_local_to_global(result_slot, desc, src, [barrier,]
///                                     cache, scope, policy)
/// Returns an async token.
void utlx::createAsyncTDMCopyLocalToGlobal(TritonOpBuilder &self,
                                           std::vector<mlir::Value> &operands) {
  if (operands.size() != 6 && operands.size() != 7)
    return;
  bool hasBarrier = operands.size() == 7;
  size_t tail = hasBarrier ? 4 : 3;
  auto cache = extractConstInt(operands[tail]);
  auto scope = extractConstInt(operands[tail + 1]);
  auto policy = extractConstInt(operands[tail + 2]);
  if (!cache || !scope || !policy)
    return;

  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::Value> args = {operands[1], operands[2]};
  if (hasBarrier)
    args.push_back(operands[3]);
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  addTDMCacheAttr(builder, *cache, attrs);
  addTDMScopeAttr(builder, *scope, attrs);
  addTDMCachePolicyAttr(builder, *policy, attrs);

  auto *op = createRuntimeOp(builder, self.getLastLoc(),
                             "amdg.async_tdm_copy_local_to_global",
                             {tdmTokenType(builder)}, args, attrs);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_async_tdm_gather(result_slot, desc, row_indices, dst, [barrier,]
///                       scope, policy)
/// Returns an async token.
void utlx::createAsyncTDMGather(TritonOpBuilder &self,
                                std::vector<mlir::Value> &operands) {
  if (operands.size() != 6 && operands.size() != 7)
    return;
  bool hasBarrier = operands.size() == 7;
  size_t tail = hasBarrier ? 5 : 4;
  auto scope = extractConstInt(operands[tail]);
  auto policy = extractConstInt(operands[tail + 1]);
  if (!scope || !policy)
    return;

  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::Value> args = {operands[1], operands[2], operands[3]};
  if (hasBarrier)
    args.push_back(operands[4]);
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  addTDMScopeAttr(builder, *scope, attrs);
  addTDMCachePolicyAttr(builder, *policy, attrs);

  auto *op =
      createRuntimeOp(builder, self.getLastLoc(), "amdg.async_tdm_gather",
                      {tdmTokenType(builder)}, args, attrs);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_async_tdm_scatter(result_slot, desc, row_indices, src, [barrier,]
///                        scope, policy)
/// Returns an async token.
void utlx::createAsyncTDMScatter(TritonOpBuilder &self,
                                 std::vector<mlir::Value> &operands) {
  if (operands.size() != 6 && operands.size() != 7)
    return;
  bool hasBarrier = operands.size() == 7;
  size_t tail = hasBarrier ? 5 : 4;
  auto scope = extractConstInt(operands[tail]);
  auto policy = extractConstInt(operands[tail + 1]);
  if (!scope || !policy)
    return;

  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::Value> args = {operands[1], operands[2], operands[3]};
  if (hasBarrier)
    args.push_back(operands[4]);
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  addTDMScopeAttr(builder, *scope, attrs);
  addTDMCachePolicyAttr(builder, *policy, attrs);

  auto *op =
      createRuntimeOp(builder, self.getLastLoc(), "amdg.async_tdm_scatter",
                      {tdmTokenType(builder)}, args, attrs);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_tdm_prefetch(result_slot, desc, offset..., pred, speculative)
/// Prefetch the descriptor's tile from global memory into L2. Void.
void utlx::createTDMPrefetch(TritonOpBuilder &self,
                             std::vector<mlir::Value> &operands) {
  if (operands.size() < 4)
    return;
  auto speculative = extractConstInt(operands.back());
  if (!speculative)
    return;

  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::Value> args = {operands[1]};
  for (size_t i = 2; i < operands.size() - 1; ++i)
    args.push_back(operands[i]);
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(builder.getNamedAttr("speculative",
                                       builder.getBoolAttr(*speculative != 0)));

  createRuntimeOp(builder, self.getLastLoc(), "amdg.tdm_prefetch", {}, args,
                  attrs);
}

/// utlx_async_tdm_wait(result_slot, num_outstanding, token...)
/// Returns the wait's async token.
void utlx::createAsyncTDMWait(TritonOpBuilder &self,
                              std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  auto numVal = extractConstInt(operands[1]);
  if (!numVal || *numVal < 0)
    return;

  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::Value> args(operands.begin() + 2, operands.end());
  llvm::SmallVector<mlir::NamedAttribute> attrs;
  attrs.push_back(builder.getNamedAttr(
      "num", builder.getI32IntegerAttr(static_cast<int32_t>(*numVal))));

  auto *op = createRuntimeOp(builder, self.getLastLoc(), "amdg.async_tdm_wait",
                             {tdmTokenType(builder)}, args, attrs);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

/// utlx_update_tensor_descriptor(result_slot, desc, num_add_offsets,
///     add_offset..., num_set_bounds, set_bound..., has_pred, [pred,]
///     clamp_bounds)
/// Returns the updated descriptor (same type as desc).
void utlx::createUpdateTensorDescriptor(TritonOpBuilder &self,
                                        std::vector<mlir::Value> &operands) {
  if (operands.size() < 6)
    return;
  auto numAddVal = extractConstInt(operands[2]);
  if (!numAddVal || *numAddVal < 0)
    return;
  size_t numAdd = static_cast<size_t>(*numAddVal);
  if (operands.size() < 3 + numAdd + 3)
    return;
  auto numSetVal = extractConstInt(operands[3 + numAdd]);
  if (!numSetVal || *numSetVal < 0)
    return;
  size_t numSet = static_cast<size_t>(*numSetVal);
  size_t hasPredIdx = 3 + numAdd + 1 + numSet;
  if (operands.size() < hasPredIdx + 2)
    return;
  auto hasPredVal = extractConstInt(operands[hasPredIdx]);
  if (!hasPredVal)
    return;
  bool hasPred = *hasPredVal != 0;
  size_t clampIdx = hasPredIdx + 1 + (hasPred ? 1 : 0);
  if (operands.size() != clampIdx + 1)
    return;
  auto clampVal = extractConstInt(operands[clampIdx]);
  if (!clampVal)
    return;

  auto &builder = self.getBuilder();
  llvm::SmallVector<mlir::Value> args = {operands[1]};
  for (size_t i = 0; i < numAdd; ++i)
    args.push_back(operands[3 + i]);
  for (size_t i = 0; i < numSet; ++i)
    args.push_back(operands[3 + numAdd + 1 + i]);
  if (hasPred)
    args.push_back(operands[hasPredIdx + 1]);

  llvm::SmallVector<mlir::NamedAttribute> attrs;
  // AttrSizedOperandSegments: (desc, add_offsets, set_bounds, pred). The
  // generic creation path does not populate it (see createAsyncLoad).
  attrs.push_back(builder.getNamedAttr(
      "operandSegmentSizes",
      builder.getDenseI32ArrayAttr({1, static_cast<int32_t>(numAdd),
                                    static_cast<int32_t>(numSet),
                                    hasPred ? 1 : 0})));
  if (*clampVal != 0)
    attrs.push_back(
        builder.getNamedAttr("clamp_bounds", builder.getUnitAttr()));

  auto *op = createRuntimeOp(builder, self.getLastLoc(),
                             "amdg.update_tensor_descriptor",
                             {operands[1].getType()}, args, attrs);
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}

void utlx::createReconcileRegionTypes(TritonOpBuilder &self,
                                      std::vector<mlir::Value> &operands) {
  mlir::Block *block = self.getBuilder().getInsertionBlock();
  mlir::Operation *fn = block ? block->getParentOp() : nullptr;
  if (fn && !mlir::isa<mlir::triton::FuncOp>(fn))
    fn = fn->getParentOfType<mlir::triton::FuncOp>();
  if (!fn)
    return;
  auto funcOp = mlir::cast<mlir::triton::FuncOp>(fn);
  // The frontend rebuilds the signature from its own argument types once the
  // returns are known, dropping a descriptor layout that
  // utlx_match_tensor_desc_layout gave an entry block argument. The block
  // argument is what the body was built against; follow it.
  mlir::TypeRange argTypes = funcOp.front().getArgumentTypes();
  if (argTypes != funcOp.getFunctionType().getInputs())
    funcOp.setFunctionType(mlir::FunctionType::get(
        funcOp.getContext(), argTypes, funcOp.getResultTypes()));
  mlir::FunctionType fnType = funcOp.getFunctionType();
  fn->walk([&](mlir::Operation *op) {
    mlir::Operation *parent = op->getParentOp();
    if (auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(op)) {
      if (auto forOp = mlir::dyn_cast<mlir::scf::ForOp>(parent))
        reconcileOperands(
            yield, mlir::ValueRange(forOp.getRegionIterArgs()).getTypes());
      else if (auto whileOp = mlir::dyn_cast<mlir::scf::WhileOp>(parent))
        reconcileOperands(
            yield, mlir::ValueRange(whileOp.getBeforeArguments()).getTypes());
      else if (mlir::isa<mlir::scf::IfOp, mlir::scf::ExecuteRegionOp>(parent))
        reconcileOperands(yield, parent->getResultTypes());
    } else if (auto cond = mlir::dyn_cast<mlir::scf::ConditionOp>(op)) {
      // getArgs() excludes the condition, which reconcileOperands skips.
      auto whileOp = mlir::cast<mlir::scf::WhileOp>(parent);
      reconcileOperands(
          cond, mlir::ValueRange(whileOp.getAfterArguments()).getTypes());
    } else if (auto ret = mlir::dyn_cast<mlir::triton::ReturnOp>(op)) {
      reconcileOperands(ret, fnType.getResults());
    } else if (auto call = mlir::dyn_cast<mlir::triton::CallOp>(op)) {
      // Callees are generated, and finalised, before their first call.
      if (auto callee =
              mlir::SymbolTable::lookupNearestSymbolFrom<mlir::triton::FuncOp>(
                  call, call.getCalleeAttr()))
        reconcileOperands(call, callee.getFunctionType().getInputs());
    }
  });
}

// ---------------------------------------------------------------------------
// AMD wave-level control and scheduling hints
// ---------------------------------------------------------------------------

/// utlx_rematerialized_range(placement, start, end, identity) -> tensor<i32>.
void utlx::createRematerializedRange(TritonOpBuilder &self,
                                     std::vector<mlir::Value> &operands) {
  if (operands.size() != 5)
    return;
  auto start = extractConstInt(operands[2]);
  auto end = extractConstInt(operands[3]);
  auto identity = extractConstInt(operands[4]);
  if (!start || !end || !identity || *end <= *start)
    return;
  auto &builder = self.getBuilder();
  auto type =
      mlir::RankedTensorType::get({*end - *start}, builder.getI32Type());
  operands[0] = self.create<tlx::RematerializedRangeOp>(
      type, operands[1], builder.getI32IntegerAttr(*start),
      builder.getI32IntegerAttr(*end), builder.getI32IntegerAttr(*identity));
}

/// utlx_wave_vote(pred, kind) -> i1: tlx.wave_vote; kind 0 = any, 1 = all.
/// Lowered after TritonGPU-to-LLVM conversion by utlx_lower_wave_vote.
void utlx::createWaveVote(TritonOpBuilder &self,
                          std::vector<mlir::Value> &operands) {
  if (operands.size() < 3)
    return;
  auto kind = extractConstInt(operands[2]);
  if (!kind || (*kind != 0 && *kind != 1))
    return;
  auto &builder = self.getBuilder();
  operands[0] = self.create<tlx::WaveVoteOp>(
      builder.getI1Type(), operands[1],
      builder.getStringAttr(*kind == 0 ? "any" : "all"));
}

/// The rocdl SchedGroupMask attribute for an integer mask (LLVM AMDGPU
/// scheduling-class bits 0..11).
static mlir::Attribute schedGroupMask(mlir::MLIRContext *ctx, int64_t mask) {
  static const char *names[] = {"non_mem_non_sideeffect",
                                "valu",
                                "salu",
                                "mfma_wmma",
                                "all_vmem",
                                "vmem_read",
                                "vmem_write",
                                "all_ds",
                                "ds_read",
                                "ds_write",
                                "transcendental",
                                "ldsdma"};
  std::string text = "#rocdl<sched_group_mask ";
  if (mask == 0) {
    text += "none";
  } else {
    bool first = true;
    for (int bit = 0; bit < 12; ++bit) {
      if (!(mask & (int64_t{1} << bit)))
        continue;
      if (!first)
        text += "|";
      text += names[bit];
      first = false;
    }
  }
  text += ">";
  return mlir::parseAttribute(text, ctx);
}

/// utlx_amd_sched_barrier(mask): rocdl.sched.barrier, fbtriton's
/// tlx.amd_sched_barrier. No instruction of a class outside `mask` is
/// scheduled across it (mask 0: none at all).
void utlx::createAMDSchedBarrier(TritonOpBuilder &self,
                                 std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  auto mask = extractConstInt(operands[1]);
  if (!mask)
    return;
  auto &builder = self.getBuilder();
  auto attr = schedGroupMask(builder.getContext(), *mask);
  if (!attr)
    return;
  createRuntimeOp(builder, self.getLastLoc(), "rocdl.sched.barrier", {}, {},
                  {builder.getNamedAttr("mask", attr)});
}

/// utlx_amd_sched_group_barrier(mask, size, sync_id):
/// rocdl.sched.group.barrier.
void utlx::createAMDSchedGroupBarrier(TritonOpBuilder &self,
                                      std::vector<mlir::Value> &operands) {
  if (operands.size() < 4)
    return;
  auto mask = extractConstInt(operands[1]);
  auto size = extractConstInt(operands[2]);
  auto syncId = extractConstInt(operands[3]);
  if (!mask || !size || !syncId)
    return;
  auto &builder = self.getBuilder();
  auto attr = schedGroupMask(builder.getContext(), *mask);
  if (!attr)
    return;
  createRuntimeOp(
      builder, self.getLastLoc(), "rocdl.sched.group.barrier", {}, {},
      {builder.getNamedAttr("mask", attr),
       builder.getNamedAttr("size", builder.getI32IntegerAttr(*size)),
       builder.getNamedAttr("groupId", builder.getI32IntegerAttr(*syncId))});
}

/// utlx_amd_iglp_opt(variant): rocdl.iglp.opt.
void utlx::createAMDIglpOpt(TritonOpBuilder &self,
                            std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  auto variant = extractConstInt(operands[1]);
  if (!variant)
    return;
  auto &builder = self.getBuilder();
  createRuntimeOp(
      builder, self.getLastLoc(), "rocdl.iglp.opt", {}, {},
      {builder.getNamedAttr("variant", builder.getI32IntegerAttr(*variant))});
}

/// utlx_amd_readfirstlane(value) -> value: rocdl.readfirstlane on a scalar
/// i32 / i64 / f32, fbtriton's amdg.assume_uniform. Makes a value the kernel
/// knows is wave-uniform (a page id loaded per lane, say) an SGPR value.
void utlx::createAMDReadFirstLane(TritonOpBuilder &self,
                                  std::vector<mlir::Value> &operands) {
  if (operands.size() < 2)
    return;
  mlir::Value value = operands[1];
  mlir::Type ty = value.getType();
  if (!ty.isInteger(32) && !ty.isInteger(64) && !ty.isF32())
    return;
  auto *op = createRuntimeOp(self.getBuilder(), self.getLastLoc(),
                             "rocdl.readfirstlane", {ty}, {value});
  if (op && op->getNumResults() > 0)
    operands[0] = op->getResult(0);
}
