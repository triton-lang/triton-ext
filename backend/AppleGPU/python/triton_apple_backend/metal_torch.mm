// metal_torch - Triton Apple backend Metal runtime. Links against the user's
// libtorch for getMTLBufferStorage() (zero-copy MPS tensor dispatch).
// Requires PyTorch 2.0+ with MPS. Compiled with -fobjc-arc -Wall -Wextra.

#include "metal_bridge_common.h"

#import <objc/runtime.h>

#include <mutex>

// getMTLBufferStorage mirrors PyTorch's ATen/native/mps/OperationUtils.h.
#include <ATen/Tensor.h>
#include <ATen/mps/MPSStream.h>
#include <c10/metal/error.h>
#include <torch/csrc/autograd/python_variable.h>

using namespace agpu::bridge;

// Throwing C++ or Obj-C exceptions out of libdispatch's C frame calls
// std::terminate. Capture inside the block and rethrow after dispatch_sync.
template <class Body>
static void dispatchSyncSafe(dispatch_queue_t q, Body &&body) {
  __block std::exception_ptr cppEx = nullptr;
  __block NSException *nsEx = nil;
  dispatch_sync(q, ^() {
    try {
      @try {
        body();
      } @catch (NSException *e) {
        nsEx = e;
      }
    } catch (...) {
      cppEx = std::current_exception();
    }
  });
  if (nsEx)
    @throw nsEx;
  if (cppEx)
    std::rethrow_exception(cppEx);
}

static inline id<MTLBuffer> getMTLBufferStorage(const at::TensorBase &t) {
  return (__bridge id<MTLBuffer>)t.storage().data();
}

// Use PyTorch's MPS device - same device that owns the tensor buffers.
static id<MTLDevice> get_device(void) {
  return at::mps::getCurrentMPSStream()->device();
}

// A kernel that reads through an address reaches buffers no argument binds,
// and Metal keeps those resident only when the encoder names them. Every
// buffer whose address was handed out is recorded here, weakly: the table
// keeps nothing alive and a freed buffer drops out. GIL held.
static NSHashTable *exposedBuffers(void) {
  static NSHashTable *table = [NSHashTable weakObjectsHashTable];
  return table;
}

#ifndef AGPU_TORCH_RECORDS_CB_ERRORS
// Torch counts a failed command buffer as finished and raises only what
// kernels write to its error buffer, so a failure is written there.
static void reportFailure(at::mps::MPSStream *stream) {
  static char watched;
  id<MTLCommandBuffer> segment = stream->commandBuffer().rootCommandBuffer;
  if (objc_getAssociatedObject(segment, &watched))
    return;
  objc_setAssociatedObject(segment, &watched, @YES,
                           OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  id<MTLBuffer> errors = stream->getErrorBuffer();
  [segment addCompletedHandler:^(id<MTLCommandBuffer> done) {
    @autoreleasepool {
      if (done.status != MTLCommandBufferStatusError)
        return;
      static std::mutex errMu;
      std::lock_guard<std::mutex> lock(errMu);
      auto *msgs = static_cast<c10::metal::ErrorMessages *>([errors contents]);
      if (__atomic_load_n(&msgs->count, __ATOMIC_ACQUIRE) == 0) {
        c10::metal::ErrorMessage &m = msgs->msg[0];
        snprintf(m.message, sizeof m.message, "Metal command buffer failed: %s",
                 cstr(done.error.localizedDescription));
        snprintf(m.file, sizeof m.file, "%s", __FILE_NAME__);
        snprintf(m.func, sizeof m.func, "%s", "reportFailure");
        m.line = __LINE__;
      }
      __atomic_fetch_add(&msgs->count, 1, __ATOMIC_RELEASE);
    }
  }];
}
#endif

// A torch that records failed command buffers raises them itself, and one
// that commits every few kernels only does so when asked.
static void afterDispatch(at::mps::MPSStream *stream) {
#ifndef AGPU_TORCH_RECORDS_CB_ERRORS
  reportFailure(stream);
#endif
#ifdef AGPU_TORCH_COMMITS_IF_NEEDED
  stream->commitIfNeeded();
#endif
}

// ── SharedBuffer - host-visible memory a kernel writes ───────────────────
// Its buffer view reads the memory as it is, without waiting for the GPU: for
// state that only ever moves one way, like an assert count.

typedef struct {
  PyObject_HEAD id<MTLBuffer> buf;
  Py_ssize_t nbytes;
} SharedBufferObject;

static void SharedBuffer_dealloc(SharedBufferObject *self) {
  self->buf = nil;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static int SharedBuffer_getbuffer(SharedBufferObject *self, Py_buffer *view,
                                  int flags) {
  return PyBuffer_FillInfo(view, (PyObject *)self, [self->buf contents],
                           self -> nbytes, 0, flags);
}

static PyBufferProcs SharedBuffer_as_buffer = {
    (getbufferproc)SharedBuffer_getbuffer,
    NULL,
};

static PyTypeObject SharedBufferType = {
    .ob_base = PyVarObject_HEAD_INIT(NULL, 0).tp_name =
        "metal_torch.SharedBuffer",
    .tp_basicsize = sizeof(SharedBufferObject),
    .tp_dealloc = (destructor)SharedBuffer_dealloc,
    .tp_as_buffer = &SharedBuffer_as_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
};

static PyObject *py_alloc_shared(PyObject *, PyObject *const *args,
                                 Py_ssize_t nargs) {
  if (nargs != 1) {
    PyErr_SetString(PyExc_TypeError, "alloc_shared() takes exactly 1 argument");
    return NULL;
  }
  Py_ssize_t nbytes = PyNumber_AsSsize_t(args[0], PyExc_OverflowError);
  if (nbytes == -1 && PyErr_Occurred())
    return NULL;
  if (nbytes <= 0) {
    PyErr_SetString(PyExc_ValueError, "nbytes must be positive");
    return NULL;
  }
  return guarded([&]() -> PyObject * {
    @autoreleasepool {
      id<MTLBuffer> buf =
          [get_device() newBufferWithLength:(NSUInteger)nbytes
                                    options:MTLResourceStorageModeShared];
      if (!buf) {
        PyErr_Format(PyExc_MemoryError, "Metal could not allocate %zd bytes",
                     nbytes);
        return NULL;
      }
      memset([buf contents], 0, (size_t)nbytes);
      auto *obj =
          (SharedBufferObject *)SharedBufferType.tp_alloc(&SharedBufferType, 0);
      if (!obj)
        return NULL;
      obj->buf = buf;
      obj->nbytes = nbytes;
      return (PyObject *)obj;
    }
  });
}

// ── MetalKernel - callable PSO wrapper ───────────────────────────────────

typedef struct {
  PyObject_HEAD id<MTLComputePipelineState> pso;
  NSUInteger maxThreads;
  Py_ssize_t declaredArgs;
  vectorcallfunc vectorcall;
} MetalKernelObject;

static void MetalKernel_dealloc(MetalKernelObject *self) {
  self->pso = nil;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

// One kernel argument, read out of Python before the dispatch block: Python
// API calls are not safe inside dispatch_sync.
// The launcher passes MPS tensors for pointers and one `bytes` blob holding
// every scalar, packed per agpu/emit/KernelAbi.h. Bare ints and floats never
// reach here.
struct ArgInfo {
  enum Kind { TENSOR, BYTES } kind = TENSOR;
  id<MTLBuffer> buf = nil;
  // Keeps tensor storage (and its MTLBuffer) alive while the GIL is released.
  at::Storage storage;
  NSUInteger offset = 0;
  const void *bytesPtr = nullptr;
  Py_ssize_t bytesLen = 0;
};

static bool packArguments(PyObject *const *args, ArgInfo *out,
                          Py_ssize_t nargs) {
  for (Py_ssize_t i = 0; i < nargs; i++) {
    PyObject *arg = args[i];
    ArgInfo &info = out[i];
    if (THPVariable_Check(arg)) {
      const at::Tensor &t = THPVariable_Unpack(arg);
      // Guard before t.device(): a storage-less tensor (ABI-skewed libtorch)
      // makes t.device() abort with an uncatchable c10::Error.
      if (!t.defined() || !t.has_storage()) {
        PyErr_Format(PyExc_RuntimeError,
                     "Arg %zd: tensor is undefined or has no storage "
                     "(rebuild metal_torch against the current libtorch?)",
                     i);
        return false;
      }
      if (!t.is_mps()) {
        PyErr_Format(PyExc_RuntimeError,
                     "Arg %zd: tensor must be on MPS device, got %s", i,
                     t.device().str().c_str());
        return false;
      }
      info.kind = ArgInfo::TENSOR;
      info.storage = t.storage();
      info.buf = getMTLBufferStorage(t);
      info.offset = t.storage_offset() * t.element_size();
    } else if (PyObject_TypeCheck(arg, &SharedBufferType)) {
      info.kind = ArgInfo::TENSOR;
      info.buf = ((SharedBufferObject *)arg)->buf;
      info.offset = 0;
    } else if (arg == Py_None) {
      info.kind = ArgInfo::TENSOR;
      info.buf = nil;
      info.offset = 0;
    } else if (PyBytes_Check(arg)) {
      // Packed scalar blob, bound inline via setBytes. The caller's args keep
      // the object alive across the dispatch_sync below.
      info.kind = ArgInfo::BYTES;
      info.bytesPtr = PyBytes_AS_STRING(arg);
      info.bytesLen = PyBytes_GET_SIZE(arg);
    } else {
      PyErr_Format(PyExc_TypeError,
                   "Arg %zd: expected an MPS tensor, a SharedBuffer or the "
                   "packed scalar bytes",
                   i);
      return false;
    }
  }
  return true;
}

static void bindArguments(id<MTLComputeCommandEncoder> enc,
                          const ArgInfo *argInfos, Py_ssize_t nargs) {
  for (Py_ssize_t i = 0; i < nargs; i++) {
    const ArgInfo &info = argInfos[i];
    switch (info.kind) {
    case ArgInfo::TENSOR:
      [enc setBuffer:info.buf offset:info.offset atIndex:(NSUInteger)i];
      break;
    case ArgInfo::BYTES:
      [enc setBytes:info.bytesPtr
             length:(NSUInteger)info.bytesLen
            atIndex:(NSUInteger)i];
      break;
    }
  }
}

static void encodeDispatch(MetalKernelObject *self, const LaunchOptions &opts,
                           const ArgInfo *argInfos, Py_ssize_t nargs,
                           NSArray *resident) {
  // Dispatch on stream->queue() (serial) to serialize with other MPS ops.
  // Don't call endKernelCoalescing(): reusing torch's cached encoder
  // coalesces back-to-back dispatches and RAW deps are still honored.
  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();

  const LaunchGeometry &geom = opts.geom;
  dispatchSyncSafe(stream->queue(), [&]() {
    @autoreleasepool {
      id<MTLComputeCommandEncoder> enc = stream->commandEncoder();

      [enc setComputePipelineState:self->pso];

      bindArguments(enc, argInfos, nargs);
      bindResidentResources(enc, resident);

      MTLSize threadgroups =
          MTLSizeMake(geom.tx / geom.gx, geom.ty / geom.gy, geom.tz / geom.gz);
      MTLSize threadsPerGroup = MTLSizeMake(geom.gx, geom.gy, geom.gz);
      [enc dispatchThreadgroups:threadgroups
          threadsPerThreadgroup:threadsPerGroup];
      afterDispatch(stream);
    }
  });
}

static PyObject *MetalKernel_vectorcall(PyObject *callable,
                                        PyObject *const *args, size_t nargsf,
                                        PyObject *kwnames) {
  auto *self = (MetalKernelObject *)callable;
  return guarded([&]() -> PyObject * {
    Py_ssize_t nargs = 0;
    LaunchOptions opts;
    if (!parseLaunchVectorcall(args, nargsf, kwnames, &nargs, &opts) ||
        !checkArgCount(nargs, self->declaredArgs))
      return NULL;

    ArgInfo stackArgs[kStackArgInfos];
    std::vector<ArgInfo> heapArgs;
    ArgInfo *argInfos = stackArgs;
    if (nargs > kStackArgInfos) {
      heapArgs.resize((size_t)nargs);
      argInfos = heapArgs.data();
    }
    if (!packArguments(args, argInfos, nargs))
      return NULL;

    @autoreleasepool {
      if (opts.exposes)
        for (Py_ssize_t i = 0; i < nargs; i++)
          if (argInfos[i].kind == ArgInfo::TENSOR && argInfos[i].buf != nil)
            [exposedBuffers() addObject:argInfos[i].buf];
      NSArray *resident = opts.reads ? [exposedBuffers() allObjects] : nil;

      // Nothing below touches Python; ArgInfo::storage holds tensor buffers
      // and the caller's args keep borrowed bytes/SharedBuffers alive.
      {
        ReleasedGil unlocked;
        encodeDispatch(self, opts, argInfos, nargs, resident);
      }
    }
    Py_RETURN_NONE;
  });
}

static PyObject *MetalKernel_get_max_threads(MetalKernelObject *self,
                                             void *Py_UNUSED(closure)) {
  return PyLong_FromUnsignedLongLong(self->maxThreads);
}

static PyGetSetDef MetalKernel_getset[] = {{"max_total_threads_per_threadgroup",
                                            (getter)MetalKernel_get_max_threads,
                                            NULL, NULL, NULL},
                                           {NULL}};

static PyTypeObject MetalKernelType = {
    .ob_base = PyVarObject_HEAD_INIT(NULL, 0).tp_name =
        "metal_torch.MetalKernel",
    .tp_basicsize = sizeof(MetalKernelObject),
    .tp_dealloc = (destructor)MetalKernel_dealloc,
    .tp_vectorcall_offset = offsetof(MetalKernelObject, vectorcall),
    .tp_call = PyVectorcall_Call,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL,
    .tp_getset = MetalKernel_getset,
};

// ── MetalLibrary - metallib container ────────────────────────────────────

typedef struct {
  PyObject_HEAD id<MTLLibrary> library;
} MetalLibraryObject;

static void MetalLibrary_dealloc(MetalLibraryObject *self) {
  self->library = nil;
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *MetalLibrary_get_function(MetalLibraryObject *self,
                                           PyObject *const *args,
                                           Py_ssize_t nargs) {
  return guarded([&]() -> PyObject * {
    if (nargs != 1 || !PyUnicode_Check(args[0])) {
      PyErr_SetString(PyExc_TypeError,
                      "get_function() expects a single str name");
      return NULL;
    }
    const char *name = PyUnicode_AsUTF8(args[0]);
    if (!name)
      return NULL;

    @autoreleasepool {
      Py_ssize_t declaredArgs = 0;
      id<MTLComputePipelineState> pso = compileFunctionToPSO(
          get_device(), self->library, name, &declaredArgs);
      if (!pso)
        return NULL;

      auto *kernel =
          (MetalKernelObject *)MetalKernelType.tp_alloc(&MetalKernelType, 0);
      if (!kernel)
        return NULL;
      kernel->pso = pso;
      kernel->maxThreads = [pso maxTotalThreadsPerThreadgroup];
      kernel->declaredArgs = declaredArgs;
      kernel->vectorcall = MetalKernel_vectorcall;
      return (PyObject *)kernel;
    }
  });
}

static PyMethodDef MetalLibrary_methods[] = {
    {"get_function", AGPU_FASTCALL_CAST(MetalLibrary_get_function),
     METH_FASTCALL, NULL},
    {NULL}};

static PyTypeObject MetalLibraryType = {
    .ob_base = PyVarObject_HEAD_INIT(NULL, 0).tp_name =
        "metal_torch.MetalLibrary",
    .tp_basicsize = sizeof(MetalLibraryObject),
    .tp_dealloc = (destructor)MetalLibrary_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = MetalLibrary_methods,
};

// ── Module functions ─────────────────────────────────────────────────────

static PyObject *py_load_metallib(PyObject *, PyObject *const *args,
                                  Py_ssize_t nargs) {
  return guarded([&]() -> PyObject * {
    if (nargs != 1) {
      PyErr_SetString(PyExc_TypeError,
                      "load_metallib() takes exactly 1 argument");
      return NULL;
    }
    @autoreleasepool {
      id<MTLLibrary> lib = loadLibraryFromBuffer(get_device(), args[0]);
      if (!lib)
        return NULL;

      auto *obj =
          (MetalLibraryObject *)MetalLibraryType.tp_alloc(&MetalLibraryType, 0);
      if (!obj)
        return NULL;
      obj->library = lib;
      return (PyObject *)obj;
    }
  });
}

static PyObject *py_is_available(PyObject *, PyObject *Py_UNUSED(args)) {
  @autoreleasepool {
    return PyBool_FromLong(MTLCreateSystemDefaultDevice() != nil);
  }
}

static PyObject *py_gpu_family(PyObject *, PyObject *Py_UNUSED(args)) {
  return guarded([&]() -> PyObject * {
    @autoreleasepool {
      return PyLong_FromLong(queryAppleGPUFamily(get_device()));
    }
  });
}

// The address a shader dereferences: data_ptr() is the MTLBuffer object.
static PyObject *py_gpu_address(PyObject *, PyObject *const *args,
                                Py_ssize_t nargs) {
  return guarded([&]() -> PyObject * {
    if (nargs != 1) {
      PyErr_SetString(PyExc_TypeError,
                      "gpu_address() takes exactly 1 argument");
      return NULL;
    }
    PyObject *arg = args[0];
    if (!THPVariable_Check(arg)) {
      PyErr_SetString(PyExc_TypeError, "expected a tensor");
      return NULL;
    }

    const at::Tensor &t = THPVariable_Unpack(arg);
    if (!t.defined() || !t.has_storage()) {
      PyErr_SetString(PyExc_RuntimeError,
                      "tensor is undefined or has no storage");
      return NULL;
    }
    if (!t.is_mps()) {
      PyErr_Format(PyExc_RuntimeError, "tensor must be on MPS device, got %s",
                   t.device().str().c_str());
      return NULL;
    }

    id<MTLBuffer> buf = getMTLBufferStorage(t);
    if (!buf) {
      PyErr_SetString(PyExc_RuntimeError, "tensor has no Metal buffer");
      return NULL;
    }
    const uint64_t addr =
        [buf gpuAddress] + (uint64_t)(t.storage_offset() * t.element_size());
    @autoreleasepool {
      [exposedBuffers() addObject:buf];
    }
    return PyLong_FromUnsignedLongLong(addr);
  });
}

static PyObject *py_current_stream_id(PyObject *, PyObject *Py_UNUSED(args)) {
  return guarded([&]() -> PyObject * {
    return PyLong_FromLongLong(at::mps::getCurrentMPSStream()->unwrap().id());
  });
}

static PyMethodDef module_methods[] = {
    {"current_stream_id", py_current_stream_id, METH_NOARGS, NULL},
    {"load_metallib", AGPU_FASTCALL_CAST(py_load_metallib), METH_FASTCALL,
     NULL},
    {"is_available", py_is_available, METH_NOARGS, NULL},
    {"gpu_family", py_gpu_family, METH_NOARGS, NULL},
    {"alloc_shared", AGPU_FASTCALL_CAST(py_alloc_shared), METH_FASTCALL, NULL},
    {"gpu_address", AGPU_FASTCALL_CAST(py_gpu_address), METH_FASTCALL, NULL},
    {NULL}};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT, "metal_torch",
    "Triton Metal runtime: zero-copy MPS dispatch via libtorch", -1,
    module_methods};

PyMODINIT_FUNC PyInit_metal_torch(void) {
  PyObject *m = PyModule_Create(&module_def);
  if (!m)
    return NULL;
  if (PyModule_AddType(m, &MetalKernelType) < 0 ||
      PyModule_AddType(m, &MetalLibraryType) < 0 ||
      PyModule_AddType(m, &SharedBufferType) < 0) {
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
