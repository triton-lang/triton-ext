// metal_native - the runtime for installs without torch. Owns its device and
// command queue; pointer arguments are MetalBuffer objects, from `alloc` or
// `wrap` over caller memory. Compiled with -fobjc-arc -Wall -Wextra.

#include "metal_bridge_common.h"

#include <deque>
#include <string.h>
#include <unordered_set>

using namespace agpu::bridge;

// Read and written under the GIL. `sync_gpu` is the one place that drops it,
// and it keeps `g_last` set while waiting so concurrent threads also wait.
static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLCommandBuffer> g_last = nil;
// GPU-side event ordering consecutive coalesced command buffers on g_queue
// (Metal may otherwise overlap back-to-back command buffers; issue #192).
static id<MTLEvent> g_event = nil;
static uint64_t g_eventVal = 0;

// A committed command buffer keeps Python references to its MetalBuffer
// arguments until it is seen complete, so wrapped caller memory cannot be
// released under the GPU, and the buffers it reaches through addresses.
// Entries complete in commit order.
struct Inflight {
  id<MTLCommandBuffer> cb;
  std::vector<PyObject *> held;
  std::vector<NSArray *> residents;
};
static std::deque<Inflight> g_inflight;

// Coalesced batch state (GIL held): consecutive kernel launches share one
// MTLCommandBuffer + MTLComputeCommandEncoder, flushing every 16 dispatches
// or on synchronize/CPU-read to eliminate per-launch CB overhead.
static id<MTLCommandBuffer> g_openCB = nil;
static id<MTLComputeCommandEncoder> g_openEnc = nil;
static Inflight g_openInflight;
static int g_openCount = 0;
static constexpr int kCoalesceMaxDispatches = 16;

static void flushCoalesced(void) {
  if (g_openEnc) {
    [g_openEnc endEncoding];
    g_openEnc = nil;
  }
  if (g_openCB) {
    id<MTLCommandBuffer> cb = g_openCB;
    g_openCB = nil;
    g_openCount = 0;
    [cb encodeSignalEvent:g_event value:++g_eventVal];
    g_openInflight.cb = cb;
    g_inflight.push_back(std::move(g_openInflight));
    g_openInflight = Inflight{};
    [cb commit];
    g_last = cb;
  }
}

// Non-owning set of live wrapped MetalBufferObject* whose GPU address was
// exposed; removed in MetalBuffer_dealloc. Promoted to strong refs in
// `Inflight::held` on `reads_addresses` dispatches so Py_buffer stays alive.
static std::unordered_set<PyObject *> g_exposedWrapped;

// A kernel that reads through an address reaches buffers no argument binds,
// and Metal keeps those resident only when the encoder names them. Every
// buffer whose address was handed out is recorded here, weakly: the table
// keeps nothing alive and a freed buffer drops out. GIL held.
static NSHashTable *exposedBuffers(void) {
  static NSHashTable *table = [NSHashTable weakObjectsHashTable];
  return table;
}

static id<MTLDevice> get_device(void) {
  if (!g_device) {
    g_device = MTLCreateSystemDefaultDevice();
    if (g_device) {
      g_queue = [g_device newCommandQueue];
      g_event = [g_device newEvent];
    }
  }
  return g_device;
}

static bool require_device(void) {
  if (!get_device() || !g_queue || !g_event) {
    PyErr_SetString(PyExc_RuntimeError, "Metal device is not available");
    return false;
  }
  return true;
}

// The watchdog aborts asynchronously, so a reaped failure is held for the
// next synchronize to raise.
static NSError *g_reapError = nil;

// GIL held. Pops each completed entry before Py_DECREF so a __del__ that
// re-enters metal_native cannot double-decref the same entry.
static void reapInflight(void) {
  while (!g_inflight.empty()) {
    const MTLCommandBufferStatus st = g_inflight.front().cb.status;
    if (st != MTLCommandBufferStatusCompleted &&
        st != MTLCommandBufferStatusError)
      break;
    Inflight done = std::move(g_inflight.front());
    g_inflight.pop_front();
    if (st == MTLCommandBufferStatusError && !g_reapError)
      g_reapError = done.cb.error;
    for (PyObject *o : done.held)
      Py_DECREF(o);
  }
}

// Command buffers on one queue complete in commit order, so waiting on the
// last one drains the queue. False with the Python error set.
static bool sync_gpu(void) {
  @autoreleasepool {
    flushCoalesced();
    reapInflight();
    id<MTLCommandBuffer> cb = g_last;
    if (!cb && !g_inflight.empty())
      cb = g_inflight.back().cb;
    if (cb) {
      {
        ReleasedGil unlocked;
        [cb waitUntilCompleted];
      }
      if (g_last == cb)
        g_last = nil;
      reapInflight();
    }
    NSError *failed = (cb && cb.error) ? cb.error : g_reapError;
    if (failed) {
      PyErr_Format(PyExc_RuntimeError, "Metal command buffer failed: %s",
                   cstr(failed.localizedDescription));
      g_reapError = nil;
      return false;
    }
  }
  return true;
}

// ── MetalBuffer ──────────────────────────────────────────────────────────

typedef struct {
  PyObject_HEAD id<MTLBuffer> buf;
  Py_buffer view;
  bool hasView;
  PyObject *parent; // keeps wrapped parent's Py_buffer alive for sub-views
  PyObject *dtype;
  Py_ssize_t nbytes;
  NSUInteger offset;
} MetalBufferObject;

static void MetalBuffer_dealloc(MetalBufferObject *self) {
  g_exposedWrapped.erase((PyObject *)self);
  self->buf = nil;
  if (self->hasView)
    PyBuffer_Release(&self->view);
  Py_CLEAR(self->parent);
  Py_CLEAR(self->dtype);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *MetalBuffer_data_ptr(MetalBufferObject *self,
                                      PyObject *Py_UNUSED(args)) {
  return PyLong_FromVoidPtr((char *)[self->buf contents] + self->offset);
}

// The address a shader dereferences: `contents` is the CPU mapping.
static PyObject *MetalBuffer_gpu_address(MetalBufferObject *self,
                                         PyObject *Py_UNUSED(args)) {
  @autoreleasepool {
    [exposedBuffers() addObject:self->buf];
    if (self->hasView)
      g_exposedWrapped.insert((PyObject *)self);
    else if (self->parent && ((MetalBufferObject *)self->parent)->hasView)
      g_exposedWrapped.insert(self->parent);
  }
  return PyLong_FromUnsignedLongLong([self->buf gpuAddress] + self->offset);
}

static PyObject *MetalBuffer_get_dtype(MetalBufferObject *self,
                                       void *Py_UNUSED(closure)) {
  PyObject *d = self->dtype ? self->dtype : Py_None;
  Py_INCREF(d);
  return d;
}

static PyObject *MetalBuffer_get_nbytes(MetalBufferObject *self,
                                        void *Py_UNUSED(closure)) {
  return PyLong_FromSsize_t(self->nbytes);
}

static PyObject *MetalBuffer_get_offset(MetalBufferObject *self,
                                        void *Py_UNUSED(closure)) {
  return PyLong_FromUnsignedLongLong(self->offset);
}

static int MetalBuffer_getbuffer(MetalBufferObject *self, Py_buffer *view,
                                 int flags) {
  if (!sync_gpu()) {
    view->obj = NULL;
    return -1;
  }
  int ro = 0;
  if (self->hasView)
    ro = self->view.readonly;
  else if (self->parent && ((MetalBufferObject *)self->parent)->hasView)
    ro = ((MetalBufferObject *)self->parent)->view.readonly;
  return PyBuffer_FillInfo(view, (PyObject *)self,
                           (char *)[self->buf contents] + self->offset,
                           self->nbytes, ro, flags);
}

static PyObject *MetalBuffer_view(MetalBufferObject *self,
                                  PyObject *const *args, Py_ssize_t nargs);

static PyBufferProcs MetalBuffer_as_buffer = {
    (getbufferproc)MetalBuffer_getbuffer,
    NULL,
};

static PyMethodDef MetalBuffer_methods[] = {
    {"data_ptr", (PyCFunction)MetalBuffer_data_ptr, METH_NOARGS, NULL},
    {"gpu_address", (PyCFunction)MetalBuffer_gpu_address, METH_NOARGS, NULL},
    {"view", AGPU_FASTCALL_CAST(MetalBuffer_view), METH_FASTCALL, NULL},
    {NULL}};

static PyGetSetDef MetalBuffer_getset[] = {
    {"dtype", (getter)MetalBuffer_get_dtype, NULL, NULL, NULL},
    {"nbytes", (getter)MetalBuffer_get_nbytes, NULL, NULL, NULL},
    {"offset", (getter)MetalBuffer_get_offset, NULL, NULL, NULL},
    {NULL}};

static PyTypeObject MetalBufferType = {
    .ob_base = PyVarObject_HEAD_INIT(NULL, 0).tp_name =
        "metal_native.MetalBuffer",
    .tp_basicsize = sizeof(MetalBufferObject),
    .tp_dealloc = (destructor)MetalBuffer_dealloc,
    .tp_as_buffer = &MetalBuffer_as_buffer,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = MetalBuffer_methods,
    .tp_getset = MetalBuffer_getset,
};

// tp_alloc zero-fills, which ARC needs before the first assignment to an
// object slot (it releases the previous value).
static MetalBufferObject *newMetalBuffer(id<MTLBuffer> buf, Py_ssize_t nbytes,
                                         PyObject *dtype, NSUInteger offset = 0,
                                         PyObject *parent = NULL) {
  MetalBufferObject *obj =
      (MetalBufferObject *)MetalBufferType.tp_alloc(&MetalBufferType, 0);
  if (!obj)
    return NULL;
  obj->buf = buf;
  obj->nbytes = nbytes;
  obj->offset = offset;
  obj->parent = parent ? Py_NewRef(parent) : NULL;
  obj->dtype = (dtype && dtype != Py_None) ? Py_NewRef(dtype) : NULL;
  return obj;
}

// Zero-copy sub-buffer view bound with a Metal buffer offset.
static PyObject *MetalBuffer_view(MetalBufferObject *self,
                                  PyObject *const *args, Py_ssize_t nargs) {
  return guarded([&]() -> PyObject * {
    if (nargs < 1 || nargs > 3) {
      PyErr_SetString(PyExc_TypeError,
                      "view(offset, nbytes=None, dtype=None) takes 1 to 3 "
                      "arguments");
      return NULL;
    }
    Py_ssize_t off = PyNumber_AsSsize_t(args[0], PyExc_OverflowError);
    if (off == -1 && PyErr_Occurred())
      return NULL;
    if (off < 0 || off > self->nbytes) {
      PyErr_Format(PyExc_ValueError, "offset %zd out of bounds for %zd bytes",
                   off, self->nbytes);
      return NULL;
    }
    Py_ssize_t len = self->nbytes - off;
    if (nargs >= 2 && args[1] != Py_None) {
      len = PyNumber_AsSsize_t(args[1], PyExc_OverflowError);
      if (len == -1 && PyErr_Occurred())
        return NULL;
      if (len < 0 || off + len > self->nbytes) {
        PyErr_Format(PyExc_ValueError,
                     "view [%zd, %zd) out of bounds for %zd bytes", off,
                     off + len, self->nbytes);
        return NULL;
      }
    }
    PyObject *dtype =
        (nargs >= 3 && args[2] != Py_None) ? args[2] : self->dtype;
    PyObject *rootParent = self->parent ? self->parent : (PyObject *)self;
    return (PyObject *)newMetalBuffer(
        self->buf, len, dtype, self->offset + (NSUInteger)off, rootParent);
  });
}

static PyObject *py_alloc(PyObject *, PyObject *const *args, Py_ssize_t nargs) {
  return guarded([&]() -> PyObject * {
    if (nargs < 1 || nargs > 2) {
      PyErr_SetString(PyExc_TypeError, "alloc() takes 1 or 2 arguments");
      return NULL;
    }
    Py_ssize_t nbytes = PyNumber_AsSsize_t(args[0], PyExc_OverflowError);
    if (nbytes == -1 && PyErr_Occurred())
      return NULL;
    PyObject *dtype = nargs == 2 ? args[1] : Py_None;
    if (nbytes < 0) {
      PyErr_SetString(PyExc_ValueError, "nbytes must be non-negative");
      return NULL;
    }
    if (!require_device())
      return NULL;
    @autoreleasepool {
      // Metal refuses a zero-length buffer.
      NSUInteger len = nbytes > 0 ? (NSUInteger)nbytes : 16;
      id<MTLBuffer> buf =
          [get_device() newBufferWithLength:len
                                    options:MTLResourceStorageModeShared];
      if (!buf) {
        PyErr_Format(PyExc_MemoryError, "Metal could not allocate %zd bytes",
                     nbytes);
        return NULL;
      }
      memset([buf contents], 0, len);
      return (PyObject *)newMetalBuffer(buf, nbytes, dtype);
    }
  });
}

static PyObject *py_wrap(PyObject *, PyObject *const *args, Py_ssize_t nargs) {
  return guarded([&]() -> PyObject * {
    if (nargs < 1 || nargs > 2) {
      PyErr_SetString(PyExc_TypeError, "wrap() takes 1 or 2 arguments");
      return NULL;
    }
    PyObject *obj = args[0];
    PyObject *dtype = nargs == 2 ? args[1] : Py_None;
    if (!require_device())
      return NULL;

    MetalBufferObject *out = newMetalBuffer(nil, 0, NULL);
    if (!out)
      return NULL;
    if (PyObject_GetBuffer(obj, &out->view, PyBUF_SIMPLE) < 0) {
      Py_DECREF(out);
      return NULL;
    }
    out->hasView = true;
    out->nbytes = out->view.len;
    if (out->view.len == 0) {
      Py_DECREF(out);
      PyErr_SetString(PyExc_ValueError, "cannot wrap an empty buffer");
      return NULL;
    }
    @autoreleasepool {
      out->buf =
          [get_device() newBufferWithBytesNoCopy:out->view.buf
                                          length:(NSUInteger)out->view.len
                                         options:MTLResourceStorageModeShared
                                     deallocator:nil];
    }
    if (!out->buf) {
      void *ptr = out->view.buf;
      Py_ssize_t len = out->view.len;
      Py_DECREF(out);
      PyErr_Format(PyExc_ValueError,
                   "Metal declined a zero-copy view of this memory (%p, %zd "
                   "bytes); the documented requirement is page alignment. Copy "
                   "into alloc() instead.",
                   ptr, len);
      return NULL;
    }
    if (dtype != Py_None) {
      out->dtype = Py_NewRef(dtype);
    } else if (PyObject_HasAttrString(obj, "dtype")) {
      out->dtype = PyObject_GetAttrString(obj, "dtype");
      if (!out->dtype) {
        Py_DECREF(out);
        return NULL;
      }
    }
    return (PyObject *)out;
  });
}

// ── MetalKernel ──────────────────────────────────────────────────────────

typedef struct {
  PyObject_HEAD id<MTLComputePipelineState> pso;
  NSUInteger maxThreads;
  Py_ssize_t declaredArgs;
  PyObject *name;
  vectorcallfunc vectorcall;
} MetalKernelObject;

static void MetalKernel_dealloc(MetalKernelObject *self) {
  self->pso = nil;
  Py_CLEAR(self->name);
  Py_TYPE(self)->tp_free((PyObject *)self);
}

struct ArgInfo {
  enum Kind { BUFFER, BYTES } kind = BUFFER;
  id<MTLBuffer> buf = nil;
  NSUInteger offset = 0;
  PyObject *obj = nullptr;
  const void *bytesPtr = nullptr;
  Py_ssize_t bytesLen = 0;
};

static bool packArguments(PyObject *const *args, ArgInfo *out,
                          Py_ssize_t nargs) {
  for (Py_ssize_t i = 0; i < nargs; i++) {
    PyObject *arg = args[i];
    ArgInfo &info = out[i];
    if (PyObject_TypeCheck(arg, &MetalBufferType)) {
      auto *mb = (MetalBufferObject *)arg;
      info.kind = ArgInfo::BUFFER;
      info.buf = mb->buf;
      info.offset = mb->offset;
      info.obj = arg;
    } else if (arg == Py_None) {
      info.kind = ArgInfo::BUFFER;
      info.buf = nil;
      info.offset = 0;
      info.obj = NULL;
    } else if (PyBytes_Check(arg)) {
      info.kind = ArgInfo::BYTES;
      info.bytesPtr = PyBytes_AS_STRING(arg);
      info.bytesLen = PyBytes_GET_SIZE(arg);
    } else {
      PyErr_Format(PyExc_TypeError,
                   "Arg %zd: expected MetalBuffer, None, or bytes (got "
                   "%s); without torch, pointer arguments must be "
                   "metal_native.MetalBuffer objects",
                   i, Py_TYPE(arg)->tp_name);
      return false;
    }
  }
  return true;
}

static bool encodeDispatch(MetalKernelObject *self, const LaunchGeometry &geom,
                           const ArgInfo *argInfos, Py_ssize_t nargs,
                           NSArray *resident, bool readsAddresses) {
  if (!require_device())
    return false;
  @autoreleasepool {
    reapInflight();
    if (!g_openCB) {
      g_openCB = [g_queue commandBuffer];
      if (!g_openCB) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Metal failed to create command buffer");
        return false;
      }
      // Serialize this command buffer after the previous committed batch so
      // back-to-back launches cannot overlap across batch boundaries (#192).
      if (g_eventVal > 0)
        [g_openCB encodeWaitForEvent:g_event value:g_eventVal];
      g_openEnc = [g_openCB computeCommandEncoder];
      g_openCount = 0;
    }
    id<MTLComputeCommandEncoder> enc = g_openEnc;
    [enc setComputePipelineState:self->pso];
    if (geom.tgmem > 0)
      [enc setThreadgroupMemoryLength:geom.tgmem atIndex:0];
    for (Py_ssize_t i = 0; i < nargs; i++) {
      const ArgInfo &info = argInfos[i];
      switch (info.kind) {
      case ArgInfo::BUFFER:
        [enc setBuffer:info.buf offset:info.offset atIndex:(NSUInteger)i];
        break;
      case ArgInfo::BYTES:
        [enc setBytes:info.bytesPtr
               length:(NSUInteger)info.bytesLen
              atIndex:(NSUInteger)i];
        break;
      }
    }
    if (resident && resident.count) {
      bindResidentResources(enc, resident);
      g_openInflight.residents.push_back(resident);
    }
    MTLSize threadgroups =
        MTLSizeMake(geom.tx / geom.gx, geom.ty / geom.gy, geom.tz / geom.gz);
    MTLSize threadsPerGroup = MTLSizeMake(geom.gx, geom.gy, geom.gz);
    [enc dispatchThreadgroups:threadgroups
        threadsPerThreadgroup:threadsPerGroup];
    for (Py_ssize_t i = 0; i < nargs; i++)
      if (argInfos[i].kind == ArgInfo::BUFFER && argInfos[i].obj)
        g_openInflight.held.push_back(Py_NewRef(argInfos[i].obj));
    if (readsAddresses)
      for (PyObject *wrapped : g_exposedWrapped)
        g_openInflight.held.push_back(Py_NewRef(wrapped));
    if (++g_openCount >= kCoalesceMaxDispatches)
      flushCoalesced();
  }
  return true;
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
      if (opts.exposes) {
        for (Py_ssize_t i = 0; i < nargs; i++) {
          if (argInfos[i].kind == ArgInfo::BUFFER && argInfos[i].buf != nil) {
            [exposedBuffers() addObject:argInfos[i].buf];
            if (argInfos[i].obj) {
              auto *mb = (MetalBufferObject *)argInfos[i].obj;
              if (mb->hasView)
                g_exposedWrapped.insert(argInfos[i].obj);
              else if (mb->parent && ((MetalBufferObject *)mb->parent)->hasView)
                g_exposedWrapped.insert(mb->parent);
            }
          }
        }
      }
      NSArray *resident = opts.reads ? [exposedBuffers() allObjects] : nil;
      if (!encodeDispatch(self, opts.geom, argInfos, nargs, resident,
                          opts.reads))
        return NULL;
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
        "metal_native.MetalKernel",
    .tp_basicsize = sizeof(MetalKernelObject),
    .tp_dealloc = (destructor)MetalKernel_dealloc,
    .tp_vectorcall_offset = offsetof(MetalKernelObject, vectorcall),
    .tp_call = PyVectorcall_Call,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL,
    .tp_getset = MetalKernel_getset,
};

// ── MetalLibrary ─────────────────────────────────────────────────────────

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
    if (!require_device())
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
      kernel->name = Py_NewRef(args[0]);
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
        "metal_native.MetalLibrary",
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
    if (!require_device())
      return NULL;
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
    if (!require_device())
      return NULL;
    @autoreleasepool {
      return PyLong_FromLong(queryAppleGPUFamily(get_device()));
    }
  });
}

static PyObject *py_synchronize(PyObject *, PyObject *Py_UNUSED(args)) {
  return guarded([&]() -> PyObject * {
    if (!sync_gpu())
      return NULL;
    Py_RETURN_NONE;
  });
}

static PyMethodDef module_methods[] = {
    {"alloc", AGPU_FASTCALL_CAST(py_alloc), METH_FASTCALL, NULL},
    {"wrap", AGPU_FASTCALL_CAST(py_wrap), METH_FASTCALL, NULL},
    {"load_metallib", AGPU_FASTCALL_CAST(py_load_metallib), METH_FASTCALL,
     NULL},
    {"is_available", py_is_available, METH_NOARGS, NULL},
    {"gpu_family", py_gpu_family, METH_NOARGS, NULL},
    {"synchronize", py_synchronize, METH_NOARGS, NULL},
    {NULL}};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT, "metal_native",
    "Triton Metal runtime without torch: own queue, MetalBuffer arguments", -1,
    module_methods};

PyMODINIT_FUNC PyInit_metal_native(void) {
  PyObject *m = PyModule_Create(&module_def);
  if (!m)
    return NULL;
  if (PyModule_AddType(m, &MetalBufferType) < 0 ||
      PyModule_AddType(m, &MetalKernelType) < 0 ||
      PyModule_AddType(m, &MetalLibraryType) < 0) {
    Py_DECREF(m);
    return NULL;
  }
  return m;
}
