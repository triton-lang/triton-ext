// metal_bridge_common.h - shared ARC Obj-C++ core for metal_torch and
// metal_native. Both extensions compile with -fobjc-arc -Wall -Wextra.
#ifndef AGPU_METAL_BRIDGE_COMMON_H
#define AGPU_METAL_BRIDGE_COMMON_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <vector>

namespace agpu::bridge {

static inline const char *cstr(NSString *s) {
  const char *u = s ? [s UTF8String] : NULL;
  return u ? u : "unknown error";
}

struct ReleasedGil {
  PyThreadState *saved = PyEval_SaveThread();
  ReleasedGil() = default;
  ~ReleasedGil() { PyEval_RestoreThread(saved); }
  ReleasedGil(const ReleasedGil &) = delete;
  ReleasedGil &operator=(const ReleasedGil &) = delete;
};

#define AGPU_FASTCALL_CAST(fn) ((PyCFunction)(void (*)(void))(fn))

// torch throws c10::Error and Metal raises NSException; either would unwind
// through CPython's C frames.
template <class Body> static PyObject *guarded(Body body) {
  try {
    @try {
      return body();
    } @catch (NSException *e) {
      PyErr_Format(PyExc_RuntimeError, "%s: %s", cstr([e name]),
                   cstr([e reason]));
      return NULL;
    }
  } catch (const std::exception &e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return NULL;
  } catch (...) {
    PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception");
    return NULL;
  }
}

static inline void appendErrorDetail(NSMutableString *full, NSError *error) {
  [full appendFormat:@"%@", [error localizedDescription]];
  NSDictionary *info = [error userInfo];
  if (info && [info count])
    [full appendFormat:@" | userInfo=%@", info];
  NSError *under = [[error userInfo] objectForKey:NSUnderlyingErrorKey];
  if (under)
    [full appendFormat:@" | underlying=%@ (%@)", [under localizedDescription],
                       [under userInfo]];
}

struct LaunchGeometry {
  long tx = 0, ty = 0, tz = 0;
  long gx = 0, gy = 0, gz = 0;
  long tgmem = 0;
};

struct LaunchOptions {
  LaunchGeometry geom;
  bool exposes = false;
  bool reads = false;
};

// False with the Python error set. Three positive ints: they reach MTLSizeMake
// unsigned, so a negative dispatches 2^64 threads.
static inline bool readDims(PyObject *seq, const char *what, long *out) {
  PyObject **items = nullptr;
  if (PyList_Check(seq) && PyList_GET_SIZE(seq) == 3) {
    items = ((PyListObject *)seq)->ob_item;
  } else if (PyTuple_Check(seq) && PyTuple_GET_SIZE(seq) == 3) {
    items = ((PyTupleObject *)seq)->ob_item;
  } else {
    PyErr_Format(PyExc_TypeError, "%s must be a list of 3 ints", what);
    return false;
  }
  for (Py_ssize_t i = 0; i < 3; i++) {
    out[i] = PyLong_AsLong(items[i]);
    if (out[i] == -1 && PyErr_Occurred())
      return false;
    if (out[i] <= 0) {
      PyErr_Format(PyExc_ValueError, "%s[%zd] must be positive, got %ld", what,
                   i, out[i]);
      return false;
    }
  }
  return true;
}

static inline PyObject *kwKey(const char *s) {
  return PyUnicode_InternFromString(s);
}

static inline bool matchKw(PyObject *key, PyObject *interned) {
  if (key == interned)
    return true;
  return PyUnicode_Check(key) && PyUnicode_Compare(key, interned) == 0;
}

static inline bool parseBoolFlag(PyObject *v, bool *out) {
  int t = PyObject_IsTrue(v);
  if (t < 0)
    return false;
  *out = (t == 1);
  return true;
}

// Parses vectorcall arguments into positional count + LaunchOptions without
// allocating a kwargs dictionary. False with the Python error set.
static inline bool parseLaunchVectorcall(PyObject *const *args, size_t nargsf,
                                         PyObject *kwnames, Py_ssize_t *outNPos,
                                         LaunchOptions *out) {
  static PyObject *kThreads = kwKey("threads");
  static PyObject *kGroupSize = kwKey("group_size");
  static PyObject *kTgMem = kwKey("threadgroup_mem");
  static PyObject *kExposes = kwKey("exposes_addresses");
  static PyObject *kReads = kwKey("reads_addresses");

  const Py_ssize_t npos = PyVectorcall_NARGS(nargsf);
  *outNPos = npos;

  PyObject *threads_obj = NULL;
  PyObject *group_obj = NULL;
  PyObject *tgmem_obj = NULL;
  PyObject *exposes_obj = NULL;
  PyObject *reads_obj = NULL;

  if (kwnames) {
    const Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t i = 0; i < nkw; i++) {
      PyObject *k = PyTuple_GET_ITEM(kwnames, i);
      PyObject *v = args[npos + i];
      if (matchKw(k, kThreads))
        threads_obj = v;
      else if (matchKw(k, kGroupSize))
        group_obj = v;
      else if (matchKw(k, kTgMem))
        tgmem_obj = v;
      else if (matchKw(k, kExposes))
        exposes_obj = v;
      else if (matchKw(k, kReads))
        reads_obj = v;
    }
  }

  if (!threads_obj || !group_obj) {
    PyErr_SetString(PyExc_ValueError, "threads and group_size required");
    return false;
  }

  out->geom.tgmem = 0;
  if (tgmem_obj) {
    out->geom.tgmem = PyLong_AsLong(tgmem_obj);
    if (out->geom.tgmem == -1 && PyErr_Occurred())
      return false;
    if (out->geom.tgmem < 0) {
      PyErr_SetString(PyExc_ValueError, "threadgroup_mem must not be negative");
      return false;
    }
  }

  long threads[3], group[3];
  if (!readDims(threads_obj, "threads", threads) ||
      !readDims(group_obj, "group_size", group))
    return false;

  for (int i = 0; i < 3; i++) {
    if (threads[i] % group[i]) {
      PyErr_Format(
          PyExc_ValueError,
          "threads[%d] (%ld) is not a multiple of group_size[%d] (%ld)", i,
          threads[i], i, group[i]);
      return false;
    }
  }

  out->geom.tx = threads[0];
  out->geom.ty = threads[1];
  out->geom.tz = threads[2];
  out->geom.gx = group[0];
  out->geom.gy = group[1];
  out->geom.gz = group[2];

  out->exposes = false;
  out->reads = false;
  if (exposes_obj && !parseBoolFlag(exposes_obj, &out->exposes))
    return false;
  if (reads_obj && !parseBoolFlag(reads_obj, &out->reads))
    return false;

  return true;
}

static constexpr Py_ssize_t kStackArgInfos = 32;

static inline void bindResidentResources(id<MTLComputeCommandEncoder> enc,
                                         NSArray *resident) {
  const NSUInteger nres = resident ? resident.count : 0;
  if (!nres)
    return;
  if (nres <= 64) {
    id<MTLResource> stackRs[64];
    NSUInteger idx = 0;
    for (id<MTLBuffer> b in resident)
      stackRs[idx++] = b;
    [enc useResources:stackRs
                count:idx
                usage:MTLResourceUsageRead | MTLResourceUsageWrite];
  } else {
    std::vector<id<MTLResource>> rs;
    rs.reserve(nres);
    for (id<MTLBuffer> b in resident)
      rs.push_back(b);
    [enc useResources:rs.data()
                count:rs.size()
                usage:MTLResourceUsageRead | MTLResourceUsageWrite];
  }
}

// Metal runs a kernel whose buffer slots were never bound, so a short argument
// list has to be refused here.
static inline bool checkArgCount(Py_ssize_t nargs, Py_ssize_t declared) {
  if (nargs >= declared)
    return true;
  PyErr_Format(PyExc_TypeError, "kernel declares %zd buffer arguments, got %zd",
               declared, nargs);
  return false;
}

static inline id<MTLComputePipelineState>
compileFunctionToPSO(id<MTLDevice> dev, id<MTLLibrary> library,
                     const char *name, Py_ssize_t *declaredArgs) {
  NSString *fnName = [NSString stringWithUTF8String:name];
  id<MTLFunction> fn = [library newFunctionWithName:fnName];
  if (!fn) {
    PyErr_Format(PyExc_KeyError, "Function '%s' not found", name);
    return nil;
  }
  NSError *error = nil;
  id<MTLComputePipelineState> pso = nil;
  MTLComputePipelineReflection *reflection = nil;
  {
    ReleasedGil unlocked;
    pso = [dev newComputePipelineStateWithFunction:fn
                                           options:MTLPipelineOptionBindingInfo
                                        reflection:&reflection
                                             error:&error];
  }
  if (!pso) {
    // The PSO compiler often leaves localizedDescription useless and puts
    // the real diagnostic in userInfo or the underlying error.
    NSMutableString *full = [NSMutableString string];
    appendErrorDetail(full, error);
    PyErr_Format(PyExc_RuntimeError, "PSO creation failed: %s", cstr(full));
    return nil;
  }
  *declaredArgs = 0;
  for (id<MTLBinding> binding in reflection.bindings)
    if (binding.type == MTLBindingTypeBuffer)
      *declaredArgs = std::max(*declaredArgs, (Py_ssize_t)binding.index + 1);
  return pso;
}

static inline id<MTLLibrary> loadLibraryFromBuffer(id<MTLDevice> dev,
                                                   PyObject *obj) {
  Py_buffer buf;
  if (PyObject_GetBuffer(obj, &buf, PyBUF_SIMPLE) < 0)
    return nil;
  dispatch_data_t dd = dispatch_data_create(buf.buf, (size_t)buf.len, nil,
                                            DISPATCH_DATA_DESTRUCTOR_DEFAULT);
  PyBuffer_Release(&buf);

  NSError *error = nil;
  id<MTLLibrary> lib = nil;
  {
    ReleasedGil unlocked;
    lib = [dev newLibraryWithData:dd error:&error];
  }
  if (!lib) {
    PyErr_Format(PyExc_RuntimeError, "Failed to load metallib: %s",
                 cstr([error localizedDescription]));
    return nil;
  }
  return lib;
}

static inline int queryAppleGPUFamily(id<MTLDevice> dev) {
  if (!dev)
    return 0;
  // MTLGPUFamilyApple7..10 map to raw values 1007..1010.
  for (int fam = 10; fam >= 7; --fam) {
    if ([dev supportsFamily:static_cast<MTLGPUFamily>(1000 + fam)])
      return fam;
  }
  return 0;
}

} // namespace agpu::bridge

#endif // AGPU_METAL_BRIDGE_COMMON_H
