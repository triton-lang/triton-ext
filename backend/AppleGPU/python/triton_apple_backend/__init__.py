"""Register the Apple GPU backend as a Triton plugin.

Importing this package loads the compiled plugin library that is bundled
alongside this file and hands it to Triton's plugin API. Triton must already be
imported (so ``libtriton`` is loaded); the plugin resolves its MLIR/LLVM symbols
from that already-loaded library, so no ``LD_LIBRARY_PATH`` or
``TRITON_PLUGIN_PATHS`` is required.
"""

import warnings

import sys as _sys
import sysconfig as _sysconfig
from pathlib import Path as _Path

# An editable install serves this file from the source tree while cmake
# installs the library into platlib/purelib, so search local, platlib, then
# purelib, accepting either .dylib or .so.
PLUGIN_DIR = _Path(__file__).resolve().parent
PLUGIN_SUFFIX = ".dylib" if _sys.platform == "darwin" else ".so"
PLUGIN_NAME = "libapplegpu_backend" + PLUGIN_SUFFIX


def _find_plugin_library():
    paths = _sysconfig.get_paths()
    search_dirs = [PLUGIN_DIR]
    for key in ("platlib", "purelib"):
        d = paths.get(key)
        if d:
            cand = _Path(d) / PLUGIN_DIR.name
            if cand not in search_dirs:
                search_dirs.append(cand)
    suffixes = (".dylib", ".so") if _sys.platform == "darwin" else (".so",
                                                                    ".dylib")
    for directory in search_dirs:
        for suf in suffixes:
            p = directory / ("libapplegpu_backend" + suf)
            if p.exists():
                return p
    return None


PLUGIN_LIBRARY = _find_plugin_library()

if PLUGIN_LIBRARY is not None:
    import triton._C.libtriton as _libtriton
    _libtriton.passes.plugin.extend_with(str(PLUGIN_LIBRARY))
    # Passes load the dialect they depend on; parsing IR that already carries
    # it (a dumped TTGIR, an override) needs it registered up front.
    if hasattr(_libtriton.ir, "extend_dialects_with"):
        _libtriton.ir.extend_dialects_with(str(PLUGIN_LIBRARY))
else:
    # Otherwise the first symptom is an AttributeError on add_emit_msl, raised
    # from inside the compiler.
    warnings.warn(
        f"{PLUGIN_NAME} not found next to {PLUGIN_DIR} or in site-packages; "
        "the Apple GPU backend will not compile kernels. Build the backend.",
        RuntimeWarning,
        stacklevel=2)
