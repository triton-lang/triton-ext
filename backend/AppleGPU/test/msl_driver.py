#!/usr/bin/env python3
"""Runs ``emit-msl`` on a TTGIR file and prints the Metal source."""

import sys
import tempfile
from pathlib import Path

import triton_apple_backend  # noqa: F401  registers the plugin on import
from triton._C.libtriton import ir, passes


def emit(path: str) -> str:
    ctx = ir.context()
    ir.load_dialects(ctx)
    module = ir.parse_mlir_module(path, ctx)
    pm = ir.pass_manager(ctx)
    with tempfile.TemporaryDirectory() as tmp:
        msl = Path(tmp) / "out.metal"
        passes.plugin.add_emit_msl(pm, [str(msl)])
        pm.run(module, "msl_driver")
        return msl.read_text()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {Path(sys.argv[0]).name} <input.mlir>")
    sys.stdout.write(emit(sys.argv[1]))
