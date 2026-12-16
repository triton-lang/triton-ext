"""Backend discovery and compiler handoff without CANN or an NPU."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from triton_ascend_backend import compiler
from triton_ascend_backend.compiler import AscendBackend
from triton_ascend_backend.driver import NPUDriver


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)
    tl.store(out_ptr + offsets, x + y, mask=mask)


@gluon.jit
def gluon_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: gl.constexpr,
                     EXPLICIT: gl.constexpr):
    if EXPLICIT:
        offsets = gl.arange(0,
                            BLOCK,
                            layout=gl.BlockedLayout([2], [32], [4], [0]))
    else:
        offsets = gl.arange(0, BLOCK)
        offsets = gl.set_auto_layout(offsets, gl.CoalescedLayout())
    offsets = gl.program_id(0) * BLOCK + offsets
    mask = offsets < n
    x = gl.load(x_ptr + offsets, mask=mask, other=0)
    y = gl.load(y_ptr + offsets, mask=mask, other=0)
    gl.store(out_ptr + offsets, x + y, mask=mask)


def test_discovered_backend_reads_native_launch_attributes():
    assert backends["ascend_a5"].compiler is AscendBackend
    assert backends["ascend_a5"].driver is NPUDriver
    context = ir.context()
    builder = ir.builder(context)
    module = builder.create_module()
    module.set_attr('hacc.coalesce_factor', builder.get_int32_attr(4))
    assert compiler._get_then_remove_rc(module, 'hacc.coalesce_factor') == 4
    assert module.get_int_attr('hacc.coalesce_factor') is None


@pytest.mark.parametrize('frontend',
                         ['triton', 'gluon-explicit', 'gluon-inferred'])
def test_the_compiler_lowers_and_hands_off_a_kernel(frontend, monkeypatch,
                                                    tmp_path):
    target = GPUTarget("npu", "Ascend950PR_9579", 32)
    is_gluon = frontend != 'triton'
    kind = 'ttgir' if is_gluon else 'ttir'

    tool = tmp_path / "bishengir-compile"
    tool.write_text("""#!/bin/sh
set -eu
if [ "$1" = "--version" ]; then echo "test compiler"; exit 0; fi
printf '%s\\n' "$@" >> "$0.args"
cp "$1" "$0.mlir"
while [ "$1" != "-o" ]; do shift; done
printf object > "$2.o"
""")
    tool.chmod(0o700)
    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path / 'cache'))
    env = os.environ.copy()
    monkeypatch.setattr(compiler, '_get_npucompiler_path', lambda:
                        (str(tool), env))
    device = SimpleNamespace(get_aicore_num=lambda: 32,
                             get_aivector_core_num=lambda: 64)
    monkeypatch.setattr(compiler, 'NPUUtils', lambda: device)

    signature = {
        "x_ptr": "*fp32",
        "y_ptr": "*fp32",
        "out_ptr": "*fp32",
        "n": "i32",
        "BLOCK": "constexpr"
    }
    constants = {"BLOCK": 128}
    if is_gluon:
        signature['EXPLICIT'] = 'constexpr'
        constants['EXPLICIT'] = frontend == 'gluon-explicit'
        source = GluonASTSource(gluon_add_kernel, signature, constants)
    else:
        source = triton.compiler.ASTSource(add_kernel, signature, constants)
    kernel = triton.compile(source, target=target, options={"num_warps": 4})
    args = tool.with_suffix('.args').read_text().splitlines()
    code = tool.with_suffix('.mlir').read_text()
    assert Path(args[0]).name == f'kernel.{kind}.mlir'
    assert ('--triton-input-kind=ttgir' in args) == is_gluon
    assert args.count('--target=Ascend950PR_9579') == 1
    assert kernel.asm['npubin'] == b'object'
    assert "tt.load" in code and "arith.addf" in code and "tt.store" in code
    if is_gluon:
        inferred = frontend == 'gluon-inferred'
        assert ('#gluon.coalesced_encoding' in kernel.asm['glir']) == inferred
        assert 'ttgir' in kernel.asm
        assert kernel.metadata.triton_input_kind == 'ttgir'
        size = 1 if inferred else 2
        assert f'sizePerThread = [{size}], threadsPerWarp = [32], warpsPerCTA = [4]' in code
        assert 'auto_encoding' not in code and 'coalesced_encoding' not in code
        assert 'ttg.convert_layout' not in code
