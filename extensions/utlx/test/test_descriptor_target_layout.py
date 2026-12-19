"""NVIDIA's early descriptor encoding must not leak into AMD frontend IR."""

import pytest
import utlx_plugin  # noqa: F401 registers the TLX frontend hooks
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend


@triton.jit(noinline=True)
def _identity(desc):
    return desc


@triton.jit
def _make_descriptor(x):
    desc = tl.make_tensor_descriptor(x, [128, 64], [64, 1], [32, 64])
    desc = _identity(desc)


@triton.jit
def _descriptor_argument(desc):
    desc = _identity(desc)


@pytest.mark.parametrize("target", [
    GPUTarget("hip", "gfx1250", 32),
    GPUTarget("cuda", 90, 32),
])
@pytest.mark.parametrize("kernel,signature", [
    (_make_descriptor, {
        "x": "*fp16"
    }),
    (_descriptor_argument, {
        "desc": "tensordesc<fp16[32,64]>"
    }),
])
def test_descriptor_frontend_layout(target, kernel, signature):
    # Stop at frontend IR: layout assignment belongs to later backend passes.
    backend = make_backend(target)
    options = backend.parse_options({"num_warps": 4})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = ASTSource(kernel, signature).make_ir(
        target, options, backend.get_codegen_implementation(options),
        backend.get_module_map(), context)
    assert module.verify()
    text = str(module)
    assert "tt.call" in text and "tt.return" in text
    assert "!tt.tensordesc<32x64xf16" in text
    if target.backend == "hip":
        assert "nvmma_shared" not in text
        assert "!tt.tensordesc<32x64xf16>" in text
    else:
        assert "nvmma_shared" in text
    if kernel is _make_descriptor:
        assert "tt.make_tensor_descriptor" in text
