"""The driver takes the torch runtime only with its bridge, and both launchers
refuse an argument list shorter than the kernel declares. Nothing here
dispatches."""

import importlib
import sys
import warnings

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="needs Metal")

_MSL = """
#include <metal_stdlib>
kernel void two_buffers(device float *a [[buffer(0)]],
                        device float *unused [[buffer(1)]],
                        constant uchar *args [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
  a[i] = *(constant float *)args;
}
"""


@pytest.mark.parametrize("bridge", ["metal_native", "metal_torch"])
def test_short_argument_list_is_refused(bridge):
    if bridge == "metal_torch":
        pytest.importorskip("torch")
    metal = pytest.importorskip(f"triton_apple_backend.{bridge}")
    from triton_apple_backend.compiler import _metallib_from_source
    kernel = metal.load_metallib(
        _metallib_from_source(_MSL)).get_function("two_buffers")
    with pytest.raises(TypeError, match="declares 3 buffer arguments, got 2"):
        kernel(None, None, threads=(32, 1, 1), group_size=(32, 1, 1))


@pytest.mark.parametrize("torch, bridge, want, warns", [
    (True, True, "torch", False),
    (True, False, "native", True),
    (False, True, "native", False),
    (False, False, "native", False),
])
def test_runtime_needs_torch_and_its_bridge(monkeypatch, torch, bridge, want,
                                            warns):
    driver = importlib.import_module("triton_apple_backend.driver")
    have = {"torch": torch, "triton_apple_backend.metal_torch": bridge}

    class Torch:
        pass

    class Native:
        pass

    monkeypatch.setattr(driver, "_RUNTIME", None)
    monkeypatch.setattr(driver, "_importable", have.__getitem__)
    monkeypatch.setattr(driver, "_TorchRuntime", Torch)
    monkeypatch.setattr(driver, "_NativeRuntime", Native)
    monkeypatch.setattr(driver, "_check_asserts_on_torch_sync",
                        lambda rt: None)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        got = driver._runtime()
    assert type(got) is {"torch": Torch, "native": Native}[want]
    assert any("without metal_torch" in str(w.message) for w in seen) is warns
