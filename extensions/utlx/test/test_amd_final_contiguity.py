"""Validate AMD register groups before TritonGPU-to-LLVM conversion."""

import pytest
from triton._C.libtriton import amd, ir, passes

from utlx_plugin import custom_stages

_BUFFER_LOAD = "%v = amdg.buffer_load %base[%off] ATTRS : !tt.ptr<f16> -> tensor<512xf16, #layout>"
_BUFFER_TO_LOCAL = (
    "%t = amdg.buffer_load_to_local %base[%off] into %buf ATTRS"
    " : !tt.ptr<f16>[tensor<512xi32, #layout>] -> "
    "<512xf16, #shared, #ttg.shared_memory, mutable>")
_ASYNC_LOAD = "%t = ttg.async_copy_global_to_local %ptrs, %buf ATTRS : PTRS -> MEMDESC"
_ASYNC_STORE = "%t = amdg.async_copy_local_to_global %buf, %ptrs ATTRS : MEMDESC -> PTRS"


def _run(tmp_path, op, *, per_thread, explicit_layout=None):
    attrs = "contiguity = 2 : i32"
    if explicit_layout is not None:
        attrs += f", utlx.buffer_layout = #{explicit_layout}"
    op = (op.replace("ATTRS", "{" + attrs + "}").replace(
        "PTRS", "tensor<512x!tt.ptr<f16>, #layout>").replace(
            "MEMDESC",
            "!ttg.memdesc<512xf16, #shared, #ttg.shared_memory, mutable>"))
    text = f"""
#layout = #ttg.blocked<{{sizePerThread = [{per_thread}], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}}>
#other = #ttg.blocked<{{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}}>
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx950"}} {{
  tt.func @check(%base: !tt.ptr<f16>, %off: tensor<512xi32, #layout>, %ptrs: tensor<512x!tt.ptr<f16>, #layout>) {{
    %buf = ttg.local_alloc : () -> !ttg.memdesc<512xf16, #shared, #ttg.shared_memory, mutable>
    {op}
    tt.return
  }}
}}
"""
    path = tmp_path / "contiguity.mlir"
    path.write_text(text)
    ctx = ir.context()
    ir.load_dialects(ctx)
    amd.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    pm = ir.pass_manager(ctx)
    passes.plugin.utlx_validate_amd_contiguity(pm, [])
    pm.run(mod, "utlx_validate_amd_contiguity")


@pytest.mark.parametrize(
    "op", [_BUFFER_LOAD, _BUFFER_TO_LOCAL, _ASYNC_LOAD, _ASYNC_STORE],
    ids=["buffer", "direct-to-lds", "async-in", "async-out"])
def test_rejects_split_group(tmp_path, capfd, op):
    # Two registers per lane, but they are 256 logical elements apart.
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _run(tmp_path, op, per_thread=1)
    assert "contiguity 2 exceeds final layout contiguity 1" in capfd.readouterr(
    ).err


@pytest.mark.parametrize(
    "op", [_BUFFER_LOAD, _BUFFER_TO_LOCAL, _ASYNC_LOAD, _ASYNC_STORE],
    ids=["buffer", "direct-to-lds", "async-in", "async-out"])
def test_accepts_contiguous_group(tmp_path, op):
    _run(tmp_path, op, per_thread=2)


def test_accepts_matching_author_layout(tmp_path):
    _run(tmp_path, _BUFFER_LOAD, per_thread=1, explicit_layout="layout")


def test_rejects_stale_author_layout(tmp_path, capfd):
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _run(tmp_path, _BUFFER_LOAD, per_thread=1, explicit_layout="other")
    assert "contiguity 2 exceeds final layout contiguity 1" in capfd.readouterr(
    ).err


def test_checks_before_amd_llvm_conversion(monkeypatch):
    calls = []
    monkeypatch.setattr(amd.passes.ttgpuir, "add_to_llvmir",
                        lambda *_: calls.append("convert"))
    monkeypatch.setattr(passes.plugin, "utlx_validate_amd_contiguity",
                        lambda *_: calls.append("validate"))
    monkeypatch.setattr(passes.plugin, "utlx_lower_rematerialized_range",
                        lambda *_: calls.append("ranges"))
    monkeypatch.setattr(passes.plugin, "utlx_lower_wave_vote",
                        lambda *_: calls.append("votes"))
    monkeypatch.setattr(passes.plugin, "utlx_contract_float_ops",
                        lambda *_: calls.append("contract"))
    custom_stages.wrap_amd_to_llvmir()
    custom_stages.wrap_amd_to_llvmir()
    amd.passes.ttgpuir.add_to_llvmir(object())
    assert calls == ["validate", "ranges", "convert", "votes", "contract"]
