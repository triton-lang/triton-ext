"""Allocation-aware TDM descriptor assignment, without a GPU."""

import re

import pytest
import utlx_plugin  # noqa: F401
from triton._C.libtriton import amd, ir, passes

_DESC = "!tt.tensordesc<32x128xf16>"
_MEM = "!ttg.memdesc<32x128xf16, #pad16, #ttg.shared_memory, mutable>"
_PREFIX = """
#pad8 = #ttg.padded_shared<[128:+8] {order = [1, 0], shape = [32, 128]}>
#pad16 = #ttg.padded_shared<[128:+16] {order = [1, 0], shape = [32, 128]}>
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.target = "hip:gfx1250"} {
"""


def _run(tmp_path, body, *, upstream=False):
    path = tmp_path / "descriptor.mlir"
    path.write_text(_PREFIX + body + "\n}")
    ctx = ir.context()
    ir.load_dialects(ctx)
    amd.load_dialects(ctx)
    mod = ir.parse_mlir_module(str(path), ctx)
    pm = ir.pass_manager(ctx)
    if upstream:
        amd.passes.ttgpuir.add_optimize_descriptor_encoding(pm)
    else:
        passes.plugin.utlx_optimize_amd_descriptor_encoding(pm, [])
    pm.run(mod, "descriptor-layouts")
    return str(mod)


def _function(body, args=None):
    args = args or f"%a: {_DESC}, %b: {_DESC}, %condition: i1"
    return f"""
  tt.func public @test({args}) {{
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %buf = ttg.local_alloc : () -> {_MEM}
    {body}
    tt.return
  }}
"""


def _load(desc="%a", buf="%buf", mem=_MEM, token="%token"):
    return f"{token} = amdg.async_tdm_copy_global_to_local {desc} into {buf} : {_DESC} -> {mem}"


def _assert_pad16(text, count):
    alias = re.search(r"#(\w+) = #ttg.padded_shared<\[128:\+16\]",
                      text).group(1)
    assert text.count(f"!tt.tensordesc<32x128xf16, #{alias}>") >= count


def test_direct_argument(tmp_path):
    _assert_pad16(_run(tmp_path, _function(_load())), 2)


def test_fused_members_and_updates(tmp_path):
    mem8 = _MEM.replace("#pad16", "#pad8")
    body = f"""
    %buf8 = ttg.local_alloc : () -> {mem8}
    %a1 = amdg.update_tensor_descriptor %a add_offsets=[%c0, %c1] : {_DESC}
    %a2 = amdg.update_tensor_descriptor %a1 add_offsets=[%c0, %c1] : {_DESC}
    %token = amdg.async_tdm_fused_copy_global_to_local %b, %a2 into %buf8, %buf
      {{warp_used_hints = array<i32: 3, 12>}} : {_DESC}, {_DESC} -> {mem8}, {_MEM}
"""
    text = _run(tmp_path, _function(body))
    _assert_pad16(text, 4)
    alias8 = re.search(r"#(\w+) = #ttg.padded_shared<\[128:\+8\]",
                       text).group(1)
    assert f"!tt.tensordesc<32x128xf16, #{alias8}>" in text


@pytest.mark.parametrize("control", ["for", "if", "while"])
def test_control_flow(tmp_path, control):
    if control == "for":
        body = f"""
    %r = scf.for %i = %c0 to %c2 step %c1 iter_args(%d = %a) -> ({_DESC}) : i32 {{
      %next = amdg.update_tensor_descriptor %d add_offsets=[%c0, %c1] : {_DESC}
      {_load('%next')}
      scf.yield %next : {_DESC}
    }}
"""
    elif control == "if":
        body = f"""
    %r = scf.if %condition -> ({_DESC}) {{
      scf.yield %a : {_DESC}
    }} else {{
      scf.yield %b : {_DESC}
    }}
    {_load('%r')}
"""
    else:
        body = f"""
    %r = scf.while (%d = %a) : ({_DESC}) -> ({_DESC}) {{
      scf.condition(%condition) %d : {_DESC}
    }} do {{
    ^bb0(%iter: {_DESC}):
      %next = amdg.update_tensor_descriptor %iter add_offsets=[%c0, %c1] : {_DESC}
      {_load('%next')}
      scf.yield %next : {_DESC}
    }}
"""
    _assert_pad16(_run(tmp_path, _function(body)), 4)


def test_conflicting_users_rejected(tmp_path, capfd):
    mem8 = _MEM.replace("#pad16", "#pad8")
    body = f"""
    %buf8 = ttg.local_alloc : () -> {mem8}
    {_load()}
    {_load(buf='%buf8', mem=mem8, token='%other')}
"""
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _run(tmp_path, _function(body))
    assert "incompatible LDS allocation layouts" in capfd.readouterr().err


def test_fused_conflicting_members_rejected(tmp_path, capfd):
    mem8 = _MEM.replace("#pad16", "#pad8")
    body = f"""
    %buf8 = ttg.local_alloc : () -> {mem8}
    %token = amdg.async_tdm_fused_copy_global_to_local %a, %a into %buf8, %buf
      {{warp_used_hints = array<i32: 3, 12>}} : {_DESC}, {_DESC} -> {mem8}, {_MEM}
"""
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _run(tmp_path, _function(body))
    assert "incompatible LDS allocation layouts" in capfd.readouterr().err


def test_generic_descriptor_preserves_upstream_behavior(tmp_path):
    body = _function(f"""
    %v = tt.descriptor_load %a[%c0, %c0] : {_DESC} -> tensor<32x128xf16, #blocked>
    tt.descriptor_store %b[%c0, %c0], %v : {_DESC}, tensor<32x128xf16, #blocked>
""")
    assert _run(tmp_path, body) == _run(tmp_path, body, upstream=True)


def test_device_function_arguments_and_results(tmp_path):
    helper = f"""
  tt.func private @helper(%desc: {_DESC}) -> {_DESC} attributes {{noinline = true}} {{
    %buf = ttg.local_alloc : () -> {_MEM}
    {_load('%desc')}
    tt.return %desc : {_DESC}
  }}
"""
    caller = _function(
        f"%result = tt.call @helper(%a) : ({_DESC}) -> {_DESC}\n" +
        _load("%result"))
    _assert_pad16(_run(tmp_path, helper + caller), 7)


def test_store_uses_allocation(tmp_path):
    _assert_pad16(
        _run(
            tmp_path,
            _function(
                f"%token = amdg.async_tdm_copy_local_to_global %a from %buf : {_MEM} -> {_DESC}"
            )), 2)


def test_explicit_descriptor_is_preserved(tmp_path):
    # The existing +16 descriptor matches its allocation. Upstream assignment
    # used to replace it with +8 and fail verification.
    body = _function(_load()).replace(_DESC,
                                      "!tt.tensordesc<32x128xf16, #pad16>")
    _assert_pad16(_run(tmp_path, body), 2)


def test_while_permuted_descriptors(tmp_path):
    mem8 = _MEM.replace("#pad16", "#pad8")
    body = f"""
    %buf8 = ttg.local_alloc : () -> {mem8}
    %r:2 = scf.while (%d = %a, %e = %b) : ({_DESC}, {_DESC}) -> ({_DESC}, {_DESC}) {{
      scf.condition(%condition) %e, %d : {_DESC}, {_DESC}
    }} do {{
    ^bb0(%x: {_DESC}, %y: {_DESC}):
      {_load('%x')}
      {_load('%y', '%buf8', mem8, '%other')}
      scf.yield %y, %x : {_DESC}, {_DESC}
    }}
"""
    text = _run(tmp_path, _function(body))
    alias16 = re.search(r"#(\w+) = #ttg.padded_shared<\[128:\+16\]",
                        text).group(1)
    alias8 = re.search(r"#(\w+) = #ttg.padded_shared<\[128:\+8\]",
                       text).group(1)
    assert f"%arg0: !tt.tensordesc<32x128xf16, #{alias8}>" in text
    assert f"%arg1: !tt.tensordesc<32x128xf16, #{alias16}>" in text


@pytest.mark.parametrize("operation", ["gather", "scatter"])
def test_row_operations(tmp_path, operation):
    rows = "tensor<32xi32, #ttg.blocked<{sizePerThread = [32], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>>"
    direction = "to" if operation == "gather" else "from"
    body = f"""
    %rows = tt.make_range {{start = 0 : i32, end = 32 : i32}} : {rows}
    %token = amdg.async_tdm_{operation} %a[%rows] {direction} %buf : {rows}, {_MEM} -> {_DESC}
"""
    _assert_pad16(_run(tmp_path, _function(body)), 2)


def test_unsupported_allocation_keeps_final_verification(tmp_path, capfd):
    # Partitioned allocation support needs additional descriptor shape handling.
    # Until supported, assignment must fail verification instead of silently
    # giving this allocation a plain padded descriptor.
    body = _function(_load()).replace(
        "#pad16",
        "#ttg.partitioned_shared<{numPartitions = 2, numGroups = 1, partitionDim = 0, partitionLayout = #pad16}>"
    )
    with pytest.raises(RuntimeError, match="PassManager::run failed"):
        _run(tmp_path, body)
    assert "is inconsistent with the shared memory allocation layout" in capfd.readouterr(
    ).err
