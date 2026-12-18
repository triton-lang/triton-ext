"""Test Blackwell template admission without compiling or launching a kernel."""

import pytest

pytest.importorskip("torch")
# The registry installs AMD fusion passes too, which import the external
# operator library. Set UTLX_TLX_OPS_ROOT to an fbtriton operator checkout.
pytest.importorskip("triton.tlx.ops")

from utlx_plugin.inductor.registry import BlackwellGemmWSConfigMixin as Config  # noqa: E402


def _variant(block_m, block_n, block_k, buffers, *, groups, splits):
    return {
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K": block_k,
        "NUM_SMEM_BUFFERS": buffers,
        "NUM_TMEM_BUFFERS": 1,
        "NUM_MMA_GROUPS": groups,
        "NUM_CTAS": 1,
        "EPILOGUE_SUBTILE": splits,
    }


def test_smem_tight_tile_can_use_direct_store():
    # The operands and margin fit, but adding the TMA staging buffer does not.
    assert Config._is_valid_config_with_margin(256, 256, 64, 3, 1, 2, 1, 4)
    kwargs = _variant(256, 256, 64, 3, groups=2, splits=4)
    assert list(Config._yield_tma_variants(kwargs)) == [{
        **kwargs,
        "TMA_EPILOGUE_STORE":
        0,
    }]


def test_tma_still_preferred_when_it_fits():
    kwargs = _variant(128, 128, 64, 2, groups=1, splits=2)
    assert list(Config._yield_tma_variants(kwargs)) == [{
        **kwargs,
        "TMA_EPILOGUE_STORE":
        1,
    }]


def test_required_shared_memory_is_not_waived():
    assert not Config._is_valid_config_with_margin(256, 256, 64, 4, 1, 2, 1, 4)
    assert not Config._is_valid_config_with_margin(256, 256, 64, 4, 1, 2, 2, 4)
    assert not Config._is_valid_config_with_margin(
        256, 256, 64, 3, 1, 2, 1, 4, split_k=2)
