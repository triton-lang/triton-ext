"""Exercise external test selection without importing the fork or using a GPU."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

RUNNER = Path(
    __file__).resolve().parents[1] / "scripts/run-fbtriton-tlx-tests.sh"
LEGACY = "third_party/tlx/tutorials/testing/test_correctness.py"
RETAINED = (
    "python/test/unit/tlx_ops/test_addmm_sm90.py",
    "python/test/unit/tlx_ops/test_gdpa_sm100.py",
    "python/test/unit/language/test_tlx_layout_gfx950.py",
    "python/test/unit/language/test_tlx_amd_gfx950.py",
    "python/test/unit/language/test_tlx_amd_hip.py",
    "python/test/unit/language/test_tlx_amd_fa_bwd_gfx950.py",
    "python/test/unit/language/test_torchtlx_templates.py",
    "python/test/unit/language/test_torchtlx_fusions.py",
)


@pytest.mark.parametrize("has_legacy,missing_required", [(True, False),
                                                         (False, False),
                                                         (False, True)])
def test_select_external_tests(tmp_path, has_legacy, missing_required):
    source = tmp_path / "fbtriton checkout"
    python = tmp_path / "venv" / "bin" / "python"
    invocations = tmp_path / "pytests"
    paths = list(RETAINED)
    if has_legacy:
        paths.insert(paths.index(RETAINED[-2]), LEGACY)
    for path in paths:
        if missing_required and path == RETAINED[-1]:
            continue
        test = source / path
        test.parent.mkdir(parents=True, exist_ok=True)
        test.touch()

    python.parent.mkdir(parents=True)
    python.write_text(f"#!{sys.executable}\n" + """\
import os
from pathlib import Path
import sys

args = sys.argv[1:]
if args[0] == '-c':
    print('stub')
else:
    assert args[:2] == ['-m', 'pytest'] and '--collect-only' in args
    path = Path(args[2])
    with open(os.environ['TEST_INVOCATIONS'], 'a') as f:
        print(path.relative_to(os.environ['FBTRITON']), file=f)
    sys.exit(0 if path.is_file() else 4)
""")
    python.chmod(0o755)

    result = subprocess.run(
        ["bash", str(RUNNER), "--collect-only"],
        env=dict(os.environ,
                 FBTRITON=str(source),
                 VENV=str(python.parents[1]),
                 RESULTS=str(tmp_path / "results"),
                 TEST_INVOCATIONS=str(invocations)),
        capture_output=True,
        text=True,
        check=False,
    )

    assert invocations.read_text().splitlines() == paths
    assert result.returncode == int(missing_required), (result.stdout,
                                                        result.stderr)
