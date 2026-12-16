# Ascend NPU Backend for Triton

This out-of-tree plugin runs upstream Triton kernels on Ascend 950 (A5). Triton
produces TTIR, CANN's `bishengir-compile` compiles it into an NPU binary, and
the backend launches that binary on the current torch-npu stream. The compiler
and runtime are ported from [Triton-Ascend].

## Architecture

```text
backend/AscendNPU/
├── src/                          Native bindings for MLIR launch attributes
├── python/triton_ascend_backend/
│   ├── compiler.py               TTIR passes and bishengir-compile invocation
│   ├── driver.py                 Device selection and torch-npu streams
│   ├── launcher.py               Kernel arguments and CANN dispatch
│   └── utils.py                  Toolchain discovery
├── examples/                     Vector addition and fused softmax
└── test/                         Backend discovery and compiler handoff
```

## Scope

The backend supports `@triton.jit` kernels in `simt_only` mode.

**End-to-end Gluon support (TODO).** The frontend is ready and lowers
`@gluon.jit` kernels to TTGIR. We are developing a dedicated `bishengir-compile`
pipeline to compile that TTGIR into binaries for Ascend hardware and the CANN
simulator.

## Prerequisites

Tested on Ubuntu 24.04.1 LTS (x86-64) with CANN 9.3.0-beta.2. Activate a Python
3.11 environment with development headers. The build requires a C++20 compiler,
Make, curl, and tar. Run the commands from the repository root.

## Build the backend

Use the LLVM/MLIR headers that match the Triton wheel.
[Triton's LLVM pin][llvm-pin]

```bash
python -m pip install 'triton==3.9.0' 'nanobind==2.10.2' \
    'scikit-build-core>=0.10' 'cmake>=3.26' ninja pytest

llvm_package=llvm-b010a18d-ubuntu-x64-1
mkdir -p "$HOME/llvm-packages"
curl -fL "https://oaitriton.blob.core.windows.net/public/llvm-builds/$llvm_package.tar.gz" |
    tar -xz -C "$HOME/llvm-packages" "$llvm_package/include"
export LLVM_INSTALL_DIR="$HOME/llvm-packages/$llvm_package"

export WHEEL_DIR="$HOME/ascendnpu-build/triton-3.9.0-py311"
make -C backend/AscendNPU build
make -C backend/AscendNPU install
```

## Run the examples

Install the runtime packages in the same Python environment.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python -m pip install 'torch-npu==2.10.0.post2' 'numpy==1.26.4' PyYAML packaging \
    attrs decorator psutil scipy absl-py
```

Install the matching CANN Toolkit and Ascend 950 ops packages. For a user-local
installation, download the x86-64 installers and run the Toolkit installer
first. [CANN downloads][cann]

```bash
release=9.3.0.beta.2
CANN_ROOT="$HOME/Ascend"
mkdir -p "$CANN_ROOT"
bash "$HOME/Downloads/Ascend-cann-toolkit_${release}_linux-x86_64.run" \
    --full --install-path="$CANN_ROOT"
bash "$HOME/Downloads/Ascend-cann-950-ops_${release}_linux-x86_64.run" \
    --install --install-path="$CANN_ROOT"
```

In each new shell, activate the Python environment and source your CANN
installation.

```bash
python_scripts=$(python -c 'import sysconfig; print(sysconfig.get_path("scripts"))')
source "$HOME/Ascend/cann/set_env.sh"
export PATH="$python_scripts:$PATH"
export TRITON_DEFAULT_BACKEND=ascend_a5
```

### Run on Ascend hardware

On a host with an Ascend 950 and its driver, select a physical device from
`npu-smi info`. Replace `0` with the available device ID. Each example compares
its output with PyTorch and prints a pass message.

```bash
npu-smi info
export ASCEND_RT_VISIBLE_DEVICES=0
python backend/AscendNPU/examples/01-vector-add.py
python backend/AscendNPU/examples/02-fused-softmax.py
```

### Run with the CANN simulator

Install the simulator bundled with the Toolkit. Use functional mode (`pv`) for a
quick check, or omit `--sim_mode pv` for the default cycle-accurate mode.

```bash
unset ASCEND_RT_VISIBLE_DEVICES
python -m pip install --force-reinstall 'numpy==1.26.4' \
    "$ASCEND_HOME_PATH"/tools/simulator/bin/cannsim-*.whl
npusim record "python backend/AscendNPU/examples/01-vector-add.py" -s Ascend950 --sim_mode pv -o ./sim-output
npusim record "python backend/AscendNPU/examples/02-fused-softmax.py" -s Ascend950 --sim_mode pv -o ./sim-output
```

Both examples compare against PyTorch. A successful run prints
`Simulation SUCCESS`.

## Tests and debugging

Run the backend's CPU tests after installing the wheel.

```bash
make -C backend/AscendNPU test
```

To inspect a fresh compile, enable debugging and choose a dump directory.

```bash
TRITON_ALWAYS_COMPILE=1 TRITON_DEBUG=1 TRITON_DUMP_DIR="$PWD/triton-dump" \
    npusim record "python backend/AscendNPU/examples/01-vector-add.py" -s Ascend950 --sim_mode pv -o ./sim-output
```

The dump includes the input TTIR (`kernel.ttir.mlir`), compiler command, logs,
and compiled NPU object (`kernel.o`).

[cann]: https://www.hiascend.com/cann/download
[llvm-pin]: https://github.com/triton-lang/triton/blob/v3.9.0/cmake/llvm-info.json
[triton-ascend]: https://github.com/triton-lang/triton-ascend
