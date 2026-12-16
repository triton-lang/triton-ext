cmake_minimum_required(VERSION 3.26)
project(ascend_npu_backend LANGUAGES CXX)

find_package(Python 3.11 REQUIRED COMPONENTS Interpreter Development.Module
             OPTIONAL_COMPONENTS Development.SABIModule)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec('triton').origin).parent)"
    OUTPUT_VARIABLE TRITON_WHEEL_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
            "import importlib.metadata; print(importlib.metadata.version('triton'))"
    OUTPUT_VARIABLE TRITON_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
if(NOT TRITON_VERSION STREQUAL "3.9.0")
    message(FATAL_ERROR "Ascend bindings require Triton 3.9.0; found ${TRITON_VERSION}")
endif()
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind 2.10.2 EXACT CONFIG REQUIRED)

set(LLVM_INSTALL_DIR "$ENV{LLVM_INSTALL_DIR}" CACHE PATH "Triton 3.9 LLVM b010a18d installation")
if(NOT EXISTS "${LLVM_INSTALL_DIR}/include/mlir/IR/Operation.h")
    message(FATAL_ERROR "Set LLVM_INSTALL_DIR to Triton 3.9's LLVM b010a18d headers")
endif()
find_library(TRITON_LIB NAMES triton PATHS "${TRITON_WHEEL_DIR}/_C" NO_DEFAULT_PATH REQUIRED)
add_library(triton_core SHARED IMPORTED)
set_target_properties(triton_core PROPERTIES IMPORTED_LOCATION "${TRITON_LIB}" IMPORTED_NO_SONAME TRUE)

# Nanobind shares Triton's MLIR types only when both modules use the same Python ABI.
execute_process(COMMAND "${Python_EXECUTABLE}" -c
    "from importlib.metadata import distribution; print('STABLE_ABI' if '-abi3-' in distribution('triton').read_text('WHEEL') else '')"
    OUTPUT_VARIABLE TRITON_NANOBIND_ABI OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
if(TRITON_NANOBIND_ABI AND NOT TARGET Python::SABIModule)
    message(FATAL_ERROR "Triton's abi3 wheel requires Python's stable ABI development module")
endif()
nanobind_add_module(_ascend_ir ${TRITON_NANOBIND_ABI} src/ascend_ir.cpp src/ProgramGridTransform.cpp)
target_include_directories(_ascend_ir SYSTEM PRIVATE "${LLVM_INSTALL_DIR}/include")
target_compile_features(_ascend_ir PRIVATE cxx_std_20)
target_link_libraries(_ascend_ir PRIVATE triton_core)
set_target_properties(_ascend_ir PROPERTIES INSTALL_RPATH "$ORIGIN/../triton/_C")
install(TARGETS _ascend_ir LIBRARY DESTINATION triton_ascend_backend)
