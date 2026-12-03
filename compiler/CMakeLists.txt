cmake_minimum_required(VERSION 3.20)
project(Triton2TPU VERSION 0.1.0 LANGUAGES CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(TRITON2TPU_ENABLE_ASAN "Instrument native compiler code with AddressSanitizer" OFF)
if(TRITON2TPU_ENABLE_ASAN)
  add_compile_options(-fsanitize=address -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address)
endif()
find_package(MLIR REQUIRED CONFIG)
if(NOT LLVM_VERSION_MAJOR EQUAL 20)
  message(FATAL_ERROR "This bootstrap frontend is tested against LLVM/MLIR 20")
endif()
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include_directories(SYSTEM ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR})
add_definitions(${LLVM_DEFINITIONS})

set(LLVM_TARGET_DEFINITIONS include/triton2tpu/IR/Dialects.td)
foreach(dialect IN ITEMS tt top)
  mlir_tablegen(${dialect}Dialect.h.inc -gen-dialect-decls -dialect=${dialect})
  mlir_tablegen(${dialect}Dialect.cpp.inc -gen-dialect-defs -dialect=${dialect})
endforeach()
set(LLVM_TARGET_DEFINITIONS include/triton2tpu/IR/Ops.td)
mlir_tablegen(TTIROps.h.inc -gen-op-decls -op-include-regex=tt.*)
mlir_tablegen(TTIROps.cpp.inc -gen-op-defs -op-include-regex=tt.*)
mlir_tablegen(TopOps.h.inc -gen-op-decls -op-include-regex=top.*)
mlir_tablegen(TopOps.cpp.inc -gen-op-defs -op-include-regex=top.*)
add_public_tablegen_target(Triton2TPUOpsIncGen)

add_mlir_dialect_library(Triton2TPUIR lib/IR/Dialects.cpp
  DEPENDS Triton2TPUOpsIncGen
  LINK_LIBS PUBLIC MLIRIR MLIRSideEffectInterfaces)
add_mlir_conversion_library(Triton2TPUConversion lib/Conversion/TTIRToTop.cpp
  lib/Conversion/TTIRConvToTop.cpp lib/Analysis/ConvAnalysis.cpp
  lib/Analysis/IntegerProgram.cpp lib/Analysis/PoolAnalysis.cpp lib/Conversion/HeadToTop.cpp
  LINK_LIBS PUBLIC Triton2TPUIR MLIRArithDialect MLIRFuncDialect MLIRSCFDialect MLIRTensorDialect MLIRPass MLIRTransforms)
add_executable(triton2tpu-opt tools/triton2tpu-opt.cpp)
target_link_libraries(triton2tpu-opt PRIVATE Triton2TPUConversion MLIROptLib)
add_mlir_library(Triton2TPUCompiler lib/Compiler/ModelCompiler.cpp lib/Compiler/KernelCompiler.cpp
  LINK_LIBS PUBLIC Triton2TPUConversion MLIRParser MLIRPass MLIRTensorDialect)
add_executable(triton2tpu-compile tools/triton2tpu-compile.cpp)
target_link_libraries(triton2tpu-compile PRIVATE Triton2TPUCompiler)

add_executable(triton2tpu-kernel tools/triton2tpu-kernel.cpp)
target_link_libraries(triton2tpu-kernel PRIVATE Triton2TPUCompiler)

install(TARGETS triton2tpu-opt triton2tpu-compile triton2tpu-kernel RUNTIME DESTINATION bin)
