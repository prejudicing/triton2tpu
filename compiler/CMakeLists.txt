cmake_minimum_required(VERSION 3.20)
project(Triton2TPU VERSION 0.2.0 LANGUAGES CXX C)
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
  lib/Conversion/TensorToTop.cpp lib/Analysis/SelectAnalysis.cpp lib/Conversion/MatMulToTop.cpp lib/Conversion/RowToTop.cpp lib/Conversion/TTIRConvToTop.cpp lib/Analysis/ConvAnalysis.cpp
  lib/Analysis/SpatialDiscovery.cpp lib/Analysis/IntegerProgram.cpp lib/Analysis/PoolAnalysis.cpp lib/Conversion/HeadToTop.cpp
  LINK_LIBS PUBLIC Triton2TPUIR MLIRArithDialect MLIRMathDialect MLIRFuncDialect MLIRSCFDialect MLIRTensorDialect MLIRPass MLIRTransforms)
add_executable(triton2tpu-opt tools/triton2tpu-opt.cpp)
target_link_libraries(triton2tpu-opt PRIVATE Triton2TPUConversion MLIROptLib)
add_mlir_library(Triton2TPUCompiler lib/Compiler/ModelCompiler.cpp lib/Compiler/KernelCompiler.cpp
  LINK_LIBS PUBLIC Triton2TPUConversion MLIRParser MLIRPass MLIRTensorDialect)
add_executable(triton2tpu-compile tools/triton2tpu-compile.cpp)
target_link_libraries(triton2tpu-compile PRIVATE Triton2TPUCompiler)

add_executable(triton2tpu-kernel tools/triton2tpu-kernel.cpp)
target_link_libraries(triton2tpu-kernel PRIVATE Triton2TPUCompiler)

set(TRITON2TPU_TESTS_DEFAULT OFF)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test/check.py")
  set(TRITON2TPU_TESTS_DEFAULT ON)
endif()
option(BUILD_TESTING "Build native compiler tests (development sources)" ${TRITON2TPU_TESTS_DEFAULT})
include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME ttir-to-top
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check.py
      $<TARGET_FILE:triton2tpu-opt> ${CMAKE_CURRENT_SOURCE_DIR}/test/Inputs)
  add_test(NAME pointwise-dag
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_pointwise_dag.py
      $<TARGET_FILE:triton2tpu-opt> ${CMAKE_CURRENT_SOURCE_DIR}/test/PointwiseDAGInputs)
  add_test(NAME pointwise-extended
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_pointwise_extended.py
      $<TARGET_FILE:triton2tpu-kernel> $<TARGET_FILE:triton2tpu-opt> ${CMAKE_CURRENT_SOURCE_DIR}/test/PointwiseExtendedInputs)
  add_test(NAME structured
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_structured.py
      $<TARGET_FILE:triton2tpu-kernel> ${CMAKE_CURRENT_SOURCE_DIR}/test/StructuredInputs $<TARGET_FILE:triton2tpu-opt>)
  add_test(NAME select
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_select.py
      $<TARGET_FILE:triton2tpu-kernel> $<TARGET_FILE:triton2tpu-opt> ${CMAKE_CURRENT_SOURCE_DIR}/test/SelectInputs)
  add_test(NAME ttir-conv-to-top
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_conv.py
      $<TARGET_FILE:triton2tpu-opt> ${CMAKE_CURRENT_SOURCE_DIR}/test/ConvInputs)
  add_test(NAME ttir-head-to-top
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_head.py
      $<TARGET_FILE:triton2tpu-opt> ${CMAKE_CURRENT_SOURCE_DIR}/test/HeadInputs)
  add_test(NAME model-compiler
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_model.py
      $<TARGET_FILE:triton2tpu-compile> ${CMAKE_CURRENT_SOURCE_DIR}/test/ModelInputs)
  add_test(NAME kernel-compiler
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_kernel.py
      $<TARGET_FILE:triton2tpu-kernel> ${CMAKE_CURRENT_SOURCE_DIR}/test)
  add_test(NAME tensor-upgrades
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_tensor.py
      $<TARGET_FILE:triton2tpu-kernel> ${CMAKE_CURRENT_SOURCE_DIR}/test/TensorInputs)
  add_test(NAME advanced-composition
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_advanced.py
      $<TARGET_FILE:triton2tpu-kernel> $<TARGET_FILE:triton2tpu-compile> ${CMAKE_CURRENT_SOURCE_DIR}/test/AdvancedInputs)
  add_test(NAME equivalent-forms
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_equivalence.py
      $<TARGET_FILE:triton2tpu-kernel> $<TARGET_FILE:triton2tpu-opt> ${CMAKE_CURRENT_SOURCE_DIR}/test/EquivalenceInputs)
  add_test(NAME axis-reductions
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/check_axis.py
      $<TARGET_FILE:triton2tpu-kernel> ${CMAKE_CURRENT_SOURCE_DIR}/test/AxisInputs)
  if(TRITON2TPU_ENABLE_ASAN)
    # The installed LLVM SDK is not ASan-instrumented: disable its mixed-build
    # bump-allocator poison annotations, retaining automatic heap UAF checking.
    set_tests_properties(ttir-to-top pointwise-dag pointwise-extended structured select ttir-conv-to-top ttir-head-to-top model-compiler kernel-compiler tensor-upgrades advanced-composition equivalent-forms axis-reductions
      PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0:allow_user_poisoning=0")
  endif()
endif()
install(TARGETS triton2tpu-opt triton2tpu-compile triton2tpu-kernel RUNTIME DESTINATION bin)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE
  ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  ${CMAKE_CURRENT_SOURCE_DIR}/../THIRD_PARTY_NOTICES.md
  DESTINATION share/triton2tpu)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../licenses/
  DESTINATION share/triton2tpu/licenses)
