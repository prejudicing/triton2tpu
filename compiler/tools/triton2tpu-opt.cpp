#include "triton2tpu/Conversion/Passes.h"
#include "triton2tpu/Conversion/TensorToTop.h"
#include "triton2tpu/IR/Dialects.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<triton2tpu::ttir::TTIRDialect, triton2tpu::top::TopDialect,
                  mlir::arith::ArithDialect,mlir::math::MathDialect, mlir::func::FuncDialect, mlir::scf::SCFDialect,mlir::tensor::TensorDialect>();
  triton2tpu::registerConversionPasses();triton2tpu::registerTensorConversionPass();triton2tpu::registerStructuredConversionPasses();triton2tpu::registerMatMulConversionPass();
  triton2tpu::registerConvConversionPass();
  triton2tpu::registerHeadConversionPasses();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Triton2TPU native compiler\n", registry));
}
