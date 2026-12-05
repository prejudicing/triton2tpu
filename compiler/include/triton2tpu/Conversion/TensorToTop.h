#pragma once
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/JSON.h"
namespace triton2tpu {
struct TensorArgument {
  mlir::SmallVector<int64_t> shape;
  std::string dtype="float32",role="input";
  int64_t offset=0;
};
struct TensorContract {
  mlir::SmallVector<TensorArgument> arguments;
  mlir::SmallVector<int64_t> grid;
  bool finite=false,bf16Policy=false;
};
std::unique_ptr<mlir::Pass> createTensorToTopPass(TensorContract contract);
mlir::LogicalResult convertTensorRows(mlir::ModuleOp module, const TensorContract &contract);
void registerTensorConversionPass();
}
