#pragma once
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/FunctionExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
namespace triton2tpu {
// Tensor identity comes from the caller's proven data flow; constants retain
// their actual source FP32 value. No host tensor values enter this analysis.
struct SelectValue { mlir::Value tensor; mlir::FloatAttr constant; };
struct SelectPlan {
  llvm::StringRef operation;
  mlir::SmallVector<mlir::Value,2> operands;
  mlir::FloatAttr scalar;
};
mlir::FailureOr<SelectPlan> analyzeSelect(mlir::arith::SelectOp select,
    llvm::function_ref<SelectValue(mlir::Value)> lookup, bool finite);
}
