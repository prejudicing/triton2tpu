#pragma once
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/JSON.h"

namespace triton2tpu {
// Invocation describes the pointer ABI, never the operator to recover.
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> compileKernel(
    mlir::MLIRContext &context, llvm::StringRef ttir,
    const llvm::json::Object &invocation, llvm::json::Object &report);
}
