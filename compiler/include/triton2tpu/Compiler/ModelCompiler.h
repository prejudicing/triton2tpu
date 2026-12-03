#pragma once
#include "mlir/IR/BuiltinOps.h"
#include "llvm/Support/JSON.h"

namespace triton2tpu {
struct ModelCompileOptions {
  std::string source,graph,dumpDirectory;
  llvm::SmallVector<std::string> outputs;
  bool finite=false;
};
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>> compileModel(
    mlir::MLIRContext &context,const ModelCompileOptions &options,llvm::json::Object &report);
}
