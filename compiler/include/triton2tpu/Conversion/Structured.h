#pragma once
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/Support/JSON.h"
namespace triton2tpu {
// The compiler invokes semantic recovery on a candidate clone before committing it.
mlir::LogicalResult convertRows(mlir::ModuleOp module, llvm::ArrayRef<int64_t> input,
    llvm::ArrayRef<int64_t> output, int64_t grid, int64_t block, bool finite);

// Upstream saveWeight names every top.None "NoneOp", independently of loc.
// A composed model must share the sentinel before official passes are entered.
inline void deduplicateNone(mlir::ModuleOp module) {
 mlir::Value none;mlir::SmallVector<mlir::Operation *> redundant;
 module.walk([&](mlir::Operation *op){if(op->getName().getStringRef()!="top.None")return;if(none){op->getResult(0).replaceAllUsesWith(none);redundant.push_back(op);}else none=op->getResult(0);});
 for(auto *op:redundant)op->erase();
}
inline bool requiresGlobalCodegen(mlir::ModuleOp module) {
 bool global=false;module.walk([&](mlir::Operation *op){global|=op->getName().getStringRef()=="top.CompareConst";});return global;
}
inline llvm::json::Array generatedConstants(mlir::ModuleOp module) {
 llvm::json::Array result;
 module.walk([&](mlir::Operation *op) {
  if(auto scalar=op->getAttrOfType<mlir::FloatAttr>("t2t.scalar_value")) {
   auto type=mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());llvm::json::Array shape;
   for(auto d:type.getShape())shape.push_back(d);
   result.push_back(llvm::json::Object{{"name",mlir::cast<mlir::NameLoc>(op->getLoc()).getName().str()},{"shape",std::move(shape)},{"value",scalar.getValueAsDouble()}});
  }
 });return result;
}
}
