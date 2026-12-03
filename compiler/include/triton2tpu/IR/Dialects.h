#pragma once
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "ttDialect.h.inc"
#include "topDialect.h.inc"

namespace triton2tpu::ttir {
namespace detail {
struct PointerStorage;
}
class PointerType : public mlir::Type::TypeBase<PointerType, mlir::Type, detail::PointerStorage> {
public:
  using Base::Base;
  static constexpr llvm::StringLiteral name = "tt.ptr";
  static PointerType get(mlir::MLIRContext *context, mlir::Type pointee);
  mlir::Type getPointee() const;
};
}
#define GET_OP_CLASSES
#include "TTIROps.h.inc"
#define GET_OP_CLASSES
#include "TopOps.h.inc"
