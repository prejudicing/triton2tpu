#pragma once
#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"

namespace triton2tpu {
enum class IndexCode { Constant, Program, Lane, Channel, Add, Sub, Mul, Div, Rem, And, Or, Xor, Shl, ShrS, ShrU, Compare };
struct AffineIndex { int64_t base=0, coefficient=0; };
class IntegerProgram {
public:
  int add(IndexCode code,int a=-1,int b=-1,int64_t literal=0) {
    expressions.push_back({code,a,b,literal}); return expressions.size()-1;
  }
  size_t size() const { return expressions.size(); }
  mlir::LogicalResult evaluate(mlir::Operation *anchor,int64_t linear,int64_t block,int64_t channels,
                              llvm::SmallVectorImpl<AffineIndex> &values) const;
public:
  struct Expression { IndexCode code; int a,b; int64_t literal; };
  const Expression &get(int id) const { return expressions[id]; }
private:
  llvm::SmallVector<Expression> expressions;
};
}
