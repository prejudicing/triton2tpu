#pragma once
#include "triton2tpu/IR/Dialects.h"
namespace triton2tpu {
struct PoolContract {
  llvm::SmallVector<int64_t,4> input,kernel,strides,pads;
  int64_t grid=0,block=0;
  bool disjoint=false,finite=false,lowPrecision=false;
};
struct PoolProof {
  llvm::SmallVector<int64_t,4> output;
  bool average=false;
};
mlir::LogicalResult analyzePool(ttir::FuncOp fn,const PoolContract &contract,PoolProof &proof);
}
