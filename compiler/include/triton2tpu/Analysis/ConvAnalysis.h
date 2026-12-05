#pragma once
#include "triton2tpu/IR/Dialects.h"
#include "llvm/ADT/SmallVector.h"
#include <string>

namespace triton2tpu {
struct ConvContract {
  llvm::SmallVector<int64_t,4> input, weight, strides, pads;
  llvm::SmallVector<int64_t,2> dilations{1,1};
  std::string layout="NCHW", weightLayout="OIHW";
  int64_t group=1;
  int64_t grid = 0, block = 0;
  bool bias = true, disjoint = false, lowPrecision=false;
};
struct ConvProof {
  llvm::SmallVector<int64_t,4> output;
  int64_t checkedLanes = 0, productsPerIteration = 0, channelIterations = 1;
  bool loop = false;
};
mlir::LogicalResult analyzeConv(ttir::FuncOp fn, const ConvContract &contract, ConvProof &proof);
}
