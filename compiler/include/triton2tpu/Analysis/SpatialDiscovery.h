#pragma once
#include "triton2tpu/Analysis/ConvAnalysis.h"
#include "triton2tpu/Analysis/PoolAnalysis.h"
namespace triton2tpu {
// Geometry comes from typed address/mask SSA. Every returned candidate is then
// checked by the ordinary complete Conv/Pool semantic proof.
mlir::LogicalResult discoverConvGeometry(ttir::FuncOp fn, ConvContract &c,
                                        llvm::ArrayRef<int64_t> output);
mlir::LogicalResult discoverPoolGeometry(ttir::FuncOp fn, PoolContract &c,
                                        llvm::ArrayRef<int64_t> output);
}
