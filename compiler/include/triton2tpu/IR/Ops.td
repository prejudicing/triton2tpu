include "triton2tpu/IR/Dialects.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

class TTIR_Op<string name, list<Trait> traits = []> : Op<TTIR_Dialect, name, traits>;
def TTIR_FuncOp : TTIR_Op<"func", [IsolatedFromAbove]> {
  let arguments = (ins SymbolNameAttr:$sym_name, TypeAttr:$function_type);
  let regions = (region AnyRegion:$body);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}
def TTIR_ReturnOp : TTIR_Op<"return", [Terminator, Pure]> {
  let assemblyFormat = "attr-dict";
}
def TTIR_GetProgramIdOp : TTIR_Op<"get_program_id", [Pure]> {
  let arguments = (ins I32Attr:$axis);
  let results = (outs I32:$result);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}
def TTIR_MakeRangeOp : TTIR_Op<"make_range", [Pure]> {
  let arguments = (ins I32Attr:$start, I32Attr:$end);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}
def TTIR_SplatOp : TTIR_Op<"splat", [Pure]> {
  let arguments = (ins AnyType:$src);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
  let hasVerifier = 1;
}
def TTIR_AddPtrOp : TTIR_Op<"addptr", [Pure]> {
  let arguments = (ins AnyType:$ptr, AnyType:$offset);
  let results = (outs AnyType:$result);
  let builders = [];
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}
def TTIR_LoadOp : TTIR_Op<"load"> {
  let arguments = (ins AnyType:$ptr, AnyType:$mask, AnyType:$other);
  let results = (outs AnyRankedTensor:$result);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}
def TTIR_StoreOp : TTIR_Op<"store"> {
  let arguments = (ins AnyType:$ptr, AnyType:$value, AnyType:$mask);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

class Top_Op<string name, list<Trait> traits = []> : Op<Top_Dialect, name, traits>;
def Top_InputOp : Top_Op<"Input", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
}
class Top_BinaryOp<string name> : Top_Op<name, [Pure]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}
def Top_AddOp : Top_BinaryOp<"Add">;
def Top_SubOp : Top_BinaryOp<"Sub">;
def Top_MulOp : Top_BinaryOp<"Mul">;
class Top_ScalarOp<string name> : Top_Op<name, [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyRankedTensor:$input, F64Attr:$const_val);
  let results = (outs AnyRankedTensor:$result);
}
def Top_AddConstOp : Top_ScalarOp<"AddConst">;
def Top_SubConstOp : Top_ScalarOp<"SubConst">;
def Top_MulConstOp : Top_ScalarOp<"MulConst">;
def Top_CopyOp : Top_Op<"Copy", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyRankedTensor:$input, I64ArrayAttr:$shape,
                       I64ArrayAttr:$input_stride, I64ArrayAttr:$output_stride);
  let results = (outs AnyRankedTensor:$result);
}
def Top_ReluOp : Top_Op<"Relu", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
}
def Top_WeightOp : Top_Op<"Weight", [Pure]> {
  let results = (outs AnyRankedTensor:$result);
}
def Top_NoneOp : Top_Op<"None", [Pure]> {
  let results = (outs NoneType:$result);
}
def Top_ConvOp : Top_Op<"Conv", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input, AnyRankedTensor:$weight, AnyType:$bias,
      I64ArrayAttr:$kernel_shape, I64ArrayAttr:$strides, I64ArrayAttr:$pads,
      I64ArrayAttr:$dilations, I64Attr:$group);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}
class Top_PoolOp<string name> : Top_Op<name,[Pure]> {
  let arguments = (ins AnyRankedTensor:$input, I64ArrayAttr:$kernel_shape, I64ArrayAttr:$strides, I64ArrayAttr:$pads);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}
def Top_MaxPoolOp : Top_PoolOp<"MaxPool">;
def Top_AvgPoolOp : Top_PoolOp<"AvgPool">;
def Top_PermuteOp : Top_Op<"Permute",[Pure]> {
  let arguments = (ins AnyRankedTensor:$input,I64ArrayAttr:$order);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}
def Top_MatMulOp : Top_Op<"MatMul",[Pure]> {
  let arguments = (ins AnyRankedTensor:$left,AnyRankedTensor:$right,AnyRankedTensor:$bias);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}
def Top_ReshapeOp : Top_Op<"Reshape",[Pure]> {
  let arguments = (ins AnyRankedTensor:$input,I64ArrayAttr:$shape);
  let results = (outs AnyRankedTensor:$result);
  let hasVerifier = 1;
}
