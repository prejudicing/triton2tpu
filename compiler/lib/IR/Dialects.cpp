#include "triton2tpu/IR/Dialects.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;

namespace triton2tpu::ttir::detail {
struct PointerStorage : TypeStorage {
  using KeyTy = Type;
  explicit PointerStorage(Type pointee) : pointee(pointee) {}
  bool operator==(const KeyTy &key) const { return pointee == key; }
  static PointerStorage *construct(TypeStorageAllocator &a, const KeyTy &key) {
    return new (a.allocate<PointerStorage>()) PointerStorage(key);
  }
  Type pointee;
};
}

#include "ttDialect.cpp.inc"
#include "topDialect.cpp.inc"

using namespace triton2tpu;
ttir::PointerType ttir::PointerType::get(MLIRContext *c, Type t) { return Base::get(c, t); }
Type ttir::PointerType::getPointee() const { return getImpl()->pointee; }
void ttir::TTIRDialect::initialize() {
  addTypes<ttir::PointerType>();
  addOperations<ttir::FuncOp, ttir::ReturnOp, ttir::GetProgramIdOp,
                ttir::MakeRangeOp, ttir::SplatOp, ttir::AddPtrOp, ttir::LoadOp, ttir::StoreOp>();
}
Type ttir::TTIRDialect::parseType(DialectAsmParser &p) const {
  Type pointee;
  if (p.parseKeyword("ptr") || p.parseLess() || p.parseType(pointee) || p.parseGreater())
    return {};
  return ttir::PointerType::get(getContext(), pointee);
}
void ttir::TTIRDialect::printType(Type t, DialectAsmPrinter &p) const {
  p << "ptr<" << cast<ttir::PointerType>(t).getPointee() << ">";
}
void top::TopDialect::initialize() {
  addOperations<top::InputOp, top::AddOp, top::SubOp, top::MulOp, top::ReluOp,
                top::AddConstOp, top::SubConstOp, top::MulConstOp, top::CopyOp,
                top::WeightOp, top::NoneOp, top::ConvOp,top::MaxPoolOp,top::AvgPoolOp,
                top::PermuteOp,top::MatMulOp,top::ReshapeOp>();
}

ParseResult ttir::FuncOp::parse(OpAsmParser &p, OperationState &s) {
  StringRef visibility;
  if (succeeded(p.parseOptionalKeyword(&visibility, {"public", "private", "nested"})))
    s.addAttribute("sym_visibility", p.getBuilder().getStringAttr(visibility));
  StringAttr name;
  SmallVector<OpAsmParser::Argument> args;
  if (p.parseSymbolName(name, "sym_name", s.attributes) ||
      p.parseArgumentList(args, OpAsmParser::Delimiter::Paren, true, true) ||
      p.parseOptionalAttrDictWithKeyword(s.attributes))
    return failure();
  SmallVector<Type> types;
  SmallVector<Attribute> attrs;
  for (auto &a : args) {
    types.push_back(a.type);
    attrs.push_back(a.attrs ? a.attrs : p.getBuilder().getDictionaryAttr({}));
  }
  s.addAttribute("function_type", TypeAttr::get(p.getBuilder().getFunctionType(types, {})));
  s.addAttribute("arg_attrs", p.getBuilder().getArrayAttr(attrs));
  return p.parseRegion(*s.addRegion(), args);
}
void ttir::FuncOp::print(OpAsmPrinter &p) {
  p << " ";
  p.printSymbolName(getSymName());
  p << "(";
  auto attrs = (*this)->getAttrOfType<ArrayAttr>("arg_attrs");
  llvm::interleaveComma(getBody().front().getArguments(), p, [&](BlockArgument arg) {
    auto dict = attrs ? cast<DictionaryAttr>(attrs[arg.getArgNumber()]) : DictionaryAttr();
    p.printRegionArgument(arg, dict ? dict.getValue() : ArrayRef<NamedAttribute>{});
  });
  p << ")";
  p.printOptionalAttrDictWithKeyword((*this)->getAttrs(), {"sym_name","function_type","arg_attrs"});
  p << " ";
  p.printRegion(getBody(), false);
}
ParseResult ttir::GetProgramIdOp::parse(OpAsmParser &p, OperationState &s) {
  StringRef axis;
  Type type;
  if (p.parseKeyword(&axis) || p.parseColonType(type)) return failure();
  auto i = llvm::StringSwitch<int>(axis).Case("x", 0).Case("y", 1).Case("z", 2).Default(-1);
  if (i < 0) return p.emitError(p.getCurrentLocation(), "expected x/y/z axis");
  s.addAttribute("axis", p.getBuilder().getI32IntegerAttr(i));
  s.addTypes(type);
  return success();
}
void ttir::GetProgramIdOp::print(OpAsmPrinter &p) {
  p << " " << StringRef("xyz").substr(getAxis(),1) << " : " << getResult().getType();
}
ParseResult ttir::AddPtrOp::parse(OpAsmParser &p, OperationState &s) {
  OpAsmParser::UnresolvedOperand ptr, offset;
  Type ptrType, offsetType;
  if (p.parseOperand(ptr) || p.parseComma() || p.parseOperand(offset) ||
      p.parseOptionalAttrDict(s.attributes) || p.parseColonType(ptrType) ||
      p.parseComma() || p.parseType(offsetType) ||
      p.resolveOperand(ptr, ptrType, s.operands) || p.resolveOperand(offset, offsetType, s.operands))
    return failure();
  s.addTypes(ptrType);
  return success();
}
void ttir::AddPtrOp::print(OpAsmPrinter &p) {
  p << " " << getPtr() << ", " << getOffset();
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getPtr().getType() << ", " << getOffset().getType();
}
ParseResult ttir::LoadOp::parse(OpAsmParser &p, OperationState &s) {
  SmallVector<OpAsmParser::UnresolvedOperand> operands;
  Type ptrType;
  if (p.parseOperandList(operands, 3) || p.parseOptionalAttrDict(s.attributes) || p.parseColonType(ptrType))
    return failure();
  auto tensor = dyn_cast<RankedTensorType>(ptrType);
  auto pointer = tensor ? dyn_cast<ttir::PointerType>(tensor.getElementType()) : ttir::PointerType();
  if (!pointer) return p.emitError(p.getCurrentLocation(), "expected tensor of tt.ptr");
  auto valueType = RankedTensorType::get(tensor.getShape(), pointer.getPointee());
  auto maskType = RankedTensorType::get(tensor.getShape(), p.getBuilder().getI1Type());
  if (p.resolveOperand(operands[0], ptrType, s.operands) ||
      p.resolveOperand(operands[1], maskType, s.operands) ||
      p.resolveOperand(operands[2], valueType, s.operands)) return failure();
  s.addTypes(valueType);
  return success();
}
void ttir::LoadOp::print(OpAsmPrinter &p) {
  p << " " << getPtr() << ", " << getMask() << ", " << getOther();
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getPtr().getType();
}
ParseResult ttir::StoreOp::parse(OpAsmParser &p, OperationState &s) {
  SmallVector<OpAsmParser::UnresolvedOperand> operands;
  Type ptrType;
  if (p.parseOperandList(operands, 3) || p.parseOptionalAttrDict(s.attributes) || p.parseColonType(ptrType))
    return failure();
  auto tensor = dyn_cast<RankedTensorType>(ptrType);
  auto pointer = tensor ? dyn_cast<ttir::PointerType>(tensor.getElementType()) : ttir::PointerType();
  if (!pointer) return p.emitError(p.getCurrentLocation(), "expected tensor of tt.ptr");
  auto valueType = RankedTensorType::get(tensor.getShape(), pointer.getPointee());
  auto maskType = RankedTensorType::get(tensor.getShape(), p.getBuilder().getI1Type());
  return failure(p.resolveOperand(operands[0], ptrType, s.operands) ||
                 p.resolveOperand(operands[1], valueType, s.operands) ||
                 p.resolveOperand(operands[2], maskType, s.operands));
}
void ttir::StoreOp::print(OpAsmPrinter &p) {
  p << " " << getPtr() << ", " << getValue() << ", " << getMask();
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getPtr().getType();
}
LogicalResult ttir::FuncOp::verify() {
  auto type = dyn_cast<FunctionType>(getFunctionType());
  if (!type || type.getNumResults() || !llvm::hasSingleElement(getBody()) ||
      !llvm::equal(type.getInputs(), getBody().front().getArgumentTypes()) ||
      getBody().front().empty() ||
      !isa<ttir::ReturnOp>(getBody().front().getTerminator()))
    return emitOpError("requires one void function block with matching argument types and tt.return");
  return success();
}
LogicalResult ttir::GetProgramIdOp::verify() {
  if (getAxis() < 0 || getAxis() > 2) return emitOpError("axis must be 0, 1, or 2");
  return success();
}
LogicalResult ttir::SplatOp::verify() {
  if (getSrc().getType() != getResult().getType().getElementType())
    return emitOpError("result element type must match the scalar operand");
  return success();
}
LogicalResult ttir::MakeRangeOp::verify() {
  auto type=getResult().getType();
  if(type.getRank()!=1 || !type.getElementType().isInteger(32) || getEnd()<=getStart() ||
      type.getDimSize(0)!=static_cast<int64_t>(getEnd())-getStart()) return emitOpError("requires an i32 vector matching end-start");
  return success();
}
LogicalResult ttir::AddPtrOp::verify() {
  if (isa<ttir::PointerType>(getPtr().getType()) && getOffset().getType().isInteger(32) &&
      getResult().getType() == getPtr().getType()) return success();
  auto ptr = dyn_cast<RankedTensorType>(getPtr().getType());
  auto index = dyn_cast<RankedTensorType>(getOffset().getType());
  if (!ptr || !index || !isa<ttir::PointerType>(ptr.getElementType()) ||
      !index.getElementType().isInteger(32) || ptr.getShape() != index.getShape() ||
      getResult().getType() != ptr)
    return emitOpError("requires pointer/index tensors with matching shapes and an unchanged pointer result type");
  return success();
}
static LogicalResult verifyMemory(Operation *op, Value ptr, Value value, Value mask) {
  auto tensor = dyn_cast<RankedTensorType>(ptr.getType());
  auto pointer = tensor ? dyn_cast<ttir::PointerType>(tensor.getElementType()) : ttir::PointerType();
  if (!pointer || value.getType() != RankedTensorType::get(tensor.getShape(), pointer.getPointee()) ||
      mask.getType() != RankedTensorType::get(tensor.getShape(), IntegerType::get(op->getContext(),1)))
    return op->emitOpError("requires matching pointer/value/mask tensor types");
  return success();
}
LogicalResult ttir::LoadOp::verify() {
  if (getOther().getType() != getResult().getType()) return emitOpError("other/result types must match");
  return verifyMemory(*this, getPtr(), getResult(), getMask());
}
LogicalResult ttir::StoreOp::verify() { return verifyMemory(*this, getPtr(), getValue(), getMask()); }
static LogicalResult verifyBinary(Operation *op) {
  if (op->getNumOperands() != 2) return op->emitOpError("requires exactly two inputs in this subset");
  for (auto v : op->getOperands())
    if (v.getType() != op->getResult(0).getType()) return op->emitOpError("requires identical input/output shapes");
  return success();
}
LogicalResult top::AddOp::verify() { return verifyBinary(*this); }
LogicalResult top::SubOp::verify() { return verifyBinary(*this); }
LogicalResult top::MulOp::verify() { return verifyBinary(*this); }
LogicalResult top::ConvOp::verify() {
  auto x = getInput().getType(), w = getWeight().getType(), y = getResult().getType();
  if (x.getRank() != 4 || w.getRank() != 4 || y.getRank() != 4 ||
      !x.hasStaticShape() || !w.hasStaticShape() || !y.hasStaticShape() ||
      !x.getElementType().isF32() || w.getElementType() != x.getElementType() ||
      y.getElementType() != x.getElementType() || x.getDimSize(1) != w.getDimSize(1) ||
      y.getDimSize(0) != x.getDimSize(0) || y.getDimSize(1) != w.getDimSize(0) ||
      getKernelShape().size() != 2 || getStrides().size() != 2 ||
      getPads().size() != 4 || getDilations().size() != 2 || getGroup() != 1)
    return emitOpError("requires consistent static NCHW/OIHW FP32 shapes and group1 attributes");
  for (unsigned i = 0; i < 2; ++i) {
    auto k = cast<IntegerAttr>(getKernelShape()[i]).getInt();
    auto s = cast<IntegerAttr>(getStrides()[i]).getInt();
    auto d = cast<IntegerAttr>(getDilations()[i]).getInt();
    __int128 p = static_cast<__int128>(cast<IntegerAttr>(getPads()[i]).getInt()) + cast<IntegerAttr>(getPads()[i+2]).getInt();
    if (k != w.getDimSize(i+2) || s <= 0 || d != 1 ||
        y.getDimSize(i+2) != (x.getDimSize(i+2)+p-k)/s+1)
      return emitOpError("kernel/stride/padding attributes disagree with the tensor shapes");
  }
  if (!isa<NoneType>(getBias().getType()) &&
      getBias().getType() != RankedTensorType::get({w.getDimSize(0)}, x.getElementType()))
    return emitOpError("bias must be none or FP32 [Cout]");
  return success();
}

static LogicalResult verifyPool(Operation *op, RankedTensorType x, RankedTensorType y,
                                ArrayAttr kernel,ArrayAttr strides,ArrayAttr pads) {
  if(x.getRank()!=4 || y.getRank()!=4 || !x.hasStaticShape() || !y.hasStaticShape() ||
     !x.getElementType().isF32() || y.getElementType()!=x.getElementType() ||
     x.getDimSize(0)!=y.getDimSize(0) || x.getDimSize(1)!=y.getDimSize(1) ||
     kernel.size()!=2 || strides.size()!=2 || pads.size()!=4) return op->emitOpError("inconsistent Pool types/attributes");
  for(unsigned i=0;i<2;++i) {
    auto k=cast<IntegerAttr>(kernel[i]).getInt(),s=cast<IntegerAttr>(strides[i]).getInt();
    __int128 extent=static_cast<__int128>(x.getDimSize(i+2))+cast<IntegerAttr>(pads[i]).getInt()+cast<IntegerAttr>(pads[i+2]).getInt()-k;
    if(k<=0 || s<=0 || extent<0 || y.getDimSize(i+2)!=extent/s+1) return op->emitOpError("incorrect Pool output shape");
  }
  return success();
}
LogicalResult top::MaxPoolOp::verify() { return verifyPool(*this,getInput().getType(),getResult().getType(),getKernelShape(),getStrides(),getPads()); }
LogicalResult top::AvgPoolOp::verify() { return verifyPool(*this,getInput().getType(),getResult().getType(),getKernelShape(),getStrides(),getPads()); }
LogicalResult top::PermuteOp::verify() {
  auto x=getInput().getType(),y=getResult().getType();
  if(!x.hasStaticShape() || !y.hasStaticShape() || x.getRank()!=y.getRank() || getOrder().size()!=static_cast<size_t>(x.getRank()) || x.getElementType()!=y.getElementType()) return emitOpError("inconsistent Permute types");
  SmallVector<bool> seen(x.getRank(),false);
  for(auto [i,a]:llvm::enumerate(getOrder())) {
    int64_t axis=cast<IntegerAttr>(a).getInt();
    if(axis<0 || axis>=x.getRank() || seen[axis] || y.getDimSize(i)!=x.getDimSize(axis)) return emitOpError("invalid permutation");
    seen[axis]=true;
  }
  return success();
}
LogicalResult top::MatMulOp::verify() {
  auto a=getLeft().getType(),b=getRight().getType(),y=getResult().getType(),bias=getBias().getType();
  if(a.getRank()!=2 || b.getRank()!=2 || y.getRank()!=2 || bias.getRank()!=1 ||
     !a.hasStaticShape() || !b.hasStaticShape() || !y.hasStaticShape() || !bias.hasStaticShape() ||
     !a.getElementType().isF32() || b.getElementType()!=a.getElementType() || y.getElementType()!=a.getElementType() || bias.getElementType()!=a.getElementType() ||
     a.getDimSize(1)!=b.getDimSize(0) || y.getDimSize(0)!=a.getDimSize(0) || y.getDimSize(1)!=b.getDimSize(1) || bias.getDimSize(0)!=b.getDimSize(1)) return emitOpError("requires FP32 [M,K] x [K,N] + [N] -> [M,N]");
  return success();
}
LogicalResult top::ReshapeOp::verify() {
  auto x=getInput().getType(),y=getResult().getType();
  if(!x.hasStaticShape() || !y.hasStaticShape() || x.getElementType()!=y.getElementType() || getShape().size()!=static_cast<size_t>(y.getRank())) return emitOpError("inconsistent reshape types");
  __int128 before=1,after=1;
  for(int64_t d:x.getShape()) { if(d<=0 || d>INT32_MAX) return emitOpError("invalid static extent"); before*=d; if(before>INT32_MAX)return emitOpError("reshape exceeds supported i32 element count"); }
  for(auto [i,d]:llvm::enumerate(y.getShape())) { if(d<=0 || d>INT32_MAX || cast<IntegerAttr>(getShape()[i]).getInt()!=d)return emitOpError("shape attribute mismatch"); after*=d;if(after>INT32_MAX)return emitOpError("reshape exceeds supported i32 element count"); }
  if(before!=after) return emitOpError("reshape changes element count");
  return success();
}

#define GET_OP_CLASSES
#include "TTIROps.cpp.inc"
#define GET_OP_CLASSES
#include "TopOps.cpp.inc"
