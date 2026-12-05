#include "triton2tpu/Conversion/TensorToTop.h"
#include "triton2tpu/IR/Dialects.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Diagnostics.h"
#include <cmath>
#include <limits>
#include <optional>
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringExtras.h"
#include <map>
#include <numeric>
#include <set>
using namespace mlir;
namespace triton2tpu { namespace {
using Shape=SmallVector<int64_t>;
int64_t count(ArrayRef<int64_t> s){return std::accumulate(s.begin(),s.end(),int64_t(1),std::multiplies<int64_t>());}
Shape dims(Type t){if(auto r=dyn_cast<RankedTensorType>(t))return Shape(r.getShape());return {};}
Shape coordinates(int64_t index,ArrayRef<int64_t> shape){Shape out(shape.size());for(int i=shape.size()-1;i>=0;--i){out[i]=index%shape[i];index/=shape[i];}return out;}
int64_t linear(ArrayRef<int64_t> c,ArrayRef<int64_t> shape){int64_t n=0;for(unsigned i=0;i<c.size();++i)n=n*shape[i]+c[i];return n;}
struct Atom {int64_t value=0;int argument=-1;};
struct Point {int64_t program=0,lane=0;};
struct Lift {
 ModuleOp module;TensorContract contract;ttir::FuncOp source;OpBuilder b;
 func::FuncOp main;Shape output;int64_t total=0;unsigned ordinal=0;
 SmallVector<Value> inputs;SmallVector<Point> points;
 llvm::DenseMap<Value,bool> runtime;
 std::map<std::tuple<int64_t,void*,int64_t>,Atom> integers;
 std::map<std::pair<void*,std::vector<int64_t>>,Value> graph;
 bool bad=false;
 Lift(ModuleOp m,TensorContract c):module(m),contract(std::move(c)),source(*m.getOps<ttir::FuncOp>().begin()),b(m.getContext()){}
 LogicalResult fail(Operation *op,const Twine &why){bad=true;return op->emitError("tensor semantics: ")<<why;}
 Value emit(StringRef name,ValueRange args,ArrayRef<int64_t> shape,ArrayRef<NamedAttribute> attrs={}) {
  OperationState s(NameLoc::get(b.getStringAttr("tensor_"+std::to_string(ordinal++))),name);
  s.addOperands(args);s.addTypes(RankedTensorType::get(shape,b.getF32Type()));s.addAttributes(attrs);return b.create(s)->getResult(0);
 }
 NamedAttribute attr(StringRef n,Attribute v){return b.getNamedAttr(n,v);}
 Value reshape(Value v,ArrayRef<int64_t> shape){if(cast<RankedTensorType>(v.getType()).getShape()==shape)return v;return emit("top.Reshape",v,shape,{attr("shape",b.getI64ArrayAttr(shape))});}
 Value scalar(double x){
  Shape shape(output.size(),1);auto v=emit("top.Weight",{},shape,{attr("t2t.scalar_value",b.getF32FloatAttr(x))});return v;
 }
 Value slice(Value v,ArrayRef<int64_t> begin,ArrayRef<int64_t> step,ArrayRef<int64_t> end,ArrayRef<int64_t> shape){
  OperationState none(source.getLoc(),"top.None");none.addTypes(b.getNoneType());Value n=b.create(none)->getResult(0);
  Shape contiguousStep(step.size(),1),span;for(unsigned i=0;i<step.size();++i)span.push_back(end[i]-begin[i]);
  auto part=emit("top.Slice",{v,n,n,n},span,{attr("offset",b.getI64ArrayAttr(begin)),attr("steps",b.getI64ArrayAttr(contiguousStep)),attr("ends",b.getI64ArrayAttr(end))});
  int64_t size=count(shape);
  return emit("top.Copy",part,shape,{attr("shape",b.getI64ArrayAttr({1,1,1,size})),attr("input_stride",b.getI64ArrayAttr({size,size,size,step.back()})),attr("output_stride",b.getI64ArrayAttr({size,size,size,1}))});
 }
 Value tile(Value v,ArrayRef<int64_t> shape){auto in=cast<RankedTensorType>(v.getType()).getShape();if(in==shape)return v;Shape factors;for(unsigned i=0;i<shape.size();++i)factors.push_back(shape[i]/in[i]);auto t=emit("top.Tile",v,shape,{attr("tile",b.getI64ArrayAttr(factors))});int64_t n=count(shape);return emit("top.Copy",t,shape,{attr("shape",b.getI64ArrayAttr({1,1,1,n})),attr("input_stride",b.getI64ArrayAttr({n,n,n,1})),attr("output_stride",b.getI64ArrayAttr({n,n,n,1}))});}
 bool dynamic(Value v){
  auto it=runtime.find(v);if(it!=runtime.end())return it->second;
  auto *op=v.getDefiningOp();bool yes=false;
  if(op) {yes=isa<ttir::LoadOp>(op);for(Value a:op->getOperands())yes|=dynamic(a);}
  runtime[v]=yes;return yes;
 }
 // Transform a local tensor coordinate through actual TTIR shape operations.
 int64_t project(Operation *op,int64_t lane){
  Shape result=dims(op->getResult(0).getType()),input=dims(op->getOperand(0).getType());
  if(isa<ttir::SplatOp>(op))return 0;
  if(isa<ttir::ReshapeOp>(op)) {if(cast<RankedTensorType>(op->getOperand(0).getType()).getElementType()!=cast<RankedTensorType>(op->getResult(0).getType()).getElementType())(void)fail(op,"reshape must preserve element types");if(count(input)!=count(result))(void)fail(op,"reshape changes element count");return lane;}
  if(isa<ttir::TransOp,ttir::ReshapeOp>(op) && cast<RankedTensorType>(op->getOperand(0).getType()).getElementType()!=cast<RankedTensorType>(op->getResult(0).getType()).getElementType())(void)fail(op,"layout transforms must preserve element types");
  auto c=coordinates(lane,result);
  if(auto e=dyn_cast<ttir::ExpandDimsOp>(op)) {
   int axis=e.getAxis();if(axis<0 || axis>=int(result.size()) || result[axis]!=1 || result.size()!=input.size()+1){(void)fail(op,"invalid expand dimensions");return 0;}
   c.erase(c.begin()+axis);if(Shape(result.begin(),result.end())==input){(void)fail(op,"invalid expand rank");return 0;}
   Shape expected=input;expected.insert(expected.begin()+axis,1);if(expected!=result)(void)fail(op,"expand shape mismatch");
  } else if(isa<ttir::BroadcastOp>(op)) {
   if(input.size()!=result.size()){(void)fail(op,"broadcast rank mismatch");return 0;}
   for(unsigned i=0;i<input.size();++i){if(input[i]!=1 && input[i]!=result[i])(void)fail(op,"broadcast extent mismatch");if(input[i]==1)c[i]=0;}
  } else if(auto t=dyn_cast<ttir::TransOp>(op)) {
   Shape before(input.size(),-1);auto order=t.getOrder();
   if(order.size()!=input.size() || result.size()!=input.size()){(void)fail(op,"transpose rank mismatch");return 0;}
   for(auto [i,a]:llvm::enumerate(order)){if(a<0 || a>=int(input.size()) || before[a]!=-1 || result[i]!=input[a]){(void)fail(op,"invalid transpose permutation");return 0;}before[a]=c[i];}c=before;
  }
  return linear(c,input);
 }
 Atom integer(Value v,int64_t lane,int64_t program){
  auto key=std::make_tuple(program,v.getAsOpaquePointer(),lane);auto found=integers.find(key);if(found!=integers.end())return found->second;
  Atom out;auto *op=v.getDefiningOp();
  if(auto a=dyn_cast<BlockArgument>(v)){out.argument=a.getArgNumber();out.value=contract.arguments[out.argument].offset;}
  else if(dynamic(v)){(void)fail(op,"data-dependent address or store mask is unsupported");}
  else if(auto k=dyn_cast<arith::ConstantOp>(op)) {
   if(auto d=dyn_cast<DenseIntElementsAttr>(k.getValue()))out.value=d.getElementType().isInteger(1)?d.getValues<APInt>()[d.isSplat()?0:lane].getZExtValue():d.getValues<APInt>()[d.isSplat()?0:lane].getSExtValue();
   else if(auto i=dyn_cast<IntegerAttr>(k.getValue()))out.value=i.getType().isInteger(1)?int64_t(i.getValue().getZExtValue()):i.getInt();else (void)fail(op,"integer proof needs integer constants");
  } else if(auto p=dyn_cast<ttir::GetProgramIdOp>(op)) {
   auto q=program;if(p.getAxis()<0 || p.getAxis()>=int(contract.grid.size())){(void)fail(op,"program axis is outside the static grid");return {};}for(int axis=0;axis<p.getAxis();++axis)q/=contract.grid[axis];out.value=q%contract.grid[p.getAxis()];
  } else if(auto r=dyn_cast<ttir::MakeRangeOp>(op))out.value=r.getStart()+lane;
  else if(isa<ttir::BitcastOp>(op)) {
   out=integer(op->getOperand(0),lane,program);
   auto pointer=[](Type t){if(auto r=dyn_cast<RankedTensorType>(t))t=r.getElementType();return dyn_cast<ttir::PointerType>(t);};
   auto from=pointer(op->getOperand(0).getType()),to=pointer(v.getType());
   if(!from || !to || (!from.getPointee().isInteger(1) && !from.getPointee().isInteger(8)) || (!to.getPointee().isInteger(1) && !to.getPointee().isInteger(8)) || out.argument<0 || contract.arguments[out.argument].dtype!="bool" || dims(op->getOperand(0).getType())!=dims(op->getResult(0).getType()))(void)fail(op,"only Triton bool-byte storage pointer bitcasts are supported");
  }
  else if(isa<ttir::SplatOp,ttir::ExpandDimsOp,ttir::BroadcastOp,ttir::ReshapeOp,ttir::TransOp>(op))out=integer(op->getOperand(0),project(op,lane),program);
  else if(isa<ttir::AddPtrOp>(op)){auto p=integer(op->getOperand(0),lane,program),i=integer(op->getOperand(1),lane,program);if(p.argument<0 || i.argument>=0)(void)fail(op,"invalid pointer arithmetic");out=p;__int128 x=__int128(p.value)+i.value;if(x<INT32_MIN || x>INT32_MAX)(void)fail(op,"pointer index overflows i32");out.value=x;}
  else if(op && op->getNumOperands()==2){
   Type element=op->getOperand(0).getType();if(auto t=dyn_cast<RankedTensorType>(element))element=t.getElementType();auto cmp=dyn_cast<arith::CmpIOp>(op);
   bool boolean=isa<arith::AndIOp,arith::OrIOp,arith::XOrIOp>(op) || (cmp && (cmp.getPredicate()==arith::CmpIPredicate::eq || cmp.getPredicate()==arith::CmpIPredicate::ne));
   if(!element.isInteger(32) && !(element.isInteger(1) && boolean)){(void)fail(op,"integer proof requires i32 indices or boolean logic");return {};}

   auto a=integer(op->getOperand(0),lane,program),d=integer(op->getOperand(1),lane,program);__int128 n=0;
   if(a.argument>=0 || d.argument>=0)(void)fail(op,"pointer used as integer");
   if(isa<arith::AddIOp>(op))n=__int128(a.value)+d.value;
   else if(isa<arith::SubIOp>(op))n=__int128(a.value)-d.value;
   else if(isa<arith::MulIOp>(op))n=__int128(a.value)*d.value;
   else if(isa<arith::DivSIOp,arith::RemSIOp>(op)){
    if(d.value==0 || (a.value==INT32_MIN && d.value==-1)){(void)fail(op,"undefined index division");return {};}
    n=isa<arith::DivSIOp>(op)?a.value/d.value:a.value%d.value;
   } else if(isa<arith::AndIOp>(op))n=a.value&d.value;
   else if(isa<arith::OrIOp>(op))n=a.value|d.value;
   else if(isa<arith::XOrIOp>(op))n=a.value^d.value;
   else if(auto cmp=dyn_cast<arith::CmpIOp>(op)){
    switch(cmp.getPredicate()){
    case arith::CmpIPredicate::slt:n=a.value<d.value;break;case arith::CmpIPredicate::sle:n=a.value<=d.value;break;
    case arith::CmpIPredicate::sgt:n=a.value>d.value;break;case arith::CmpIPredicate::sge:n=a.value>=d.value;break;
    case arith::CmpIPredicate::eq:n=a.value==d.value;break;case arith::CmpIPredicate::ne:n=a.value!=d.value;break;
    default:(void)fail(op,"unsupported index comparison");break;}
   } else (void)fail(op,"unsupported integer expression");
   if(n<INT32_MIN || n>INT32_MAX)(void)fail(op,"index arithmetic overflows i32");out.value=n;
  } else (void)fail(op?op:source,"unsupported index operation");
  integers[key]=out;return out;
 }
 // Prove a full source access map, then choose NPU layout operations. No
 // sampled addresses, dynamic Gather or GenericCpu fallback are emitted.
 Value layout(unsigned argument,ArrayRef<int64_t> map){
  auto sourceShape=contract.arguments[argument].shape;Value value=inputs[argument];
  int rank=output.size();if(rank>4 || sourceShape.size()>4){(void)fail(source,"layout rank must be 1..4");return {};}
  Shape coefficient(rank),base=coordinates(map[0],sourceShape);
  for(int d=0;d<rank;++d){Shape c(rank,0);if(output[d]>1){c[d]=1;coefficient[d]=map[linear(c,output)]-map[0];}}
  for(int64_t i=0;i<total;++i){auto c=coordinates(i,output);int64_t expected=map[0];for(int d=0;d<rank;++d)expected+=c[d]*coefficient[d];if(expected!=map[i]){(void)fail(source,"access map is not a static affine strided layout");return {};}}
  // Fast path: permutation plus singleton broadcasting of a complete tensor.
  if(sourceShape.size()<=output.size()) {
   Shape order(sourceShape.size());std::iota(order.begin(),order.end(),0);
   do {
    Shape shaped(output.size(),1);unsigned prefix=output.size()-sourceShape.size();bool match=map[0]==0;
    for(unsigned d=0;d<sourceShape.size();++d){shaped[prefix+d]=sourceShape[order[d]];match&=shaped[prefix+d]==1 || shaped[prefix+d]==output[prefix+d];}
    if(match)for(int64_t i=0;i<total && match;++i){auto c=coordinates(i,output);Shape s(sourceShape.size(),0);for(unsigned d=0;d<sourceShape.size();++d)s[order[d]]=shaped[prefix+d]==1?0:c[prefix+d];match=linear(s,sourceShape)==map[i];}
    if(match){
     Shape permuted;bool identity=true;for(auto [i,d]:llvm::enumerate(order)){permuted.push_back(sourceShape[d]);identity&=i==unsigned(d);}
     if(!identity)value=emit("top.Permute",value,permuted,{attr("order",b.getI64ArrayAttr(order))});
     return tile(reshape(value,shaped),output);
    }
   }while(std::next_permutation(order.begin(),order.end()));
  }
  // Reshape-only contiguous access, including rank reduction.
  if(count(sourceShape)==total && map[0]==0){bool identity=true;for(int64_t i=0;i<total;++i)identity&=map[i]==i;if(identity)return reshape(value,output);}
  for(auto c:coefficient)if(c<0){(void)fail(source,"negative strides are not yet supported");return {};}
  value=reshape(value,{count(sourceShape)});
  if(map[0])value=slice(value,{map[0]},{1},{count(sourceShape)},{count(sourceShape)-map[0]});
  Shape strides(rank);int64_t stride=1;for(int d=rank-1;d>=0;--d){strides[d]=stride;stride*=output[d];}
  // CV181X Copy is a native strided DMA, so layout recovery needs neither
  // Gather/CPU fallback nor per-row Slice/Concat (which scales with rows).
  Shape copyShape=output,copyInput=coefficient,copyOutput=strides;
  // CV18xx TDMA requires unit W stride. Move arbitrary source strides to
  // N/C/H and keep W=1; this also supports zero-stride broadcasts.
  if(copyInput.back()!=1){
   if(rank==4){(void)fail(source,"nonunit innermost strided Copy currently supports rank <= 3");return {};}
   copyShape.push_back(1);copyInput.push_back(1);copyOutput.push_back(1);
  }
  return emit("top.Copy",value,output,{attr("shape",b.getI64ArrayAttr(copyShape)),attr("input_stride",b.getI64ArrayAttr(copyInput)),attr("output_stride",b.getI64ArrayAttr(copyOutput))});

 }
 Value eqzero(Value x){x=emit("top.Abs",x,output);return emit("top.CompareConst",x,output,{attr("mode",b.getStringAttr("Equal")),attr("const_val",b.getF64FloatAttr(0.)),attr("inversed",b.getBoolAttr(false))});}
 Value booleanNot(Value x){return eqzero(x);}
#include "TensorReduction.inc"
 Value data(Value v,const std::vector<int64_t> &lanes){
  auto key=std::make_pair(v.getAsOpaquePointer(),lanes);auto found=graph.find(key);if(found!=graph.end())return found->second;
  Operation *op=v.getDefiningOp();Value result;
  if(!op){(void)fail(source,"bare data argument without a load");return {};}
  if(isa<ttir::SplatOp,ttir::ExpandDimsOp,ttir::BroadcastOp,ttir::TransOp,ttir::ReshapeOp>(op)){
   std::vector<int64_t> sourceLanes;for(auto i:lanes)sourceLanes.push_back(project(op,i));result=data(op->getOperand(0),sourceLanes);
  } else if(auto reduce=dyn_cast<ttir::ReduceOp>(op)) {
   auto p=planReduction(reduce,lanes);if(p)result=emitReduction(*p,p->sum?"ReduceSum":"ReduceMax");
  } else if(auto load=dyn_cast<ttir::LoadOp>(op)){
   if(!op->getAttrs().empty()){(void)fail(op,"load modifiers are unsupported");return {};}
   bool allMasked=true;for(int64_t i=0;i<total;++i){auto mask=load.getMask()?integer(load.getMask(),lanes[i],points[i].program):Atom{1,-1};allMasked&=!mask.value;}
   if(allMasked){result=data(load.getOther(),lanes);if(!bad)graph[key]=result;return result;}
   Shape map;int argument=-1;
   for(int64_t i=0;i<total;++i){auto ptr=integer(load.getPtr(),lanes[i],points[i].program);auto mask=load.getMask()?integer(load.getMask(),lanes[i],points[i].program):Atom{1,-1};
    if(!mask.value || ptr.argument<0 || ptr.argument==int(contract.arguments.size()-1) || ptr.value<0 || ptr.value>=count(contract.arguments[ptr.argument].shape)){(void)fail(op,"a valid output depends on a masked or out-of-bounds input");return {};}
    if(argument>=0 && argument!=ptr.argument){(void)fail(op,"input provenance changes across output");return {};}
    argument=ptr.argument;map.push_back(ptr.value);
   }
   result=layout(argument,map);
  } else if(auto constant=dyn_cast<arith::ConstantOp>(op)){
   Attribute a=constant.getValue();
   if(auto dense=dyn_cast<DenseElementsAttr>(a)){if(!dense.isSplat()){(void)fail(op,"data constants must be splats");return {};}if(auto f=dyn_cast<DenseFPElementsAttr>(a))a=FloatAttr::get(f.getElementType(),f.getSplatValue<APFloat>());else if(auto k=dyn_cast<DenseIntElementsAttr>(a))a=b.getI64IntegerAttr(k.getSplatValue<APInt>().getZExtValue());}
   if(auto f=dyn_cast<FloatAttr>(a)){if(!f.getValue().isFinite()){(void)fail(op,"data constants must be finite");return {};}result=scalar(f.getValueAsDouble());}
   else if(auto i=dyn_cast<IntegerAttr>(a))result=scalar(i.getInt());else {(void)fail(op,"unsupported data constant");return {};}
  } else if(isa<arith::ExtFOp,arith::TruncFOp>(op)){
   auto element=[](Type t){if(auto r=dyn_cast<RankedTensorType>(t))return r.getElementType();return t;};
   Type from=element(op->getOperand(0).getType()),to=element(v.getType());
   auto allowed=[](Type t){return t.isF32() || t.isF16() || t.isBF16();};
   if(!contract.bf16Policy || !allowed(from) || !allowed(to)){(void)fail(op,"floating casts require explicit bf16 precision policy and f16/bf16/f32 types");return {};}
   result=data(op->getOperand(0),lanes);
   // The deployment mode already rounds arithmetic to BF16. Keep a real
   // precision boundary and record the SOURCE cast, rather than claiming F16 hardware.
   result=emit("top.Copy",result,output,{attr("shape",b.getI64ArrayAttr({1,1,1,total})),attr("input_stride",b.getI64ArrayAttr({total,total,total,1})),attr("output_stride",b.getI64ArrayAttr({total,total,total,1})),attr("t2t.source_cast",b.getStringAttr(to.isF16()?"float16":to.isBF16()?"bfloat16":"float32"))});
  } else if(isa<arith::ExtUIOp>(op)){
   Type element=op->getOperand(0).getType();if(auto t=dyn_cast<RankedTensorType>(element))element=t.getElementType();
   if(!element.isInteger(1)){(void)fail(op,"only boolean data widening is supported");return {};}
   result=data(op->getOperand(0),lanes);
  } else if(auto cmp=dyn_cast<arith::CmpIOp>(op);cmp && dynamic(v)){
   if(!contract.bf16Policy || (cmp.getPredicate()!=arith::CmpIPredicate::eq && cmp.getPredicate()!=arith::CmpIPredicate::ne)){(void)fail(op,"only boolean-byte equality conversion is supported");return {};}
   auto constant=cmp.getRhs().getDefiningOp<arith::ConstantOp>();
   auto zero=constant?dyn_cast<DenseIntElementsAttr>(constant.getValue()):DenseIntElementsAttr();
   if(!zero || !zero.isSplat() || !zero.getSplatValue<APInt>().isZero()){(void)fail(op,"boolean-byte load must compare against zero");return {};}
   result=eqzero(data(cmp.getLhs(),lanes));if(cmp.getPredicate()==arith::CmpIPredicate::ne)result=booleanNot(result);
  } else if(isa<arith::UIToFPOp>(op)){
   if(!op->getOperand(0).getType().isIntOrIndex() && !isa<RankedTensorType>(op->getOperand(0).getType())){(void)fail(op,"unsupported boolean conversion");return {};}
   result=data(op->getOperand(0),lanes);
  } else if(auto cmp=dyn_cast<arith::CmpFOp>(op)){
   if(!contract.bf16Policy || !contract.finite || cmp.getFastmath()!=arith::FastMathFlags::none){(void)fail(op,"general comparisons require finite-values and explicit bf16 precision policy");return {};}
   Value a=data(cmp.getLhs(),lanes),d=data(cmp.getRhs(),lanes);if(bad)return {};
   // Broadcast scalar constants before target zero-mask operations.
   a=tile(reshape(a,Shape(output.size(),1)==dims(a.getType())?Shape(output.size(),1):output),output);
   d=tile(reshape(d,Shape(output.size(),1)==dims(d.getType())?Shape(output.size(),1):output),output);
   // Keep thresholds as runtime-shaped tensors. Constant Sub canonicalization
   // uses a CV18xx LUT, whose residual around zero is invalid for predicates.
   // Likewise a Copy prevents Sub+Relu fusion: CV18xx global Sub ignores that
   // fused activation, although its CPU interpreter applies it.
   Value anchor=dynamic(cmp.getLhs())?a:d;
   if(!dynamic(cmp.getLhs()) && !dynamic(cmp.getRhs())){(void)fail(op,"comparison needs a runtime operand");return {};}
   auto runtimeConstant=[&](Value c,Value original){Value zero=eqzero(anchor),nonzero=booleanNot(zero);Value unit=emit("top.Add",{zero,nonzero},output);while(auto splat=original.getDefiningOp<ttir::SplatOp>())original=splat.getSrc();auto k=original.getDefiningOp<arith::ConstantOp>();bool isZero=false;if(k){if(auto f=dyn_cast<FloatAttr>(k.getValue()))isZero=f.getValue().isZero();else if(auto f=dyn_cast<DenseFPElementsAttr>(k.getValue());f && f.isSplat())isZero=f.getSplatValue<APFloat>().isZero();}if(isZero)return emit("top.Mul",{zero,nonzero},output);return emit("top.Mul",{unit,c},output);};
   if(!dynamic(cmp.getLhs()))a=runtimeConstant(a,cmp.getLhs());
   if(!dynamic(cmp.getRhs()))d=runtimeConstant(d,cmp.getRhs());
   auto diff=[&](Value x,Value y){auto v=emit("top.Sub",{x,y},output);return emit("top.Copy",v,output,{attr("shape",b.getI64ArrayAttr({1,1,1,total})),attr("input_stride",b.getI64ArrayAttr({total,total,total,1})),attr("output_stride",b.getI64ArrayAttr({total,total,total,1}))});};
   switch(cmp.getPredicate()){
    case arith::CmpFPredicate::OGT:result=booleanNot(eqzero(emit("top.Relu",diff(a,d),output)));break;
    case arith::CmpFPredicate::OGE:result=eqzero(emit("top.Relu",diff(d,a),output));break;
    case arith::CmpFPredicate::OLT:result=booleanNot(eqzero(emit("top.Relu",diff(d,a),output)));break;
    case arith::CmpFPredicate::OLE:result=eqzero(emit("top.Relu",diff(a,d),output));break;
    case arith::CmpFPredicate::OEQ:result=eqzero(diff(a,d));break;
    case arith::CmpFPredicate::ONE:case arith::CmpFPredicate::UNE:result=booleanNot(eqzero(diff(a,d)));break;
    default:(void)fail(op,"unsupported floating comparison predicate");return {};
   }
  } else if(auto select=dyn_cast<arith::SelectOp>(op)){
   if(!dynamic(select.getCondition())) {
    bool first=integer(select.getCondition(),lanes[0],points[0].program).value;
    for(int64_t i=0;i<total;++i)if(bool(integer(select.getCondition(),lanes[i],points[i].program).value)!=first){(void)fail(op,"static selection must be uniform on the proven cropped domain");return {};}
    result=data(first?select.getTrueValue():select.getFalseValue(),lanes);if(!bad)graph[key]=result;return result;
   }
   Value mask=data(select.getCondition(),lanes),t=data(select.getTrueValue(),lanes),f=data(select.getFalseValue(),lanes);if(bad)return {};
   Value yes=emit("top.Mul",{mask,t},output),no=emit("top.Mul",{booleanNot(mask),f},output);result=emit("top.Add",{yes,no},output);
  } else if(isa<arith::AddFOp,arith::SubFOp,arith::MulFOp,arith::DivFOp,arith::MaxNumFOp,arith::MaximumFOp,arith::AndIOp,arith::OrIOp,arith::XOrIOp>(op)){
   if(isa<arith::MaxNumFOp,arith::MaximumFOp>(op) && !contract.finite){(void)fail(op,"max requires finite valid operands");return {};}
   if(auto fm=dyn_cast<arith::ArithFastMathInterface>(op);fm && fm.getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none){(void)fail(op,"fastmath is unsupported");return {};}
   if(isa<arith::AndIOp,arith::OrIOp,arith::XOrIOp>(op)){
    Type element=v.getType();if(auto t=dyn_cast<RankedTensorType>(element))element=t.getElementType();if(!element.isInteger(1)){(void)fail(op,"only boolean data AND/OR/XOR are supported");return {};}
   }
   if(isa<arith::DivFOp,arith::MulFOp>(op)){result=mean(op->getOperand(0),op->getOperand(1),lanes,isa<arith::DivFOp>(op));if(bad)return {};if(result){graph[key]=result;return result;}}
   auto a=data(op->getOperand(0),lanes),d=data(op->getOperand(1),lanes);if(bad)return {};
   StringRef name=isa<arith::AddFOp>(op)?"top.Add":isa<arith::SubFOp,arith::XOrIOp>(op)?"top.Sub":isa<arith::DivFOp>(op)?"top.Div":isa<arith::OrIOp,arith::MaxNumFOp,arith::MaximumFOp>(op)?"top.Max":"top.Mul";
   // Max does not broadcast on CV181X; materialize boolean/scalar operands.
   a=tile(a,output);d=tile(d,output);
   result=emit(name,{a,d},output);if(isa<arith::XOrIOp>(op))result=emit("top.Abs",result,output);
  } else if(isa<math::ExpOp,math::LogOp,math::SqrtOp,math::RsqrtOp,math::AbsFOp>(op)) {
   if(!contract.finite){(void)fail(op,"math requires finite valid operands/intermediates");return {};}
   auto input=data(op->getOperand(0),lanes);if(bad)return {};
   StringRef name=isa<math::ExpOp>(op)?"top.Exp":isa<math::LogOp>(op)?"top.Log":isa<math::SqrtOp>(op)?"top.Sqrt":isa<math::RsqrtOp>(op)?"top.Pow":"top.Abs";
   result=emit(name,input,output,isa<math::RsqrtOp>(op)?SmallVector<NamedAttribute>{attr("exponent",b.getF64FloatAttr(-.5))}:SmallVector<NamedAttribute>{});
  } else if(auto neg=dyn_cast<arith::NegFOp>(op)){result=emit("top.MulConst",data(neg.getOperand(),lanes),output,{attr("const_val",b.getF64FloatAttr(-1.))});}
  else {(void)fail(op,"unsupported tensor data operation");return {};}
  if(!bad)graph[key]=result;return result;
 }
 LogicalResult run(){
  if(contract.arguments.size()!=source.getBody().front().getNumArguments() || contract.arguments.size()<2 || contract.grid.empty() || contract.grid.size()>3)return fail(source,"invalid static tensor contract");
  for(auto &a:contract.arguments){__int128 n=1;if(a.shape.empty() || a.shape.size()>4)return fail(source,"tensor rank must be 1..4");for(auto d:a.shape){if(d<=0 || d>INT32_MAX || (n*=d)>INT32_MAX)return fail(source,"tensor storage exceeds positive i32 indexing");}if(a.offset<0 || a.offset>=n)return fail(source,"invalid storage offset");}
  for(auto d:contract.grid)if(d<=0 || d>INT32_MAX)return fail(source,"invalid launch grid");
  while(contract.grid.size()<3)contract.grid.push_back(1);
  output=contract.arguments.back().shape;total=count(output);if(output.empty() || output.size()>4)return fail(source,"output rank must be 1..4");
  for(auto &arg:contract.arguments)if(arg.dtype!="float32" && !contract.bf16Policy)return fail(source,"source low precision/bool ABI requires explicit bf16 precision policy");
  ttir::StoreOp store;for(Operation &op:source.getBody().front()){
   if(auto s=dyn_cast<ttir::StoreOp>(op)){if(!op.getAttrs().empty())return fail(&op,"store modifiers are unsupported");if(store)return fail(&op,"requires one output store");store=s;}
   else if(op.getNumRegions() && !isa<ttir::ReduceOp>(op))return fail(&op,"tensor layout pass does not accept control flow outside proven reductions");
  }
  bool malformed=false;source.walk([&](ttir::ReduceOp reduce){auto &region=reduce.getCombine();if(!llvm::hasSingleElement(region) || region.front().getNumArguments()!=2 || region.front().getOperations().size()!=2){(void)fail(reduce,"unproven reduction combine region");malformed=true;}});if(malformed)return failure();
  if(!store)return fail(source,"missing output store");
  points.resize(total);SmallVector<bool> written(total,false);int64_t programs=count(contract.grid),lanes=count(dims(store.getPtr().getType()));
  for(int64_t p=0;p<programs;++p)for(auto load:source.getBody().front().getOps<ttir::LoadOp>()) {
   if(!load->getAttrs().empty())return fail(load,"load modifiers are unsupported");
   for(int64_t lane=0;lane<count(dims(load.getResult().getType()));++lane) {
    auto mask=load.getMask()?integer(load.getMask(),lane,p):Atom{1,-1};if(bad)return failure();if(!mask.value)continue;
    auto ptr=integer(load.getPtr(),lane,p);if(bad)return failure();
    if(ptr.argument<0 || ptr.argument==int(contract.arguments.size()-1) || ptr.value<0 || ptr.value>=count(contract.arguments[ptr.argument].shape))return fail(load,"input access is out of bounds or reads output storage");
   }
  }
  for(int64_t p=0;p<programs;++p)for(int64_t lane=0;lane<lanes;++lane){
   auto mask=store.getMask()?integer(store.getMask(),lane,p):Atom{1,-1};if(bad)return failure();if(!mask.value)continue;
   auto ptr=integer(store.getPtr(),lane,p);if(bad)return failure();
   if(ptr.argument!=int(contract.arguments.size()-1) || ptr.value<0 || ptr.value>=total || written[ptr.value])return fail(store,"output writes overlap or exceed the declared buffer");
   written[ptr.value]=true;points[ptr.value]={p,lane};
  }
  if(llvm::any_of(written,[](bool x){return !x;}))return fail(store,"output coverage is incomplete");
  b.setInsertionPoint(source);SmallVector<Type> types;
  for(auto &a:contract.arguments)if(a.role=="input")types.push_back(RankedTensorType::get(a.shape,b.getF32Type()));
  main=b.create<func::FuncOp>(source.getLoc(),"main",b.getFunctionType(types,{RankedTensorType::get(output,b.getF32Type())}));b.setInsertionPointToStart(main.addEntryBlock());
  unsigned input=0;
  for(auto &a:contract.arguments){if(a.role=="output")break;
   Value v;if(a.role=="input"){v=emit("top.Input",main.getArgument(input),a.shape);v.getDefiningOp()->setLoc(NameLoc::get(b.getStringAttr(input==0?"X":input==1?"Y":"X"+std::to_string(input))));++input;}
   else {v=emit("top.Weight",{},a.shape);v.getDefiningOp()->setLoc(NameLoc::get(b.getStringAttr(a.role=="weight"?"W":"B")));}
   inputs.push_back(v);
  }
  std::vector<int64_t> initial;for(auto p:points)initial.push_back(p.lane);
  Value result=data(store.getValue(),initial);if(bad || !result)return failure();
  // A copy maintains a real executable output even for a pure view/identity.
  result=emit("top.Copy",result,output,{attr("shape",b.getI64ArrayAttr({1,1,1,total})),attr("input_stride",b.getI64ArrayAttr({total,total,total,1})),attr("output_stride",b.getI64ArrayAttr({total,total,total,1}))});
  result.getDefiningOp()->setLoc(NameLoc::get(b.getStringAttr("result")));b.create<func::ReturnOp>(source.getLoc(),result);
  for(Operation &op:llvm::make_early_inc_range(llvm::reverse(main.front())))if(isOpTriviallyDead(&op))op.erase();
  source.erase();module.setSymName("kernel");
  for(auto [k,v]:{std::pair{"module.chip","ALL"},{"module.platform","TPULANG"},{"module.state","TOP_F32"},{"module.top_run_mode","STATIC"},{"module.weight_file","weights.npz"}})module->setAttr(k,b.getStringAttr(v));
  return success();
 }
};
struct TensorPass : PassWrapper<TensorPass,OperationPass<ModuleOp>> {
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TensorPass)
 TensorContract contract;
 TensorPass()=default;TensorPass(TensorContract c):contract(std::move(c)){}TensorPass(const TensorPass &p):PassWrapper(p),contract(p.contract){}
 StringRef getArgument()const override{return "convert-ttir-tensor-to-top";}
 StringRef getDescription()const override{return "Prove complete static tensor access maps and lift layouts, predicates and mixed source precision";}
 void getDependentDialects(DialectRegistry &r)const override{r.insert<top::TopDialect,func::FuncDialect>();}
 Option<std::string> specs{*this,"argument-specs",llvm::cl::init("")},policy{*this,"precision-policy",llvm::cl::init("strict")};
 ListOption<int64_t> grid{*this,"grid"};Option<bool> finite{*this,"finite-values",llvm::cl::init(false)};
 void runOnOperation()override{
  auto m=getOperation();if(m.getBody()->getOperations().size()!=1 || m.getOps<ttir::FuncOp>().empty()){m.emitError("requires exactly one TTIR function");return signalPassFailure();}
  if(contract.arguments.empty()){
   SmallVector<StringRef> parts;StringRef(specs).split(parts,';');
   for(auto part:parts){SmallVector<StringRef> fields;part.split(fields,':');if(fields.size()!=3){m.emitError("argument-specs needs dtype:AxB:offset entries");return signalPassFailure();}TensorArgument a;a.dtype=fields[0].str();SmallVector<StringRef> ds;fields[1].split(ds,'x');for(auto d:ds){int64_t n;if(d.getAsInteger(10,n) || n<=0){m.emitError("invalid shape");return signalPassFailure();}a.shape.push_back(n);}if(fields[2].getAsInteger(10,a.offset)){m.emitError("invalid offset");return signalPassFailure();}contract.arguments.push_back(a);}
   contract.arguments.back().role="output";contract.grid.assign(grid.begin(),grid.end());contract.finite=finite;contract.bf16Policy=policy=="bf16";
  }
  bool reduction=false;m.walk([&](ttir::ReduceOp){reduction=true;});
  std::string rowDiagnostic;
  if(reduction) {
   OwningOpRef<ModuleOp> row(cast<ModuleOp>(m->clone()));bool passed;
   {llvm::raw_string_ostream out(rowDiagnostic);ScopedDiagnosticHandler handler(m.getContext(),[&](Diagnostic &d){d.print(out);return success();});passed=succeeded(convertTensorRows(*row,contract));}
   if(passed){m.getBodyRegion().takeBody(row->getBodyRegion());m->setAttrs((*row)->getAttrs());return;}
  }
  if(failed(Lift(m,contract).run())){if(reduction && !rowDiagnostic.empty())m.emitError("row alternative: ")<<rowDiagnostic;signalPassFailure();}
 }
};
}
std::unique_ptr<Pass> createTensorToTopPass(TensorContract c){return std::make_unique<TensorPass>(std::move(c));}
void registerTensorConversionPass(){PassRegistration<TensorPass>();}
}
