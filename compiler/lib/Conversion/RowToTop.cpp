#include "triton2tpu/Conversion/Structured.h"
#include "triton2tpu/Conversion/TensorToTop.h"
#include "triton2tpu/IR/Dialects.h"
#include "triton2tpu/Analysis/SelectAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/DenseMap.h"
#include "triton2tpu/Conversion/Passes.h"
#include "mlir/Pass/Pass.h"
#include <cmath>
#include <limits>
using namespace mlir;
namespace triton2tpu {
namespace {
struct RowValue {
  enum Kind {Index,Pointer,Mask,Constant,Data,Condition} kind=Index;
  int64_t row=0,lane=0,offset=0;
  int argument=-1;
  // Column count distinguishes per-row scalars from lane vectors. Padding is
  // tracked separately: a target tensor has no padded lanes at all.
  int64_t columns=0;
  double constant=0,padding=std::numeric_limits<double>::quiet_NaN();
  Value tensor;
};
}
static LogicalResult convertRowsImpl(ModuleOp module,ArrayRef<int64_t> shape,ArrayRef<int64_t> output,
    int64_t grid,int64_t block,bool finite,const TensorContract *contract) {
  auto fn=*module.getOps<ttir::FuncOp>().begin();
  auto fail=[&](Operation *op,const Twine &why)->LogicalResult{return op->emitError("row semantics: ")<<why;};
  if(shape.size()!=2 || output.size()!=2 || shape[0]<=0 || shape[1]<=0 || __int128(shape[0])*shape[1]>INT32_MAX || grid!=shape[0] || block<shape[1] ||
      block>INT32_MAX || shape[0]*block>INT32_MAX || !finite ||
      fn.getBody().front().getNumArguments()<2)
    return fail(fn,"requires disjoint finite FP32 rows, grid=rows, block>=columns and contiguous inputs");
  int64_t r=shape[0],c=shape[1];
  if(output[0]!=r || (output[1]!=1 && output[1]!=c))return fail(fn,"incorrect row output shape");
  OpBuilder b(module.getContext());b.setInsertionPoint(fn);
  auto type=[&](int64_t cols){return RankedTensorType::get({r,cols},b.getF32Type());};
  unsigned outputArgument=fn.getBody().front().getNumArguments()-1;
  SmallVector<Type> inputTypes;
  for(unsigned i=0;i<outputArgument;++i)if(!contract || contract->arguments[i].role=="input")inputTypes.push_back(contract?RankedTensorType::get(contract->arguments[i].shape,b.getF32Type()):type(c));
  bool low=contract && contract->bf16Policy;
  if(contract)for(auto &a:contract->arguments)if(a.offset || (a.dtype!="float32" && !low))return fail(fn,"row dtype/offset requires supported source precision and contiguous storage");
  auto main=b.create<func::FuncOp>(fn.getLoc(),"main",b.getFunctionType(inputTypes,{type(output[1])}));
  auto *entry=main.addEntryBlock();b.setInsertionPointToStart(entry);
  int ordinal=0;
  auto emit=[&](StringRef name,ValueRange operands,int64_t cols,ArrayRef<NamedAttribute> attrs={}) {
    OperationState state(NameLoc::get(b.getStringAttr("row_"+std::to_string(ordinal++))),name);
    state.addOperands(operands);state.addTypes(type(cols));state.addAttributes(attrs);
    return b.create(state)->getResult(0);
  };
  auto attr=[&](StringRef name,Attribute value){return b.getNamedAttr(name,value);};
  SmallVector<Value> inputs;
  auto shaped=[&](StringRef op,ValueRange operands,ArrayRef<int64_t> shape,ArrayRef<NamedAttribute> attrs={}) {
    OperationState state(NameLoc::get(b.getStringAttr("row_"+std::to_string(ordinal++))),op);state.addOperands(operands);state.addTypes(RankedTensorType::get(shape,b.getF32Type()));state.addAttributes(attrs);return b.create(state)->getResult(0);
  };
  auto copy=[&](Value v,int64_t cols){return emit("top.Copy",v,cols,{attr("shape",b.getI64ArrayAttr({1,1,r,cols})),attr("input_stride",b.getI64ArrayAttr({r*cols,r*cols,cols,1})),attr("output_stride",b.getI64ArrayAttr({r*cols,r*cols,cols,1}))});};
  SmallVector<bool> broadcastInput;unsigned runtimeInput=0;
  for(unsigned i=0;i<outputArgument;++i) {
    auto a=contract?contract->arguments[i]:TensorArgument{{r,c},"float32","input",0};
    int64_t size=1;for(auto d:a.shape)size*=d;
    bool broadcast=contract && size==c && a.shape.back()==c && (r>1 || a.shape.size()==1);
    if(size!=r*c && !broadcast)return fail(fn,"row inputs must share rows or broadcast the last dimension");
    broadcastInput.push_back(broadcast);
    Value v;
    if(a.role=="input"){v=shaped("top.Input",entry->getArgument(runtimeInput),a.shape,{attr("do_preprocess",b.getBoolAttr(false))});v.getDefiningOp()->setLoc(NameLoc::get(b.getStringAttr(runtimeInput==0?"X":runtimeInput==1?"Y":"X"+std::to_string(runtimeInput))));++runtimeInput;}
    else {v=shaped("top.Weight",{},a.shape);v.getDefiningOp()->setLoc(NameLoc::get(b.getStringAttr(a.role=="weight"?"W":"B")));}
    auto target=SmallVector<int64_t>{broadcast?1:r,c};
    if(cast<RankedTensorType>(v.getType()).getShape()!=ArrayRef<int64_t>(target))v=shaped("top.Reshape",v,target,{attr("shape",b.getI64ArrayAttr(target))});
    if(broadcast && r!=1)v=copy(emit("top.Tile",v,c,{attr("tile",b.getI64ArrayAttr({r,1}))}),c);
    inputs.push_back(v);
  }
  llvm::DenseMap<Value,RowValue> values;
  for(auto [i,v]:llvm::enumerate(fn.getBody().front().getArguments())) {RowValue a;a.kind=RowValue::Pointer;a.argument=i;values[v]=a;}
  auto scalar=[&](double v){return shaped("top.Weight",{},SmallVector<int64_t>{1,1},{attr("t2t.scalar_value",b.getF32FloatAttr(v))});};
  auto materialize=[&](RowValue v,int64_t cols)->Value{
    Value x=v.tensor?v.tensor:scalar(v.constant);auto sh=cast<RankedTensorType>(x.getType()).getShape();
    if(sh[0]==r && sh[1]==cols)return x;
    return copy(emit("top.Tile",x,cols,{attr("tile",b.getI64ArrayAttr({r/sh[0],cols/sh[1]}))}),cols);
  };
  auto zero=[&](Value x,int64_t cols){return emit("top.CompareConst",emit("top.Abs",x,cols),cols,{attr("mode",b.getStringAttr("Equal")),attr("const_val",b.getF64FloatAttr(0.)),attr("inversed",b.getBoolAttr(false))});};
  Value returned;int stores=0;
  for(Operation &op:fn.getBody().front()) {
    if(isa<ttir::ReturnOp>(op))continue;
    SmallVector<RowValue> in;
    for(Value v:op.getOperands()) {auto it=values.find(v);if(it==values.end())return fail(&op,"unsupported SSA operand");in.push_back(it->second);}
    RowValue out;
    if(op.getNumResults()) {
      Type result=op.getResult(0).getType();
      if(auto t=dyn_cast<RankedTensorType>(result);t && (t.getRank()!=1 || t.getDimSize(0)!=block))
        return fail(&op,"row operations require one block-sized lane axis");
    }
    if(auto k=dyn_cast<arith::ConstantOp>(op)) {
      Attribute a=k.getValue();
      if(auto d=dyn_cast<DenseElementsAttr>(a)) {
        if(!d.isSplat())return fail(&op,"requires splat constant");
        if(isa<FloatType>(d.getElementType()))a=b.getF32FloatAttr(d.getSplatValue<APFloat>().convertToFloat());
        else if(d.getElementType().isInteger(32))a=b.getI32IntegerAttr(d.getSplatValue<APInt>().getSExtValue());
        else return fail(&op,"unsupported constant type");
      }
      if(auto f=dyn_cast<FloatAttr>(a)){out.kind=RowValue::Constant;out.constant=f.getValueAsDouble();out.padding=out.constant;}
      else if(auto i=dyn_cast<IntegerAttr>(a))out.offset=i.getInt();
      else return fail(&op,"unsupported constant");
    } else if(auto p=dyn_cast<ttir::GetProgramIdOp>(op)) {
      if(p.getAxis()!=0)return fail(&op,"only row program axis0");out.row=1;
    } else if(auto ar=dyn_cast<ttir::MakeRangeOp>(op)) {
      if(ar.getStart()!=0 || ar.getEnd()!=block)return fail(&op,"range must cover the declared block");out.lane=1;
    } else if(isa<ttir::SplatOp>(op))out=in[0];
    else if(isa<arith::AddIOp,arith::MulIOp>(op)) {
      if(in[0].kind!=RowValue::Index || in[1].kind!=RowValue::Index)return fail(&op,"non-index address arithmetic");
      auto a=in[0],d=in[1];
      if(isa<arith::AddIOp>(op)){out.row=a.row+d.row;out.lane=a.lane+d.lane;out.offset=a.offset+d.offset;}
      else {
        if(d.row || d.lane)std::swap(a,d);
        if(d.row || d.lane)return fail(&op,"non-affine address");
        out.row=a.row*d.offset;out.lane=a.lane*d.offset;out.offset=a.offset*d.offset;
      }
      // Whole rectangular launch extrema, not sampled lanes.
      for(int64_t coefficient:{out.row,out.lane,out.offset})if(coefficient<INT32_MIN || coefficient>INT32_MAX)return fail(&op,"affine coefficient overflows i32");
      int64_t lo=out.offset+std::min<int64_t>(0,out.row*(r-1))+std::min<int64_t>(0,out.lane*(block-1));
      int64_t hi=out.offset+std::max<int64_t>(0,out.row*(r-1))+std::max<int64_t>(0,out.lane*(block-1));
      if(lo<INT32_MIN || hi>INT32_MAX)return fail(&op,"index overflow");
    } else if(isa<ttir::AddPtrOp>(op)) {
      if(in[0].kind!=RowValue::Pointer || in[1].kind!=RowValue::Index)return fail(&op,"non-affine pointer");
      out=in[0];out.row+=in[1].row;out.lane+=in[1].lane;out.offset+=in[1].offset;
    } else if(auto cmp=dyn_cast<arith::CmpIOp>(op)) {
      if(cmp.getPredicate()!=arith::CmpIPredicate::slt || in[0].kind!=RowValue::Index || in[1].kind!=RowValue::Index ||
          in[0].row || in[0].lane!=1 || in[0].offset || in[1].row || in[1].lane || in[1].offset!=c)
        return fail(&op,"mask must be col<columns");out.kind=RowValue::Mask;
    } else if(auto load=dyn_cast<ttir::LoadOp>(op)) {
      if(!op.getAttrs().empty() || in.size()!=3 || in[0].kind!=RowValue::Pointer || (in[0].argument<0 || unsigned(in[0].argument)>=outputArgument) ||
         in[0].row!=(broadcastInput[in[0].argument]?0:c) || in[0].lane!=1 || in[0].offset || in[1].kind!=RowValue::Mask || in[2].kind!=RowValue::Constant ||
         (!cast<RankedTensorType>(load.getResult().getType()).getElementType().isF32() && !low))
        return fail(&op,"load must cover each contiguous row with matching tail mask");
      out.kind=RowValue::Data;out.columns=c;out.tensor=inputs[in[0].argument];out.padding=in[2].constant;
    } else if(isa<arith::ExtFOp,arith::TruncFOp>(op)) {
      Type t=op.getResult(0).getType();if(auto ranked=dyn_cast<RankedTensorType>(t))t=ranked.getElementType();
      if(!low || (!t.isF32() && !t.isF16() && !t.isBF16()) || in[0].kind!=RowValue::Data)return fail(&op,"row cast requires explicit bf16 policy and floating data");
      out=in[0];out.tensor=copy(out.tensor,out.columns);
    } else if(auto select=dyn_cast<arith::SelectOp>(op);select && in[0].kind==RowValue::Mask) {
      if(in[1].kind!=RowValue::Data || in[1].columns!=c || in[2].kind!=RowValue::Constant)return fail(&op,"tail select must preserve valid row lanes");
      out=in[1];out.padding=in[2].constant;
    } else if(auto reduce=dyn_cast<ttir::ReduceOp>(op)) {
      auto &region=reduce.getCombine();
      if(reduce.getAxis()!=0 || !llvm::hasSingleElement(region) || region.front().getNumArguments()!=2 ||
          region.front().getOperations().size()!=2 || in[0].kind!=RowValue::Data || in[0].columns!=c ||
          reduce.getResult().getType()!=b.getF32Type())return fail(&op,"requires one scalar associative reduction over the row lane axis");
      Block &body=region.front();
      if(body.getArgument(0).getType()!=b.getF32Type() || body.getArgument(1).getType()!=b.getF32Type())return fail(&op,"reduction combine arguments must match FP32 input elements");
      Operation &combine=body.front();auto ret=dyn_cast<ttir::ReduceReturnOp>(body.back());
      bool sum=isa<arith::AddFOp>(combine),max=isa<arith::MaxNumFOp,arith::MaximumFOp>(combine);
      if((!sum && !max) || combine.getOperand(0)!=body.getArgument(0) || combine.getOperand(1)!=body.getArgument(1) ||
          !ret || ret.getValue()!=combine.getResult(0) || cast<arith::ArithFastMathInterface>(combine).getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none)
        return fail(&op,"unproven reduction combine region");
      if(block>c && (sum ? in[0].padding!=0.0 : in[0].padding!=-std::numeric_limits<double>::infinity()))
        return fail(&op,"padded lanes are not the reduction identity");
      out.kind=RowValue::Data;out.columns=1;
      out.tensor=emit("top.Reduce",in[0].tensor,1,{attr("axes",b.getI64ArrayAttr({1})),attr("keepdims",b.getBoolAttr(true)),attr("mode",b.getStringAttr(sum?"ReduceSum":"ReduceMax"))});
    } else if(isa<arith::AddFOp,arith::SubFOp,arith::MulFOp,arith::DivFOp>(op)) {
      if(cast<arith::ArithFastMathInterface>(op).getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none)return fail(&op,"fastmath is not supported");
      if((in[0].kind!=RowValue::Data && in[0].kind!=RowValue::Constant) || (in[1].kind!=RowValue::Data && in[1].kind!=RowValue::Constant) ||
         (in[0].kind==RowValue::Constant && in[1].kind==RowValue::Constant))return fail(&op,"unsupported arithmetic operands");
      // Preserve mean as a native reduction. Scalar MulConst LUT lowering
      // produces a false non-zero deviation even for constant rows on CV181X.
      auto sum=in[0].tensor?in[0].tensor.getDefiningOp<top::ReduceOp>():top::ReduceOp();
      if((isa<arith::DivFOp>(op) || isa<arith::MulFOp>(op)) && in[0].kind==RowValue::Data && in[1].kind==RowValue::Constant &&
         in[1].constant==(isa<arith::DivFOp>(op)?double(c):double(float(1.0f/c))) && sum && sum.getMode()=="ReduceSum") {
        out=in[0];out.tensor=emit("top.Reduce",sum.getInput(),1,{attr("axes",b.getI64ArrayAttr({1})),attr("keepdims",b.getBoolAttr(true)),attr("mode",b.getStringAttr("ReduceMean"))});
        values[op.getResult(0)]=out;continue;
      }
      int64_t cols=std::max(in[0].columns,in[1].columns);
      SmallVector<Value> operands;
      for(auto a:in) {
        if(a.kind==RowValue::Data)operands.push_back(contract?materialize(a,cols):a.tensor);
        else {
          if(!std::isfinite(a.constant))return fail(&op,"non-finite arithmetic constant");
          OperationState state(NameLoc::get(b.getStringAttr("__t2t_const_"+std::to_string(ordinal++))),"top.Weight");
          state.addTypes(RankedTensorType::get({1,1},b.getF32Type()));
          state.addAttribute("t2t.scalar_value",b.getF32FloatAttr(a.constant));
          operands.push_back(b.create(state)->getResult(0));
        }
      }
      StringRef name=isa<arith::AddFOp>(op)?"top.Add":isa<arith::SubFOp>(op)?"top.Sub":isa<arith::MulFOp>(op)?"top.Mul":"top.Div";
      out.kind=RowValue::Data;out.columns=cols;out.tensor=emit(name,operands,cols);
      out.padding=isa<arith::AddFOp>(op)?in[0].padding+in[1].padding:isa<arith::SubFOp>(op)?in[0].padding-in[1].padding:isa<arith::MulFOp>(op)?in[0].padding*in[1].padding:in[0].padding/in[1].padding;
      // A reduced scalar has an unknown but finite valid value. Preserve
      // identities for padded vector lanes without pretending it is NaN.
      if(contract && in[1].kind==RowValue::Data && in[1].columns==1 && std::isnan(in[1].padding)) {
        if((isa<arith::AddFOp,arith::SubFOp>(op) && std::isinf(in[0].padding)) || (isa<arith::MulFOp,arith::DivFOp>(op) && in[0].padding==0))out.padding=in[0].padding;
      }
    } else if(isa<math::ExpOp,math::LogOp,math::SqrtOp,math::RsqrtOp,math::AbsFOp,arith::NegFOp>(op)) {
      if(in[0].kind!=RowValue::Data)return fail(&op,"math requires row data");
      if(auto fm=dyn_cast<arith::ArithFastMathInterface>(op);fm && fm.getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none)return fail(&op,"fastmath is not supported");
      out=in[0];StringRef name=isa<math::ExpOp>(op)?"top.Exp":isa<math::LogOp>(op)?"top.Log":isa<math::SqrtOp>(op)?"top.Sqrt":isa<math::RsqrtOp>(op)?"top.Pow":isa<math::AbsFOp>(op)?"top.Abs":"top.MulConst";
      out.tensor=emit(name,in[0].tensor,out.columns,isa<arith::NegFOp>(op)?SmallVector<NamedAttribute>{attr("const_val",b.getF64FloatAttr(-1.))}:isa<math::RsqrtOp>(op)?SmallVector<NamedAttribute>{attr("exponent",b.getF64FloatAttr(-.5))}:SmallVector<NamedAttribute>{});
      double p=in[0].padding;out.padding=isa<math::ExpOp>(op)?std::exp(p):isa<math::LogOp>(op)?std::log(p):isa<math::SqrtOp>(op)?std::sqrt(p):isa<math::RsqrtOp>(op)?1./std::sqrt(p):isa<math::AbsFOp>(op)?std::abs(p):-p;
    } else if(auto cmp=dyn_cast<arith::CmpFOp>(op)) {
      if((in[0].kind!=RowValue::Data && in[0].kind!=RowValue::Constant) || (in[1].kind!=RowValue::Data && in[1].kind!=RowValue::Constant))return fail(&op,"data comparison requires tensor expressions or constants");
      out.kind=RowValue::Condition;
      out.columns=std::max<int64_t>(1,std::max(in[0].columns,in[1].columns));
      if(low) {
        int64_t cols=out.columns;Value a=materialize(in[0],cols),d=materialize(in[1],cols);
        Value anchor=in[0].tensor?a:d;
        auto threshold=[&](RowValue v,Value x)->Value{if(v.tensor)return x;auto z=zero(anchor,cols),nz=zero(z,cols);if(v.constant==0)return emit("top.Mul",{z,nz},cols);return emit("top.Mul",{emit("top.Add",{z,nz},cols),x},cols);};
        a=threshold(in[0],a);d=threshold(in[1],d);
        auto diff=[&](Value x,Value y){return copy(emit("top.Sub",{x,y},cols),cols);};
        switch(cmp.getPredicate()) {
        case arith::CmpFPredicate::OGT:out.tensor=zero(zero(emit("top.Relu",diff(a,d),cols),cols),cols);break;
        case arith::CmpFPredicate::OGE:out.tensor=zero(emit("top.Relu",diff(d,a),cols),cols);break;
        case arith::CmpFPredicate::OLT:out.tensor=zero(zero(emit("top.Relu",diff(d,a),cols),cols),cols);break;
        case arith::CmpFPredicate::OLE:out.tensor=zero(emit("top.Relu",diff(a,d),cols),cols);break;
        case arith::CmpFPredicate::OEQ:out.tensor=zero(diff(a,d),cols);break;
        case arith::CmpFPredicate::ONE:case arith::CmpFPredicate::UNE:out.tensor=zero(zero(diff(a,d),cols),cols);break;
        default:return fail(&op,"unsupported row comparison");}
      }
      double a=in[0].padding,d=in[1].padding;
      if(!std::isnan(a) && !std::isnan(d)) {
        switch(cmp.getPredicate()) {
        case arith::CmpFPredicate::OGT:out.padding=a>d;break;
        case arith::CmpFPredicate::OGE:out.padding=a>=d;break;
        case arith::CmpFPredicate::OLT:out.padding=a<d;break;
        case arith::CmpFPredicate::OLE:out.padding=a<=d;break;
        default:break;
        }
      }
    } else if(auto select=dyn_cast<arith::SelectOp>(op)) {
      if(in[0].kind!=RowValue::Condition)return fail(&op,"select condition must be a proven data comparison");
      if(low && in[0].tensor) {
        out.kind=RowValue::Data;out.columns=std::max<int64_t>(in[0].columns,std::max(in[1].columns,in[2].columns));
        if((in[1].kind==RowValue::Constant && !std::isfinite(in[1].constant)) || (in[2].kind==RowValue::Constant && !std::isfinite(in[2].constant)))return fail(&op,"general row selection needs finite branches");
        auto mask=materialize(in[0],out.columns),yes=materialize(in[1],out.columns),no=materialize(in[2],out.columns);
        out.tensor=emit("top.Add",{emit("top.Mul",{mask,yes},out.columns),emit("top.Mul",{zero(mask,out.columns),no},out.columns)},out.columns);
        out.padding=std::isnan(in[0].padding)?std::numeric_limits<double>::quiet_NaN():in[0].padding?in[1].padding:in[2].padding;
        values[op.getResult(0)]=out;continue;
      }
      auto plan=analyzeSelect(select,[&](Value v)->SelectValue {
        auto it=values.find(v);if(it==values.end())return {};
        auto a=it->second;return {a.kind==RowValue::Data?a.tensor:Value(),a.kind==RowValue::Constant?b.getF32FloatAttr(a.constant):FloatAttr()};
      },finite);
      if(failed(plan))return failure();
      SmallVector<Value> operands;int64_t cols=1;
      int64_t firstColumns=0;
      for(Value v:plan->operands){auto a=values.lookup(v);if(firstColumns && a.columns!=firstColumns)return fail(&op,"tensor min/max requires equal logical shapes");firstColumns=a.columns;operands.push_back(a.tensor);cols=std::max(cols,a.columns);}
      SmallVector<NamedAttribute> attrs;
      if(plan->scalar)attrs.push_back(attr(plan->operation=="top.LeakyRelu"?"alpha":"const_val",b.getF64FloatAttr(plan->scalar.getValueAsDouble())));
      out.kind=RowValue::Data;out.columns=cols;out.tensor=emit(plan->operation,operands,cols,attrs);
      if(!std::isnan(in[0].padding))out.padding=in[0].padding?in[1].padding:in[2].padding;
    } else if(isa<arith::AndIOp,arith::OrIOp,arith::XOrIOp>(op) && low) {
      if(in[0].kind!=RowValue::Condition || in[1].kind!=RowValue::Condition)return fail(&op,"row logical ops require comparisons");
      out.kind=RowValue::Condition;out.columns=std::max(in[0].columns,in[1].columns);
      out.tensor=emit(isa<arith::AndIOp>(op)?"top.Mul":isa<arith::OrIOp>(op)?"top.Max":"top.Sub",{materialize(in[0],out.columns),materialize(in[1],out.columns)},out.columns);
      if(isa<arith::XOrIOp>(op))out.tensor=emit("top.Abs",out.tensor,out.columns);
      if(!std::isnan(in[0].padding) && !std::isnan(in[1].padding))out.padding=isa<arith::AndIOp>(op)?bool(in[0].padding)&&bool(in[1].padding):isa<arith::OrIOp>(op)?bool(in[0].padding)||bool(in[1].padding):bool(in[0].padding)!=bool(in[1].padding);
    } else if(auto store=dyn_cast<ttir::StoreOp>(op)) {
      if(!op.getAttrs().empty() || in[0].kind!=RowValue::Pointer || in[0].argument!=int(outputArgument) || in[0].offset || in[1].kind!=RowValue::Data || in[1].columns!=output[1])return fail(&op,"incorrect store binding");
      if(output[1]==1) {
        if(in[0].row!=1 || in[0].lane || store.getMask())return fail(&op,"reduction store must write one scalar per row");
      } else if(in[0].row!=c || in[0].lane!=1 || in.size()!=3 || in[2].kind!=RowValue::Mask)return fail(&op,"store must cover each output row exactly once");
      returned=in[1].tensor;++stores;
    } else return fail(&op,"unsupported row operation");
    if(op.getNumResults())values[op.getResult(0)]=out;
  }
  if(stores!=1 || !returned)return fail(fn,"requires one row result store");
  if(returned.getDefiningOp<top::InputOp>()) {
    returned=emit("top.Copy",returned,c,{attr("shape",b.getI64ArrayAttr({1,1,r,c})),attr("input_stride",b.getI64ArrayAttr({r*c,r*c,c,1})),attr("output_stride",b.getI64ArrayAttr({r*c,r*c,c,1}))});
  }
  if(contract) {
    auto physical=RankedTensorType::get(contract->arguments.back().shape,b.getF32Type());
    if(returned.getType()!=physical)returned=shaped("top.Reshape",returned,physical.getShape(),{attr("shape",b.getI64ArrayAttr(physical.getShape()))});
    main.setType(b.getFunctionType(inputTypes,{physical}));
  }
  returned.getDefiningOp()->setLoc(NameLoc::get(b.getStringAttr("result")));
  b.create<func::ReturnOp>(fn.getLoc(),returned);
  // Remove source branches subsumed by select recovery and unused input ops.
  // No further symbolic evaluation takes place after this reverse walk.
  for(Operation &op:llvm::make_early_inc_range(llvm::reverse(*entry)))
    if(isOpTriviallyDead(&op))op.erase();
  fn.erase();
  module.setSymName("kernel");
  for(auto [key,value]:{std::pair{"module.chip","ALL"},{"module.platform","TPULANG"},{"module.state","TOP_F32"},{"module.top_run_mode","STATIC"},{"module.weight_file","weights.npz"}})module->setAttr(key,b.getStringAttr(value));
  return success();
}
}

namespace triton2tpu {
LogicalResult convertRows(ModuleOp m,ArrayRef<int64_t> x,ArrayRef<int64_t> y,int64_t grid,int64_t block,bool finite){return convertRowsImpl(m,x,y,grid,block,finite,nullptr);}
LogicalResult convertTensorRows(ModuleOp module,const TensorContract &c) {
  if(c.arguments.size()<2 || c.grid.size()!=3 || c.grid[1]!=1 || c.grid[2]!=1)return module.emitError("tensor rows require a one-dimensional static grid");
  auto shape=c.arguments.front().shape;auto output=c.arguments.back().shape;
  if(shape.size()<2 || shape.size()>3)return module.emitError("tensor rows require rank2/rank3 input");
  int64_t rows=1,outputs=1;for(unsigned i=0;i+1<shape.size();++i)rows*=shape[i];for(auto d:output)outputs*=d;
  if(outputs!=rows && outputs!=rows*shape.back())return module.emitError("tensor row output shape mismatch");
  auto fn=*module.getOps<ttir::FuncOp>().begin();int64_t block=0;
  for(auto range:fn.getBody().front().getOps<ttir::MakeRangeOp>()) {if(block && block!=range.getEnd())return fn.emitError("row ranges disagree");block=range.getEnd();}
  return convertRowsImpl(module,{rows,shape.back()},{rows,outputs/rows},c.grid[0],block,c.finite,&c);
}
}

namespace triton2tpu { namespace {
struct RowsPass : mlir::PassWrapper<RowsPass,mlir::OperationPass<mlir::ModuleOp>> {
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RowsPass)
 RowsPass()=default;RowsPass(const RowsPass &p):PassWrapper(p){}
 llvm::StringRef getArgument() const override{return "convert-ttir-rows-to-top";}
 llvm::StringRef getDescription() const override{return "Prove row addresses, reduction regions and padding identities, then recover Top expressions";}
 void getDependentDialects(DialectRegistry &r) const override {r.insert<top::TopDialect,func::FuncDialect>();}
 ListOption<int64_t> input{*this,"input-shape"},output{*this,"output-shape"};
 Option<int64_t> grid{*this,"grid",llvm::cl::init(0)},block{*this,"block",llvm::cl::init(0)};
 Option<bool> finite{*this,"finite-values",llvm::cl::init(false)},disjoint{*this,"disjoint-io",llvm::cl::init(false)};
 void runOnOperation() override {
  auto m=getOperation();
  if(!disjoint || m.getBody()->getOperations().size()!=1 || m.getOps<ttir::FuncOp>().empty()) {m.emitError("requires one TTIR function and disjoint IO");return signalPassFailure();}
  if(mlir::failed(convertRows(m,input,output,grid,block,finite)))signalPassFailure();
 }
};
}
void registerStructuredConversionPasses(){mlir::PassRegistration<RowsPass>();}
}
