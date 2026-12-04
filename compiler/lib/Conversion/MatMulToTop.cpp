#include "triton2tpu/IR/Dialects.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include <numeric>
using namespace mlir;
namespace triton2tpu {
namespace {
// Evaluate integer/address tensors exactly for EVERY launched program and lane.
// Floating tensors carry provenance, never computed host reference values.
struct Tile {
 enum Kind {Integer,Pointer,Zero,Loaded,Accumulator} kind=Integer;
 SmallVector<int64_t> shape,data,mask;
 int argument=-1;int64_t covered=0;bool biased=false,relu=false;
};
SmallVector<int64_t> dims(Type t) {if(auto r=dyn_cast<RankedTensorType>(t))return SmallVector<int64_t>(r.getShape());return {};}
int64_t elements(ArrayRef<int64_t> s) {return std::accumulate(s.begin(),s.end(),int64_t(1),std::multiplies<int64_t>());}
struct Proof {
 int64_t m,n,k,pm,pn,bm=0,bn=0;ArrayRef<int64_t> grid;
 bool hasBias=false;bool &provedRelu;
 llvm::DenseMap<Value,Tile> values;
 SmallVector<unsigned> &writes;
 LogicalResult fail(Operation *op,const Twine &why){return op->emitError("matmul semantics: ")<<why;}
 LogicalResult broadcast(Operation *op,Tile &a,ArrayRef<int64_t> target) {
  if(a.shape.size()!=target.size())return fail(op,"broadcast rank mismatch");
  auto source=a.shape;auto data=a.data;auto mask=a.mask;
  for(unsigned d=0;d<source.size();++d)if(source[d]!=1 && source[d]!=target[d])return fail(op,"invalid broadcast extent");
  a.shape.assign(target.begin(),target.end());a.data.resize(elements(target));if(!mask.empty())a.mask.resize(elements(target));
  for(int64_t i=0;i<elements(target);++i) {
   int64_t pos=i,at=0,stride=1;
   for(int d=target.size()-1;d>=0;--d){auto coordinate=pos%target[d];pos/=target[d];at+=(source[d]==1?0:coordinate)*stride;stride*=source[d];}
   a.data[i]=data[at];if(!mask.empty())a.mask[i]=mask[at];
  }
  return success();
 }
 LogicalResult block(Block &body,Tile *yielded=nullptr) {
  for(Operation &op:body) {
   if(isa<ttir::ReturnOp>(op))continue;
   SmallVector<Tile> in;
   for(Value v:op.getOperands()) {auto it=values.find(v);if(it==values.end())return fail(&op,"unproven SSA operand");in.push_back(it->second);}
   if(auto y=dyn_cast<scf::YieldOp>(op)) {if(!yielded || in.size()!=1)return fail(&op,"one accumulator yield required");*yielded=in[0];continue;}
   Tile out; if(op.getNumResults()){out.shape=dims(op.getResult(0).getType());out.data.resize(elements(out.shape));}
   if(auto c=dyn_cast<arith::ConstantOp>(op)) {
    Attribute a=c.getValue();
    if(auto d=dyn_cast<DenseElementsAttr>(a)) {
     if(!d.isSplat())return fail(&op,"requires splat constants");
     if(auto i=dyn_cast<DenseIntElementsAttr>(d))std::fill(out.data.begin(),out.data.end(),i.getSplatValue<APInt>().getSExtValue());
     else if(d.getElementType().isF32() && d.getSplatValue<APFloat>().isZero())out.kind=Tile::Zero;
     else return fail(&op,"only zero FP32 initialization is allowed");
    } else if(auto i=dyn_cast<IntegerAttr>(a))out.data[0]=i.getInt();
    else if(auto f=dyn_cast<FloatAttr>(a);f && f.getValue().isZero())out.kind=Tile::Zero;
    else return fail(&op,"unsupported scalar constant");
   } else if(auto p=dyn_cast<ttir::GetProgramIdOp>(op)) {
    if(p.getAxis()>1)return fail(&op,"matmul uses program axes0/1");out.data[0]=p.getAxis()==0?pm:pn;
   } else if(auto range=dyn_cast<ttir::MakeRangeOp>(op)) {
    if(range.getStart()!=0)return fail(&op,"range must start at zero");std::iota(out.data.begin(),out.data.end(),0);
   } else if(isa<ttir::SplatOp>(op)) {
    if(in[0].data.size()!=1)return fail(&op,"splat must originate from a scalar");
    out.kind=in[0].kind;out.argument=in[0].argument;std::fill(out.data.begin(),out.data.end(),in[0].data[0]);
   } else if(auto expand=dyn_cast<ttir::ExpandDimsOp>(op)) {
    out=in[0];int axis=expand.getAxis();
    if(axis<0 || axis>int(out.shape.size()))return fail(&op,"invalid expand axis");out.shape.insert(out.shape.begin()+axis,1);
    if(out.shape!=dims(expand.getResult().getType()))return fail(&op,"expand changes tensor elements");
   } else if(isa<ttir::BroadcastOp>(op)) {
    auto target=out.shape;out=in[0];if(failed(broadcast(&op,out,target)))return failure();
   } else if(isa<arith::AddIOp,arith::MulIOp,arith::AndIOp,arith::CmpIOp,ttir::AddPtrOp>(op)) {
    bool pointer=isa<ttir::AddPtrOp>(op);
    if(in.size()!=2 || in[1].kind!=Tile::Integer || in[0].kind!=(pointer?Tile::Pointer:Tile::Integer) || in[0].shape!=in[1].shape || in[0].shape!=out.shape)return fail(&op,"inconsistent integer or pointer tensor operands");
    out.kind=in[0].kind;out.argument=in[0].argument;
    for(unsigned j=0;j<out.data.size();++j) {
     int64_t a=in[0].data[j],b=in[1].data[j];__int128 result;
     if(auto cmp=dyn_cast<arith::CmpIOp>(op)) {if(cmp.getPredicate()!=arith::CmpIPredicate::slt)return fail(&op,"requires signed less-than bounds masks");result=a<b;}
     else if(isa<arith::MulIOp>(op))result=__int128(a)*b;
     else if(isa<arith::AndIOp>(op))result=a&b;
     else result=__int128(a)+b;
     if(result<INT32_MIN || result>INT32_MAX)return fail(&op,"address arithmetic overflows i32");out.data[j]=result;
    }
   } else if(auto load=dyn_cast<ttir::LoadOp>(op)) {
    if(!op.getAttrs().empty() || in.size()!=3 || in[0].kind!=Tile::Pointer || in[0].argument>(hasBias?2:1) || in[1].kind!=Tile::Integer || in[2].kind!=Tile::Zero ||
       in[0].shape!=out.shape || in[1].shape!=out.shape || in[2].shape!=out.shape || in[2].biased || in[2].relu)return fail(&op,"requires masked FP32 input loads with zero padding");
    int64_t length=in[0].argument==0?m*k:in[0].argument==1?k*n:n;
    for(unsigned i=0;i<in[0].data.size();++i)if(in[1].data[i] && (in[0].data[i]<0 || in[0].data[i]>=length))return fail(&op,"masked load accesses outside its tensor");
    out=in[0];out.kind=Tile::Loaded;out.mask=in[1].data;
   } else if(auto dot=dyn_cast<ttir::DotOp>(op)) {
    bool biasInit=hasBias && in[2].kind==Tile::Loaded && in[2].argument==2;
    if(in.size()!=3 || in[0].kind!=Tile::Loaded || in[1].kind!=Tile::Loaded || in[0].argument!=0 || in[1].argument!=1 ||
       in[0].shape.size()!=2 || in[1].shape.size()!=2 || out.shape.size()!=2 ||
       (in[2].kind!=Tile::Zero && in[2].kind!=Tile::Accumulator && !biasInit) || in[2].shape!=out.shape || in[2].biased || in[2].relu)
     return fail(&op,"dot must consume A/B loads and zero or the preceding FP32 accumulator");
    if(dot->hasAttr("inputPrecision") || dot->hasAttr("maxNumImpreciseAcc"))return fail(&op,"only default IEEE FP32 dot precision is supported");
    if(cast<RankedTensorType>(dot.getA().getType()).getElementType()!=Float32Type::get(op.getContext()) || cast<RankedTensorType>(dot.getB().getType()).getElementType()!=Float32Type::get(op.getContext()))return fail(&op,"dot inputs must be FP32");
    int64_t mt=in[0].shape[0],kt=in[0].shape[1],nt=in[1].shape[1],base=in[2].covered;
    if(mt<=0 || kt<=0 || nt<=0 || in[1].shape[0]!=kt || out.shape!=SmallVector<int64_t>({mt,nt}) || (bm && (bm!=mt || bn!=nt)))return fail(&op,"dot shape or tile geometry mismatch");
    bm=mt;bn=nt;
    if(grid[0]!=(m-1)/bm+1 || grid[1]!=(n-1)/bn+1 || base>=k)return fail(&op,"launch grid or K accumulation coverage mismatch");
    // Verify exact address and mask at every A/B tile element, including tails.
    for(int64_t i=0;i<mt;++i)for(int64_t j=0;j<kt;++j) {
     int64_t row=pm*mt+i,col=base+j,pos=i*kt+j;bool valid=row<m && col<k;
     if(bool(in[0].mask[pos])!=valid || (valid && in[0].data[pos]!=row*k+col))return fail(&op,"A indexing/mask differs from the proven matrix tile");
    }
    for(int64_t i=0;i<kt;++i)for(int64_t j=0;j<nt;++j) {
     int64_t row=base+i,col=pn*nt+j,pos=i*nt+j;bool valid=row<k && col<n;
     if(bool(in[1].mask[pos])!=valid || (valid && in[1].data[pos]!=row*n+col))return fail(&op,"B indexing/mask differs from the proven matrix tile");
    }
    if(biasInit) {
     if(kt<k)return fail(&op,"bias-initialized dot must cover the complete K dimension");
     for(int64_t i=0;i<mt;++i)for(int64_t j=0;j<nt;++j) {
      int64_t col=pn*nt+j,pos=i*nt+j;
      if(bool(in[2].mask[pos])!=(col<n) || (col<n && in[2].data[pos]!=col))return fail(&op,"incorrect dot bias initializer");
     }
    }
    out.kind=Tile::Accumulator;out.covered=base+kt;out.biased=biasInit;
   } else if(isa<arith::AddFOp>(op)) {
    if(!hasBias || in[0].kind!=Tile::Accumulator || in[0].covered<k || in[0].biased || in[0].relu || in[1].kind!=Tile::Loaded || in[1].argument!=2 || in[1].shape!=in[0].shape || out.shape!=in[0].shape || cast<arith::AddFOp>(op).getFastmath()!=arith::FastMathFlags::none)return fail(&op,"bias must add the completed dot and broadcast Bias[N] once");
    for(int64_t i=0;i<bm;++i)for(int64_t j=0;j<bn;++j) {
     int64_t col=pn*bn+j,pos=i*bn+j;
     if(bool(in[1].mask[pos])!=(col<n) || (col<n && in[1].data[pos]!=col))return fail(&op,"incorrect bias broadcast index or mask");
    }
    out=in[0];out.biased=true;
   } else if(isa<arith::MaxNumFOp,arith::MaximumFOp>(op)) {
    if(in[0].kind!=Tile::Accumulator || in[0].covered<k || in[0].relu || in[1].kind!=Tile::Zero || cast<arith::ArithFastMathInterface>(op).getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none)return fail(&op,"ReLU must consume the completed finite accumulator");
    out=in[0];out.relu=true;
   } else if(auto loop=dyn_cast<scf::ForOp>(op)) {
    if(in.size()!=4 || loop.getNumResults()!=1 || in[0].kind!=Tile::Integer || in[1].kind!=Tile::Integer || in[2].kind!=Tile::Integer ||
       !in[0].shape.empty() || !in[1].shape.empty() || !in[2].shape.empty() || in[0].data[0]!=0 || in[2].data[0]!=1 || in[1].data[0]<=0 || in[1].data[0]>k)
      return fail(&op,"requires static zero-based K loop with step1 and one accumulator");
    Tile acc=in[3];
    for(int64_t i=0;i<in[1].data[0];++i) {
     Tile iv;iv.data={i};values[loop.getInductionVar()]=iv;values[loop.getRegionIterArgs()[0]]=acc;
     if(failed(block(*loop.getBody(),&acc)))return failure();
    }
    out=acc;
   } else if(auto store=dyn_cast<ttir::StoreOp>(op)) {
    if(!op.getAttrs().empty() || in.size()!=3 || in[0].kind!=Tile::Pointer || in[0].argument!=(hasBias?3:2) || in[1].kind!=Tile::Accumulator || in[2].kind!=Tile::Integer ||
       in[0].shape!=SmallVector<int64_t>({bm,bn}) || in[1].shape!=in[0].shape || in[2].shape!=in[0].shape || in[1].covered<k || in[1].biased!=hasBias)
      return fail(&op,"store requires a complete dot accumulator and matching output tile");
    provedRelu=in[1].relu;
    for(int64_t i=0;i<bm;++i)for(int64_t j=0;j<bn;++j) {
     int64_t row=pm*bm+i,col=pn*bn+j,pos=i*bn+j;bool valid=row<m && col<n;
     if(bool(in[2].data[pos])!=valid || (valid && in[0].data[pos]!=row*n+col))return fail(&op,"output address or tail mask mismatch");
     if(valid && ++writes[row*n+col]!=1)return fail(&op,"overlapping output stores");
    }
   } else return fail(&op,"unsupported matmul operation");
   if(op.getNumResults()!=0) {
    if(op.getNumResults()!=1)return fail(&op,"only single-result operations are supported");values[op.getResult(0)]=std::move(out);
   }
  }
  return success();
 }
};
struct MatMulPass : PassWrapper<MatMulPass,OperationPass<ModuleOp>> {
 MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MatMulPass)
 MatMulPass()=default;MatMulPass(const MatMulPass &p):PassWrapper(p){}
 StringRef getArgument()const override{return "convert-ttir-matmul-to-top";}
 StringRef getDescription()const override{return "Prove tiled dot/K-loop coverage and recover a static FP32 MatMul";}
 void getDependentDialects(DialectRegistry &r) const override {r.insert<top::TopDialect,func::FuncDialect>();}
 ListOption<int64_t> left{*this,"left-shape"},right{*this,"right-shape"},grid{*this,"grid-shape"};
 Option<int64_t> blockSize{*this,"block",llvm::cl::init(0)};
 Option<bool> hasBias{*this,"bias",llvm::cl::init(false)};
 Option<bool> constant{*this,"constant-right",llvm::cl::init(false)},disjoint{*this,"disjoint-io",llvm::cl::init(false)},finite{*this,"finite-values",llvm::cl::init(false)};
 void runOnOperation()override {
  auto module=getOperation();auto fns=module.getOps<ttir::FuncOp>();
  auto reject=[&](StringRef why){module.emitError("matmul semantics: ")<<why;signalPassFailure();};
  if(!disjoint || !finite || left.size()!=2 || right.size()!=2 || grid.size()!=2 || left[1]!=right[0] || grid[0]<=0 || grid[1]<=0 || module.getBody()->getOperations().size()!=1 || !llvm::hasSingleElement(fns))return reject("requires finite disjoint static rank2 matrices and a 2D grid");
  for(auto d:left)if(d<=0 || d>INT32_MAX)return reject("positive static i32 matrix extents required");
  for(auto d:right)if(d<=0 || d>INT32_MAX)return reject("positive static i32 matrix extents required");
  if(__int128(left[0])*left[1]>INT32_MAX || __int128(right[0])*right[1]>INT32_MAX || __int128(left[0])*right[1]>INT32_MAX)return reject("matrix element count exceeds i32");
  auto fn=*fns.begin();auto &body=fn.getBody().front();
  if(body.getNumArguments()!=(hasBias?4:3))return reject("requires A, B, output pointers");
  SmallVector<unsigned> writes(left[0]*right[1],0);bool relu=false;
  for(int64_t p=0;p<grid[0];++p)for(int64_t q=0;q<grid[1];++q) {
   Proof proof{left[0],right[1],left[1],p,q,0,0,grid,hasBias,relu,llvm::DenseMap<Value,Tile>(),writes};
   for(auto [i,arg]:llvm::enumerate(body.getArguments())) {Tile t;t.kind=Tile::Pointer;t.argument=i;t.data={0};proof.values[arg]=t;}
   if(failed(proof.block(body)))return signalPassFailure();
   if(proof.bm!=blockSize)return reject("dot M tile differs from declared block");
  }
  if(llvm::any_of(writes,[](unsigned n){return n!=1;}))return reject("output coverage is incomplete");
  OpBuilder b(fn);auto ta=RankedTensorType::get(left,b.getF32Type()),tb=RankedTensorType::get(right,b.getF32Type()),tz=RankedTensorType::get({left[0],right[1]},b.getF32Type());
  auto biasType=RankedTensorType::get({right[1]},b.getF32Type());
  SmallVector<Type> args{ta};if(!constant){args.push_back(tb);if(hasBias)args.push_back(biasType);}
  auto main=b.create<func::FuncOp>(fn.getLoc(),"main",b.getFunctionType(args,{tz}));
  b.setInsertionPointToStart(main.addEntryBlock());
  auto emit=[&](StringRef name,StringRef loc,Type type,ValueRange operands) {
   OperationState s(NameLoc::get(b.getStringAttr(loc)),name);s.addOperands(operands);s.addTypes(type);return b.create(s)->getResult(0);
  };
  Value a=emit("top.Input","X",ta,main.getArgument(0));
  Value w=constant?emit("top.Weight","W",tb,{}):emit("top.Input","Y",tb,main.getArgument(1));
  Value none=emit("top.None","none",b.getNoneType(),{});
  Value bias=hasBias?(constant?emit("top.Weight","B",biasType,{}):emit("top.Input","X2",biasType,main.getArgument(2))):none;
  // The pinned CV181X runtime MatMul-bias codegen drops a runtime bias.
  // Keep runtime bias as an explicit broadcast Add; frozen bias is supported.
  Value result=emit("top.MatMul",(relu || (hasBias && !constant))?"matmul":"result",tz,{a,w,constant?bias:none});
  result.getDefiningOp()->setAttr("right_transpose",b.getBoolAttr(false));
  result.getDefiningOp()->setAttr("keep_dims",b.getBoolAttr(true));
  if(hasBias && !constant) {
   // A real Copy also prevents the pinned TPU optimizer from re-fusing the
   // runtime Add into MatMul (which drops bias/activation in this target).
   result=emit("top.Copy","matmul_copy",tz,result);
   auto copy=result.getDefiningOp();
   copy->setAttr("shape",b.getI64ArrayAttr({1,1,left[0],right[1]}));
   auto strides=b.getI64ArrayAttr({left[0]*right[1],left[0]*right[1],right[1],1});
   copy->setAttr("input_stride",strides);copy->setAttr("output_stride",strides);
   Value shaped=emit("top.Reshape","bias_row",RankedTensorType::get({1,right[1]},b.getF32Type()),bias);
   shaped.getDefiningOp()->setAttr("shape",b.getI64ArrayAttr({1,right[1]}));
   result=emit("top.Add",relu?"biased":"result",tz,{result,shaped});
  }
  if(relu)result=emit("top.Relu","result",tz,result);
  b.create<func::ReturnOp>(fn.getLoc(),result);fn.erase();module.setSymName("kernel");
  for(auto [key,value]:{std::pair{"module.chip","ALL"},{"module.platform","TPULANG"},{"module.state","TOP_F32"},{"module.top_run_mode","STATIC"},{"module.weight_file","weights.npz"}})module->setAttr(key,b.getStringAttr(value));
 }
};
}
void registerMatMulConversionPass(){PassRegistration<MatMulPass>();}
}
