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
 bool hasBias=false,allowLow=false;bool &provedRelu;
 llvm::DenseMap<Value,Tile> values;
 SmallVector<unsigned> &writes;
 int64_t batchid=0,aBase=0,bBase=0,zBase=0,aLength=0,bLength=0;bool transA=false,transB=false;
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
     if(auto i=dyn_cast<DenseIntElementsAttr>(d))std::fill(out.data.begin(),out.data.end(),i.getElementType().isInteger(1)?int64_t(i.getSplatValue<APInt>().getZExtValue()):i.getSplatValue<APInt>().getSExtValue());
     else if(isa<FloatType>(d.getElementType()) && d.getSplatValue<APFloat>().isZero())out.kind=Tile::Zero;
     else return fail(&op,"only zero FP32 initialization is allowed");
    } else if(auto i=dyn_cast<IntegerAttr>(a))out.data[0]=i.getType().isInteger(1)?int64_t(i.getValue().getZExtValue()):i.getInt();
    else if(auto f=dyn_cast<FloatAttr>(a);f && f.getValue().isZero())out.kind=Tile::Zero;
    else return fail(&op,"unsupported scalar constant");
   } else if(auto p=dyn_cast<ttir::GetProgramIdOp>(op)) {
    if(p.getAxis()>2)return fail(&op,"matmul uses program axes0/1/2");out.data[0]=p.getAxis()==0?pm:p.getAxis()==1?pn:batchid;
   } else if(auto range=dyn_cast<ttir::MakeRangeOp>(op)) {
    if(range.getStart()!=0)return fail(&op,"range must start at zero");std::iota(out.data.begin(),out.data.end(),0);
   } else if(isa<ttir::SplatOp>(op)) {
    if(in[0].data.size()!=1)return fail(&op,"splat must originate from a scalar");
    out.kind=in[0].kind;out.argument=in[0].argument;std::fill(out.data.begin(),out.data.end(),in[0].data[0]);
   } else if(auto expand=dyn_cast<ttir::ExpandDimsOp>(op)) {
    out=in[0];int axis=expand.getAxis();
    if(axis<0 || axis>int(out.shape.size()))return fail(&op,"invalid expand axis");out.shape.insert(out.shape.begin()+axis,1);
    if(out.shape!=dims(expand.getResult().getType()))return fail(&op,"expand changes tensor elements");
   } else if(isa<ttir::TransOp,ttir::ReshapeOp>(op)) {
    if(in[0].kind==Tile::Accumulator)return fail(&op,"accumulator layout transforms need a separate output proof");
    if(cast<RankedTensorType>(op.getOperand(0).getType()).getElementType()!=cast<RankedTensorType>(op.getResult(0).getType()).getElementType())return fail(&op,"layout transforms must preserve element types");
    auto shape=out.shape;out=in[0];out.shape=shape;
    if(elements(shape)!=elements(in[0].shape))return fail(&op,"layout transform changes tile element count");
    if(auto trans=dyn_cast<ttir::TransOp>(op)) {
      auto order=trans.getOrder();SmallVector<bool> seen(shape.size(),false);
      if(order.size()!=shape.size() || shape.size()!=in[0].shape.size())return fail(&op,"transpose rank mismatch");
      for(auto [i,d]:llvm::enumerate(order)){if(d<0 || d>=int(shape.size()) || seen[d] || shape[i]!=in[0].shape[d])return fail(&op,"invalid tile transpose");seen[d]=true;}
      for(int64_t i=0;i<elements(shape);++i){int64_t q=i,old=0,stride=1;SmallVector<int64_t> coords(shape.size());for(int d=shape.size()-1;d>=0;--d){coords[order[d]]=q%shape[d];q/=shape[d];}for(int d=shape.size()-1;d>=0;--d){old+=coords[d]*stride;stride*=in[0].shape[d];}out.data[i]=in[0].data[old];if(!out.mask.empty())out.mask[i]=in[0].mask[old];}
    }
   } else if(isa<ttir::BroadcastOp>(op)) {
    auto target=out.shape;out=in[0];if(failed(broadcast(&op,out,target)))return failure();
   } else if(isa<arith::AddIOp,arith::SubIOp,arith::MulIOp,arith::AndIOp,arith::OrIOp,arith::XOrIOp,arith::ShLIOp,arith::ShRSIOp,arith::ShRUIOp,arith::CmpIOp,ttir::AddPtrOp,arith::DivSIOp,arith::RemSIOp>(op)) {
    bool pointer=isa<ttir::AddPtrOp>(op);
    Type element=op.getOperand(pointer?1:0).getType();if(auto t=dyn_cast<RankedTensorType>(element))element=t.getElementType();
    auto cmp=dyn_cast<arith::CmpIOp>(op);bool boolOp=isa<arith::AndIOp,arith::OrIOp,arith::XOrIOp>(op) || (cmp && (cmp.getPredicate()==arith::CmpIPredicate::eq || cmp.getPredicate()==arith::CmpIPredicate::ne));
    if(!element.isInteger(32) && !(element.isInteger(1) && boolOp))return fail(&op,"requires i32 indices or boolean mask logic");
    if(in.size()!=2 || in[1].kind!=Tile::Integer || in[0].kind!=(pointer?Tile::Pointer:Tile::Integer) || in[0].shape!=in[1].shape || in[0].shape!=out.shape)return fail(&op,"inconsistent integer or pointer tensor operands");
    out.kind=in[0].kind;out.argument=in[0].argument;
    for(unsigned j=0;j<out.data.size();++j) {
     int64_t a=in[0].data[j],b=in[1].data[j];__int128 result;
     if(auto cmp=dyn_cast<arith::CmpIOp>(op)) {switch(cmp.getPredicate()){
      case arith::CmpIPredicate::eq:result=a==b;break;case arith::CmpIPredicate::ne:result=a!=b;break;
      case arith::CmpIPredicate::slt:result=a<b;break;case arith::CmpIPredicate::sle:result=a<=b;break;case arith::CmpIPredicate::sgt:result=a>b;break;case arith::CmpIPredicate::sge:result=a>=b;break;
      case arith::CmpIPredicate::ult:result=uint32_t(a)<uint32_t(b);break;case arith::CmpIPredicate::ule:result=uint32_t(a)<=uint32_t(b);break;case arith::CmpIPredicate::ugt:result=uint32_t(a)>uint32_t(b);break;case arith::CmpIPredicate::uge:result=uint32_t(a)>=uint32_t(b);break;}
     }
     else if(isa<arith::MulIOp>(op))result=__int128(a)*b;
     else if(isa<arith::SubIOp>(op))result=__int128(a)-b;
     else if(isa<arith::AndIOp>(op))result=a&b;else if(isa<arith::OrIOp>(op))result=a|b;else if(isa<arith::XOrIOp>(op))result=a^b;
     else if(isa<arith::ShLIOp,arith::ShRSIOp,arith::ShRUIOp>(op)){if(b<0 || b>=32)return fail(&op,"undefined i32 shift");result=isa<arith::ShLIOp>(op)?__int128(a)*(int64_t(1)<<b):isa<arith::ShRSIOp>(op)?int64_t(int32_t(a)>>b):int64_t(uint32_t(a)>>b);}
     else if(isa<arith::DivSIOp,arith::RemSIOp>(op)){if(b<=0)return fail(&op,"requires positive batch divisor");result=isa<arith::DivSIOp>(op)?a/b:a%b;}
     else result=__int128(a)+b;
     if(result<INT32_MIN || result>INT32_MAX)return fail(&op,"address arithmetic overflows i32");out.data[j]=result;
    }
   } else if(auto load=dyn_cast<ttir::LoadOp>(op)) {
    if(!op.getAttrs().empty() || in.size()!=3 || in[0].kind!=Tile::Pointer || in[0].argument>(hasBias?2:1) || in[1].kind!=Tile::Integer || in[2].kind!=Tile::Zero ||
       in[0].shape!=out.shape || in[1].shape!=out.shape || in[2].shape!=out.shape || in[2].biased || in[2].relu)return fail(&op,"requires masked FP32 input loads with zero padding");
    int64_t length=in[0].argument==0?(aLength?aLength:m*k):in[0].argument==1?(bLength?bLength:k*n):n;
    for(unsigned i=0;i<in[0].data.size();++i)if(in[1].data[i] && (in[0].data[i]<0 || in[0].data[i]>=length))return fail(&op,"masked load accesses outside its tensor");
    out=in[0];out.kind=Tile::Loaded;out.mask=in[1].data;
   } else if(auto dot=dyn_cast<ttir::DotOp>(op)) {
    bool biasInit=hasBias && in[2].kind==Tile::Loaded && in[2].argument==2;
    if(in.size()!=3 || in[0].kind!=Tile::Loaded || in[1].kind!=Tile::Loaded || in[0].argument!=0 || in[1].argument!=1 ||
       in[0].shape.size()!=2 || in[1].shape.size()!=2 || out.shape.size()!=2 ||
       (in[2].kind!=Tile::Zero && in[2].kind!=Tile::Accumulator && !biasInit) || in[2].shape!=out.shape || in[2].biased || in[2].relu)
     return fail(&op,"dot must consume A/B loads and zero or the preceding FP32 accumulator");
    if(dot->hasAttr("inputPrecision") || dot->hasAttr("maxNumImpreciseAcc"))return fail(&op,"only default IEEE FP32 dot precision is supported");
    auto dtype=[](Value v){return cast<RankedTensorType>(v.getType()).getElementType();};
    auto supported=[&](Type t){return t.isF32() || (allowLow && (t.isF16() || t.isBF16()));};
    if(!supported(dtype(dot.getA())) || dtype(dot.getA())!=dtype(dot.getB()) || !dtype(dot.getC()).isF32() || !dtype(dot.getResult()).isF32())return fail(&op,"dot requires matching supported input types and an FP32 accumulator/result");
    int64_t mt=in[0].shape[0],kt=in[0].shape[1],nt=in[1].shape[1],base=in[2].covered;
    if(mt<=0 || kt<=0 || nt<=0 || in[1].shape[0]!=kt || out.shape!=SmallVector<int64_t>({mt,nt}) || (bm && (bm!=mt || bn!=nt)))return fail(&op,"dot shape or tile geometry mismatch");
    bm=mt;bn=nt;
    if(grid[0]!=(m-1)/bm+1 || grid[1]!=(n-1)/bn+1 || base>=k)return fail(&op,"launch grid or K accumulation coverage mismatch");
    // Verify exact address and mask at every A/B tile element, including tails.
    for(int64_t i=0;i<mt;++i)for(int64_t j=0;j<kt;++j) {
     int64_t row=pm*mt+i,col=base+j,pos=i*kt+j;bool valid=row<m && col<k;
     if(bool(in[0].mask[pos])!=valid || (valid && in[0].data[pos]!=aBase+(transA?col*m+row:row*k+col)))return fail(&op,"A indexing/mask differs from the proven matrix tile");
    }
    for(int64_t i=0;i<kt;++i)for(int64_t j=0;j<nt;++j) {
     int64_t row=base+i,col=pn*nt+j,pos=i*nt+j;bool valid=row<k && col<n;
     if(bool(in[1].mask[pos])!=valid || (valid && in[1].data[pos]!=bBase+(transB?col*k+row:row*n+col)))return fail(&op,"B indexing/mask differs from the proven matrix tile");
    }
    if(biasInit) {
     if(kt<k)return fail(&op,"bias-initialized dot must cover the complete K dimension");
     for(int64_t i=0;i<mt;++i)for(int64_t j=0;j<nt;++j) {
      int64_t col=pn*nt+j,pos=i*nt+j;
      if(bool(in[2].mask[pos])!=(col<n) || (col<n && in[2].data[pos]!=col))return fail(&op,"incorrect dot bias initializer");
     }
    }
    out.kind=Tile::Accumulator;out.covered=base+kt;out.biased=biasInit;
   } else if(isa<arith::ExtFOp,arith::TruncFOp>(op)) {
    Type from=cast<RankedTensorType>(op.getOperand(0).getType()).getElementType(),to=cast<RankedTensorType>(op.getResult(0).getType()).getElementType();
    auto fp=[](Type t){return t.isF16() || t.isBF16() || t.isF32();};
    if(!allowLow || !fp(from) || !fp(to) || (in[0].kind!=Tile::Loaded && in[0].kind!=Tile::Accumulator) || in[0].shape!=out.shape)return fail(&op,"unsupported source precision cast");
    out=in[0];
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
       !in[0].shape.empty() || !in[1].shape.empty() || !in[2].shape.empty() || in[2].data[0]<=0 || in[1].data[0]<=in[0].data[0] || (in[1].data[0]-in[0].data[0]-1)/in[2].data[0]+1>k)
      return fail(&op,"requires static zero-based K loop with step1 and one accumulator");
    if(in[0].data[0]+((in[1].data[0]-in[0].data[0]-1)/in[2].data[0]+1)*in[2].data[0]>INT32_MAX)return fail(&op,"K loop induction overflows i32");
    Tile acc=in[3];
    for(int64_t i=in[0].data[0];i<in[1].data[0];i+=in[2].data[0]) {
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
     if(bool(in[2].data[pos])!=valid || (valid && in[0].data[pos]!=zBase+row*n+col))return fail(&op,"output address or tail mask mismatch");
     if(valid && ++writes[zBase+row*n+col]!=1)return fail(&op,"overlapping output stores");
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
 Option<bool> transA{*this,"left-transpose",llvm::cl::init(false)},transB{*this,"right-transpose",llvm::cl::init(false)};
 Option<bool> allowLow{*this,"low-precision",llvm::cl::init(false)};
 Option<bool> hasBias{*this,"bias",llvm::cl::init(false)};
 Option<bool> constant{*this,"constant-right",llvm::cl::init(false)},disjoint{*this,"disjoint-io",llvm::cl::init(false)},finite{*this,"finite-values",llvm::cl::init(false)};
 void runOnOperation()override {
  auto module=getOperation();auto fns=module.getOps<ttir::FuncOp>();
  auto reject=[&](StringRef why){module.emitError("matmul semantics: ")<<why;signalPassFailure();};
  if(!disjoint || !finite || left.size()<2 || left.size()>4 || right.size()<2 || right.size()>4 || (grid.size()!=2 && grid.size()!=3) || module.getBody()->getOperations().size()!=1 || !llvm::hasSingleElement(fns))return reject("requires finite disjoint static rank2..4 matrices and a 2D/3D grid");
  for(auto shape:{ArrayRef<int64_t>(left),ArrayRef<int64_t>(right)}){__int128 size=1;for(auto d:shape){if(d<=0 || d>INT32_MAX)return reject("positive static i32 matrix extents required");size*=d;if(size>INT32_MAX)return reject("matrix element count exceeds i32");}}
  int64_t m=left[left.size()-(transA?1:2)],k=left[left.size()-(transA?2:1)],n=right[right.size()-(transB?2:1)];
  if(k!=right[right.size()-(transB?1:2)])return reject("matrix K dimensions disagree");
  unsigned rank=std::max(left.size(),right.size());SmallVector<int64_t> ab(rank-2,1),bb(rank-2,1),batch(rank-2);
  for(unsigned i=0;i+2<left.size();++i)ab[rank-left.size()+i]=left[i];
  for(unsigned i=0;i+2<right.size();++i)bb[rank-right.size()+i]=right[i];
  for(unsigned i=0;i<batch.size();++i){if(ab[i]!=bb[i] && ab[i]!=1 && bb[i]!=1)return reject("batch shapes do not broadcast");batch[i]=std::max(ab[i],bb[i]);}
  int64_t batches=elements(batch);
  if(grid[0]<=0 || grid[1]<=0 || (grid.size()==3?grid[2]:1)!=batches)return reject("batch grid coverage mismatch");
  if(__int128(elements(left))>INT32_MAX || __int128(elements(right))>INT32_MAX || __int128(batches)*m*n>INT32_MAX)return reject("matrix element count exceeds i32");
  auto fn=*fns.begin();auto &body=fn.getBody().front();
  if(body.getNumArguments()!=(hasBias?4:3))return reject("requires A, B, output pointers");
  SmallVector<unsigned> writes(batches*m*n,0);bool relu=false;
  auto batchIndex=[&](int64_t index,ArrayRef<int64_t> shape){int64_t at=0,stride=1;for(int d=batch.size()-1;d>=0;--d){int64_t coord=index%batch[d];index/=batch[d];at+=(shape[d]==1?0:coord)*stride;stride*=shape[d];}return at;};
  for(int64_t batchid=0;batchid<batches;++batchid)for(int64_t p=0;p<grid[0];++p)for(int64_t q=0;q<grid[1];++q) {
   Proof proof{m,n,k,p,q,0,0,grid,hasBias,allowLow,relu,llvm::DenseMap<Value,Tile>(),writes};
   proof.batchid=batchid;proof.aBase=batchIndex(batchid,ab)*m*k;proof.bBase=batchIndex(batchid,bb)*k*n;proof.zBase=batchid*m*n;proof.aLength=elements(left);proof.bLength=elements(right);proof.transA=transA;proof.transB=transB;
   for(auto [i,arg]:llvm::enumerate(body.getArguments())) {Tile t;t.kind=Tile::Pointer;t.argument=i;t.data={0};proof.values[arg]=t;}
   if(failed(proof.block(body)))return signalPassFailure();
   if(proof.bm!=blockSize)return reject("dot M tile differs from declared block");
  }
  if(llvm::any_of(writes,[](unsigned n){return n!=1;}))return reject("output coverage is incomplete");
  SmallVector<int64_t> outputShape=batch;outputShape.append({m,n});
  OpBuilder b(fn);auto ta=RankedTensorType::get(left,b.getF32Type()),tb=RankedTensorType::get(right,b.getF32Type()),tz=RankedTensorType::get(outputShape,b.getF32Type());
  auto biasType=RankedTensorType::get({n},b.getF32Type());
  SmallVector<Type> args{ta};if(!constant){args.push_back(tb);if(hasBias)args.push_back(biasType);}
  auto main=b.create<func::FuncOp>(fn.getLoc(),"main",b.getFunctionType(args,{tz}));
  b.setInsertionPointToStart(main.addEntryBlock());
  auto emit=[&](StringRef name,StringRef loc,Type type,ValueRange operands) {
   OperationState s(NameLoc::get(b.getStringAttr(loc)),name);s.addOperands(operands);s.addTypes(type);return b.create(s)->getResult(0);
  };
  Value a=emit("top.Input","X",ta,main.getArgument(0));
  Value w=constant?emit("top.Weight","W",tb,{}):emit("top.Input","Y",tb,main.getArgument(1));
  auto canonical=[&](Value value,SmallVector<int64_t> shape,bool transpose,ArrayRef<int64_t> sourceBatch,StringRef prefix){
   if(transpose){SmallVector<int64_t> order(shape.size());std::iota(order.begin(),order.end(),0);std::swap(order[order.size()-1],order[order.size()-2]);std::swap(shape[shape.size()-1],shape[shape.size()-2]);value=emit("top.Permute",(prefix+"_transpose").str(),RankedTensorType::get(shape,b.getF32Type()),value);value.getDefiningOp()->setAttr("order",b.getI64ArrayAttr(order));}
   SmallVector<int64_t> expanded(sourceBatch.begin(),sourceBatch.end());expanded.append({shape[shape.size()-2],shape.back()});
   if(shape!=expanded){value=emit("top.Reshape",(prefix+"_rank").str(),RankedTensorType::get(expanded,b.getF32Type()),value);value.getDefiningOp()->setAttr("shape",b.getI64ArrayAttr(expanded));}
   auto full=expanded;SmallVector<int64_t> factors(full.size(),1);for(unsigned i=0;i<batch.size();++i){factors[i]=batch[i]/full[i];full[i]=batch[i];}
   if(full!=expanded){value=emit("top.Tile",(prefix+"_broadcast").str(),RankedTensorType::get(full,b.getF32Type()),value);value.getDefiningOp()->setAttr("tile",b.getI64ArrayAttr(factors));}
   return value;
  };
  a=canonical(a,SmallVector<int64_t>(left.begin(),left.end()),transA,ab,"left");w=canonical(w,SmallVector<int64_t>(right.begin(),right.end()),transB,bb,"right");
  if(rank>2) {
   auto barrier=[&](Value v,StringRef name){auto count=cast<RankedTensorType>(v.getType()).getNumElements();auto result=emit("top.Copy",name,v.getType(),v);result.getDefiningOp()->setAttr("shape",b.getI64ArrayAttr({1,1,1,count}));result.getDefiningOp()->setAttr("input_stride",b.getI64ArrayAttr({count,count,count,1}));result.getDefiningOp()->setAttr("output_stride",b.getI64ArrayAttr({count,count,count,1}));return result;};
   a=barrier(a,"left_batch_copy");w=barrier(w,"right_batch_copy");
  }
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
   copy->setAttr("shape",b.getI64ArrayAttr({1,batches,m,n}));
   auto strides=b.getI64ArrayAttr({batches*m*n,m*n,n,1});
   copy->setAttr("input_stride",strides);copy->setAttr("output_stride",strides);
   Value shaped=emit("top.Reshape","bias_row",RankedTensorType::get({1,n},b.getF32Type()),bias);
   shaped.getDefiningOp()->setAttr("shape",b.getI64ArrayAttr({1,n}));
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
