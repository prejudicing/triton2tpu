#include "triton2tpu/Analysis/SpatialDiscovery.h"
#include "triton2tpu/Analysis/IntegerProgram.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseMap.h"
#include <set>
#include <map>
#include <functional>
#include "mlir/IR/Diagnostics.h"
#include <numeric>
using namespace mlir;
namespace triton2tpu { namespace {
using Code=IndexCode;
struct Pointer {int argument,index;};
struct Read {Pointer pointer;int mask;};
struct Access {
 ttir::FuncOp fn;int64_t block,channels;
 IntegerProgram program;DenseMap<Value,int> integers,loads;DenseMap<Value,Pointer> pointers;
 SmallVector<Read> reads;SmallVector<std::pair<int,int>> products;
 Access(ttir::FuncOp f,int64_t b,int64_t c):fn(f),block(b),channels(c){}
 LogicalResult error(Operation *op,StringRef why){return op->emitError("spatial discovery: ")<<why;}
 LogicalResult visit(Block &body) {
  for(Operation &op:body) {
   if(auto c=dyn_cast<arith::ConstantOp>(op)) {
    Attribute a=c.getValue();if(auto d=dyn_cast<DenseIntElementsAttr>(a);d && d.isSplat())integers[c.getResult()]=program.add(Code::Constant,-1,-1,d.getElementType().isInteger(1)?d.getSplatValue<APInt>().getZExtValue():d.getSplatValue<APInt>().getSExtValue());
    else if(auto i=dyn_cast<IntegerAttr>(a))integers[c.getResult()]=program.add(Code::Constant,-1,-1,i.getType().isInteger(1)?int64_t(i.getValue().getZExtValue()):i.getInt());
   } else if(auto pid=dyn_cast<ttir::GetProgramIdOp>(op)) {
    if(pid.getAxis()!=0)return error(&op,"requires flat spatial launch");integers[pid.getResult()]=program.add(Code::Program);
   } else if(auto range=dyn_cast<ttir::MakeRangeOp>(op)) {
    if(range.getStart()!=0 || range.getEnd()!=block)return error(&op,"range differs from spatial block");integers[range.getResult()]=program.add(Code::Lane);
   } else if(auto splat=dyn_cast<ttir::SplatOp>(op)) {
    if(integers.count(splat.getSrc()))integers[splat.getResult()]=integers.lookup(splat.getSrc());
    else if(pointers.count(splat.getSrc())){auto p=pointers.lookup(splat.getSrc());pointers[splat.getResult()]=p;}
    else if(loads.count(splat.getSrc()))loads[splat.getResult()]=loads.lookup(splat.getSrc());
   } else if(auto ptr=dyn_cast<ttir::AddPtrOp>(op)) {
    if(!pointers.count(ptr.getPtr()) || !integers.count(ptr.getOffset()))return error(&op,"unknown pointer/index provenance");auto p=pointers.lookup(ptr.getPtr());p.index=program.add(Code::Add,p.index,integers.lookup(ptr.getOffset()));pointers[ptr.getResult()]=p;
   } else if(isa<arith::AddIOp,arith::SubIOp,arith::MulIOp,arith::DivSIOp,arith::RemSIOp,arith::AndIOp,arith::OrIOp,arith::XOrIOp,arith::ShLIOp,arith::ShRSIOp,arith::ShRUIOp,arith::CmpIOp>(op)) {
    if(!integers.count(op.getOperand(0)) || !integers.count(op.getOperand(1)))return error(&op,"unknown integer SSA");
    Code code=isa<arith::AddIOp>(op)?Code::Add:isa<arith::SubIOp>(op)?Code::Sub:isa<arith::MulIOp>(op)?Code::Mul:isa<arith::DivSIOp>(op)?Code::Div:isa<arith::RemSIOp>(op)?Code::Rem:isa<arith::AndIOp>(op)?Code::And:isa<arith::OrIOp>(op)?Code::Or:isa<arith::XOrIOp>(op)?Code::Xor:isa<arith::ShLIOp>(op)?Code::Shl:isa<arith::ShRSIOp>(op)?Code::ShrS:isa<arith::ShRUIOp>(op)?Code::ShrU:Code::Compare;
    auto cmp=dyn_cast<arith::CmpIOp>(op);integers[op.getResult(0)]=program.add(code,integers.lookup(op.getOperand(0)),integers.lookup(op.getOperand(1)),cmp?int64_t(cmp.getPredicate()):0);
   } else if(auto load=dyn_cast<ttir::LoadOp>(op)) {
    if(!pointers.count(load.getPtr()) || !integers.count(load.getMask()))return error(&op,"load requires static address/mask");loads[load.getResult()]=reads.size();reads.push_back({pointers.lookup(load.getPtr()),integers.lookup(load.getMask())});
   } else if(isa<arith::ExtFOp,arith::TruncFOp>(op)) {
    if(loads.count(op.getOperand(0)))loads[op.getResult(0)]=loads.lookup(op.getOperand(0));
   } else if(isa<arith::MulFOp>(op)) {
    if(loads.count(op.getOperand(0)) && loads.count(op.getOperand(1))) {int a=loads.lookup(op.getOperand(0)),b=loads.lookup(op.getOperand(1));if(reads[a].pointer.argument==1)std::swap(a,b);if(reads[a].pointer.argument==0 && reads[b].pointer.argument==1)products.push_back({a,b});}
   } else if(auto loop=dyn_cast<scf::ForOp>(op)) {
    auto constant=[](Value v)->std::optional<int64_t>{if(auto c=v.getDefiningOp<arith::ConstantOp>())if(auto i=dyn_cast<IntegerAttr>(c.getValue()))return i.getInt();return {};};
    auto low=constant(loop.getLowerBound()),high=constant(loop.getUpperBound()),step=constant(loop.getStep());
    if(!low || !high || !step || *step<=0 || *high<=*low || (*high-*low-1)/ *step+1!=channels)return error(&op,"requires one static CI traversal");
    int channel=program.add(Code::Channel),stride=program.add(Code::Constant,-1,-1,*step),base=program.add(Code::Constant,-1,-1,*low);
    integers[loop.getInductionVar()]=program.add(Code::Add,base,program.add(Code::Mul,channel,stride));if(failed(visit(*loop.getBody())))return failure();
   } else if(op.getNumRegions())return error(&op,"unsupported region in spatial address discovery");
  }
  return success();
 }
 LogicalResult run(){int origin=program.add(Code::Constant);for(auto [i,v]:llvm::enumerate(fn.getBody().front().getArguments()))pointers[v]={int(i),origin};return visit(fn.getBody().front());}
 LogicalResult evaluate(int64_t linear,SmallVectorImpl<AffineIndex> &v){return program.evaluate(fn,linear,block,channels,v);}
 // Candidate padding is constrained by the address origin and mask bounds,
 // not by source parameter names. Non-canonical forms still require full proof.
 SmallVector<std::pair<int64_t,int64_t>> padding(int mask,int64_t origin,int64_t wi,int64_t hi,int64_t sh,int64_t sw,int64_t ho,int64_t wo,ArrayRef<AffineIndex> at0,ArrayRef<AffineIndex> atH,ArrayRef<AffineIndex> atW) {
  std::set<std::pair<int64_t,int64_t>> result;int64_t total=-origin;
  auto h=[&](int64_t pt){int64_t pl=total-pt*wi;if(pt>=0 && pt<=INT32_MAX && pl>=0 && pl<=INT32_MAX)result.insert({pt,pl});};
  auto w=[&](int64_t pl){if(pl>=0 && total>=pl && (total-pl)%wi==0)h((total-pl)/wi);};
  if(total>=0)h(total/wi);
  std::set<int> seen;
  std::function<void(int)> walk=[&](int id){if(!seen.insert(id).second)return;auto e=program.get(id);
   if(e.code==Code::Compare){for(bool reverse:{false,true}){
    int a=reverse?e.b:e.a,b=reverse?e.a:e.b;int64_t predicate=e.literal;if(predicate>=6 && predicate<=9)predicate-=4;if(reverse){if(predicate==2)predicate=4;else if(predicate==3)predicate=5;else if(predicate==4)predicate=2;else if(predicate==5)predicate=3;else continue;}
    if(predicate<2 || predicate>5 || at0[a].coefficient || at0[b].coefficient || atH[b].base!=at0[b].base || atW[b].base!=at0[b].base)continue;
    auto candidate=[&](int64_t extent){return predicate==2?at0[b].base-extent-at0[a].base:predicate==3?at0[b].base+1-extent-at0[a].base:predicate==4?at0[b].base+1-at0[a].base:at0[b].base-at0[a].base;};
    if((ho==1 || atH[a].base-at0[a].base==sh) && (wo==1 || atW[a].base==at0[a].base))h(candidate(hi));
    if((wo==1 || atW[a].base-at0[a].base==sw) && (ho==1 || atH[a].base==at0[a].base))w(candidate(wi));
   }}
   if(e.a>=0)walk(e.a);if(e.b>=0)walk(e.b);
  };walk(mask);
  return SmallVector<std::pair<int64_t,int64_t>>(result.begin(),result.end());
 }
};
}
LogicalResult discoverConvGeometry(ttir::FuncOp fn,ConvContract &c,ArrayRef<int64_t> output) {
 if(c.input.size()!=4 || c.weight.size()!=4 || output.size()!=4 || !llvm::hasSingleElement(fn.getBody()))return fn.emitError("spatial discovery requires NCHW/OIHW shapes");
 Access a(fn,c.block,c.weight[1]);if(failed(a.run()))return failure();
 SmallVector<AffineIndex> v,h,w;if(failed(a.evaluate(0,v)) || failed(a.evaluate(output[2]>1?output[3]:0,h)) || failed(a.evaluate(output[3]>1?1:0,w)))return failure();
 std::map<int64_t,int> byWeight;for(auto [x,y]:a.products)byWeight.emplace(v[a.reads[y].pointer.index].base,x);
 int64_t kh=c.weight[2],kw=c.weight[3];if(!byWeight.count(0) || (kw>1 && !byWeight.count(1)) || (kh>1 && !byWeight.count(kw)))return fn.emitError("spatial discovery cannot locate kernel axes in weight addresses");
 auto read=a.reads[byWeight[0]];int id=read.pointer.index;
 int64_t sh=output[2]>1?(h[id].base-v[id].base)/c.input[3]:1,sw=output[3]>1?w[id].base-v[id].base:1;
 if(sh<=0 || sw<=0 || (output[2]>1 && (h[id].base-v[id].base)%c.input[3]))return fn.emitError("spatial discovery requires positive spatial strides");
 int64_t dh=kh>1?(v[a.reads[byWeight[kw]].pointer.index].base-v[id].base)/c.input[3]:1,dw=kw>1?v[a.reads[byWeight[1]].pointer.index].base-v[id].base:1;
 if(dh<=0 || dw<=0 || (kh>1 && (v[a.reads[byWeight[kw]].pointer.index].base-v[id].base)%c.input[3]))return fn.emitError("spatial discovery requires rectangular dilated windows");
 for(auto [pt,pl]:a.padding(read.mask,v[id].base,c.input[3],c.input[2],sh,sw,output[2],output[3],v,h,w)) {
  auto candidate=c;candidate.strides={sh,sw};candidate.dilations={dh,dw};candidate.pads={pt,pl,std::max<int64_t>(0,(output[2]-1)*sh+(kh-1)*dh+1-c.input[2]-pt),std::max<int64_t>(0,(output[3]-1)*sw+(kw-1)*dw+1-c.input[3]-pl)};
  ConvProof proof;bool ok;{ScopedDiagnosticHandler suppress(fn.getContext(),[](Diagnostic &){return success();});ok=succeeded(analyzeConv(fn,candidate,proof));}
  if(ok && ArrayRef<int64_t>(proof.output)==output){c=std::move(candidate);return success();}
 }
 return fn.emitError("spatial discovery found no fully proven convolution geometry");
}
LogicalResult discoverPoolGeometry(ttir::FuncOp fn,PoolContract &c,ArrayRef<int64_t> output) {
 if(c.input.size()!=4 || output.size()!=4 || !llvm::hasSingleElement(fn.getBody()))return fn.emitError("spatial discovery requires NCHW pool shapes");
 Access a(fn,c.block,1);if(failed(a.run()))return failure();SmallVector<AffineIndex> v,h,w;
 if(failed(a.evaluate(0,v)) || failed(a.evaluate(output[2]>1?output[3]:0,h)) || failed(a.evaluate(output[3]>1?1:0,w)))return failure();
 SmallVector<int> reads;for(auto [i,r]:llvm::enumerate(a.reads))if(r.pointer.argument==0)reads.push_back(i);
 if(reads.empty())return fn.emitError("spatial discovery needs input window reads");
 llvm::stable_sort(reads,[&](int x,int y){return v[a.reads[x].pointer.index].base<v[a.reads[y].pointer.index].base;});
 auto first=a.reads[reads[0]];int id=first.pointer.index;int64_t sh=output[2]>1?(h[id].base-v[id].base)/c.input[3]:1,sw=output[3]>1?w[id].base-v[id].base:1;
 if(sh<=0 || sw<=0 || (output[2]>1 && (h[id].base-v[id].base)%c.input[3]))return fn.emitError("spatial discovery requires positive pool strides");
 for(int64_t kh=1;kh<=int64_t(reads.size());++kh)if(reads.size()%kh==0) {
  int64_t kw=reads.size()/kh;bool rectangular=true;
  for(auto [i,r]:llvm::enumerate(reads))rectangular&=v[a.reads[r].pointer.index].base-v[id].base==int64_t(i)/kw*c.input[3]+int64_t(i)%kw;
  if(!rectangular)continue;
  for(auto [pt,pl]:a.padding(first.mask,v[id].base,c.input[3],c.input[2],sh,sw,output[2],output[3],v,h,w)) {
   auto candidate=c;candidate.kernel={kh,kw};candidate.strides={sh,sw};candidate.pads={pt,pl,std::max<int64_t>(0,(output[2]-1)*sh+kh-c.input[2]-pt),std::max<int64_t>(0,(output[3]-1)*sw+kw-c.input[3]-pl)};
   PoolProof proof;bool ok;{ScopedDiagnosticHandler suppress(fn.getContext(),[](Diagnostic &){return success();});ok=succeeded(analyzePool(fn,candidate,proof));}
   if(ok && ArrayRef<int64_t>(proof.output)==output){c=std::move(candidate);return success();}
  }
 }
 return fn.emitError("spatial discovery found no fully proven pool geometry");
}
}
