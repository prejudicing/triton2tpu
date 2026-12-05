#include "triton2tpu/Analysis/PoolAnalysis.h"
#include "triton2tpu/Analysis/IntegerProgram.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/DenseMap.h"
#include <cmath>
#include <limits>

using namespace mlir;
namespace triton2tpu {
namespace {
struct Pointer { int argument,index; };
struct Read { int index,mask; float other; };
struct Aggregate {
  enum Kind { Constant,Load,Sum,Maximum,Scale } kind=Constant;
  float constant=0;
  SmallVector<int> reads;
};
}
LogicalResult analyzePool(ttir::FuncOp fn,const PoolContract &c,PoolProof &proof) {
  auto error=[&](Operation *op,const Twine &message)->LogicalResult { return op->emitError("TTIR Pool: ")<<message; };
  if (!c.disjoint || !c.finite || c.input.size()!=4 || c.kernel.size()!=2 || c.strides.size()!=2 || c.pads.size()!=4)
    return error(fn,"requires static NCHW, disjoint-io and finite-values contracts");
  __int128 size=1;
  for (int64_t d:c.input) { if(d<=0 || d>INT32_MAX) return error(fn,"invalid input shape"); size*=d; }
  for (int64_t k:c.kernel) if(k<=0 || k>INT32_MAX) return error(fn,"invalid kernel");
  for (int64_t s:c.strides) if(s<=0 || s>INT32_MAX) return error(fn,"invalid stride");
  for (int64_t p:c.pads) if(p<0 || p>INT32_MAX) return error(fn,"invalid pad");
  if (size>INT32_MAX || c.input[2]+c.pads[0]+c.pads[2]<c.kernel[0] ||
      c.input[3]+c.pads[1]+c.pads[3]<c.kernel[1]) return error(fn,"requires nonempty i32-addressable NCHW input");
  int64_t channels=c.input[1],hi=c.input[2],wi=c.input[3],kh=c.kernel[0],kw=c.kernel[1];
  int64_t ho=(hi+c.pads[0]+c.pads[2]-kh)/c.strides[0]+1,wo=(wi+c.pads[1]+c.pads[3]-kw)/c.strides[1]+1;
  if (static_cast<__int128>(c.input[0])*channels*ho*wo>INT32_MAX || c.block<=0) return error(fn,"output exceeds i32 range");
  int64_t n=c.input[0]*channels*ho*wo;
  if(c.grid!=(n-1)/c.block+1 || c.grid>INT32_MAX/c.block) return error(fn,"incomplete output coverage");
  if(!llvm::hasSingleElement(fn.getBody()) || fn.getBody().front().getNumArguments()!=2)
    return error(fn,"requires one block with X/Z pointers");
  IntegerProgram program;
  DenseMap<Value,int> integers;
  DenseMap<Value,Pointer> pointers;
  DenseMap<Value,Aggregate> floats;
  SmallVector<Read> reads;
  int origin=program.add(IndexCode::Constant),storeMask=-1;
  Pointer destination{-1,-1};Aggregate result;bool stored=false;
  for(auto [i,arg]:llvm::enumerate(fn.getBody().front().getArguments())) {
    auto pointer=dyn_cast<ttir::PointerType>(arg.getType());
    if(!pointer || (!pointer.getPointee().isF32() && !(c.lowPrecision && (pointer.getPointee().isF16() || pointer.getPointee().isBF16())))) return error(fn,"requires f32 pointers");
    pointers[arg]={static_cast<int>(i),origin};
  }
  for(Operation &op:fn.getBody().front()) {
    if(isa<ttir::ReturnOp>(op)) continue;
    if(op.getNumRegions()) return error(&op,"pool windows must be statically unrolled");
    for(Type type:op.getResultTypes()) {
      if(auto tensor=dyn_cast<RankedTensorType>(type)) {
        if(tensor.getRank()!=1 || tensor.getDimSize(0)!=c.block || tensor.getEncoding()) return error(&op,"requires BLOCK lanes");
        type=tensor.getElementType();
      }
      if(!type.isF32() && !(c.lowPrecision && (type.isF16() || type.isBF16())) && !type.isInteger(32) && !type.isInteger(1) && !isa<ttir::PointerType>(type)) return error(&op,"unsupported type");
    }
    if(auto constant=dyn_cast<arith::ConstantOp>(op)) {
      Attribute attr=constant.getValue();
      if(auto dense=dyn_cast<DenseElementsAttr>(attr)) {
        if(!dense.isSplat()) return error(&op,"requires splat constants");
        if(auto ints=dyn_cast<DenseIntElementsAttr>(dense)) {
          auto v=ints.getSplatValue<APInt>();
          integers[constant.getResult()]=program.add(IndexCode::Constant,-1,-1,v.getBitWidth()==1?static_cast<int64_t>(v.getZExtValue()):v.getSExtValue());
        } else floats[constant.getResult()]={Aggregate::Constant,dense.getSplatValue<APFloat>().convertToFloat(),{}};
      } else if(auto integer=dyn_cast<IntegerAttr>(attr)) integers[constant.getResult()]=program.add(IndexCode::Constant,-1,-1,integer.getType().isInteger(1)?static_cast<int64_t>(integer.getValue().getZExtValue()):integer.getInt());
      else if(auto real=dyn_cast<FloatAttr>(attr)) floats[constant.getResult()]={Aggregate::Constant,static_cast<float>(real.getValueAsDouble()),{}};
      else return error(&op,"unsupported constant");
    } else if(auto pid=dyn_cast<ttir::GetProgramIdOp>(op)) {
      if(pid.getAxis()!=0) return error(&op,"requires program_id(0)");
      integers[pid.getResult()]=program.add(IndexCode::Program);
    } else if(auto range=dyn_cast<ttir::MakeRangeOp>(op)) {
      if(range.getStart()!=0 || range.getEnd()!=c.block) return error(&op,"requires make_range(0,BLOCK)");
      integers[range.getResult()]=program.add(IndexCode::Lane);
    } else if(auto splat=dyn_cast<ttir::SplatOp>(op)) {
      Value v=splat.getSrc(),r=splat.getResult();
      if(integers.count(v)) integers[r]=integers.lookup(v);
      else if(pointers.count(v)) pointers[r]=pointers.lookup(v);
      else if(floats.count(v)) floats[r]=floats.lookup(v);
      else return error(&op,"unsupported splat");
    } else if(isa<arith::AddIOp,arith::SubIOp,arith::MulIOp,arith::DivSIOp,arith::RemSIOp,arith::AndIOp,arith::OrIOp,arith::XOrIOp,arith::ShLIOp,arith::ShRSIOp,arith::ShRUIOp,arith::CmpIOp>(op)) {
      auto t=op.getOperand(0).getType();if(auto v=dyn_cast<RankedTensorType>(t))t=v.getElementType();
      if(!t.isInteger(32) && !(isa<arith::AndIOp,arith::OrIOp,arith::XOrIOp>(op)&&t.isInteger(1))) return error(&op,"requires i32 address arithmetic or i1 mask AND");
      if(!integers.count(op.getOperand(0)) || !integers.count(op.getOperand(1))) return error(&op,"unknown integer SSA");
      auto code=isa<arith::AddIOp>(op)?IndexCode::Add:isa<arith::SubIOp>(op)?IndexCode::Sub:isa<arith::MulIOp>(op)?IndexCode::Mul:
                isa<arith::DivSIOp>(op)?IndexCode::Div:isa<arith::RemSIOp>(op)?IndexCode::Rem:isa<arith::AndIOp>(op)?IndexCode::And:isa<arith::OrIOp>(op)?IndexCode::Or:isa<arith::XOrIOp>(op)?IndexCode::Xor:isa<arith::ShLIOp>(op)?IndexCode::Shl:isa<arith::ShRSIOp>(op)?IndexCode::ShrS:isa<arith::ShRUIOp>(op)?IndexCode::ShrU:IndexCode::Compare;
      int64_t predicate=0;
      if(auto cmp=dyn_cast<arith::CmpIOp>(op)) { predicate=static_cast<int64_t>(cmp.getPredicate());if(predicate>9)return error(&op,"requires signed comparisons"); }
      integers[op.getResult(0)]=program.add(code,integers.lookup(op.getOperand(0)),integers.lookup(op.getOperand(1)),predicate);
    } else if(auto ptr=dyn_cast<ttir::AddPtrOp>(op)) {
      if(!pointers.count(ptr.getPtr()) || !integers.count(ptr.getOffset())) return error(&op,"unknown pointer SSA");
      auto p=pointers.lookup(ptr.getPtr());p.index=program.add(IndexCode::Add,p.index,integers.lookup(ptr.getOffset()));pointers[ptr.getResult()]=p;
    } else if(auto load=dyn_cast<ttir::LoadOp>(op)) {
      if(!op.getAttrs().empty() || !pointers.count(load.getPtr()) || pointers.lookup(load.getPtr()).argument!=0 ||
          !integers.count(load.getMask()) || !floats.count(load.getOther()) || floats.lookup(load.getOther()).kind!=Aggregate::Constant)
        return error(&op,"requires X load with constant padding and no modifiers");
      reads.push_back({pointers.lookup(load.getPtr()).index,integers.lookup(load.getMask()),floats.lookup(load.getOther()).constant});
      floats[load.getResult()]={Aggregate::Load,0,{static_cast<int>(reads.size()-1)}};
    } else if(isa<arith::ExtFOp,arith::TruncFOp>(op)) {
      if(!c.lowPrecision || !floats.count(op.getOperand(0)))return error(&op,"pool casts require bf16 precision policy");
      floats[op.getResult(0)]=floats.lookup(op.getOperand(0));
    } else if(isa<arith::AddFOp,arith::MaximumFOp,arith::MaxNumFOp>(op)) {
      if(!floats.count(op.getOperand(0)) || !floats.count(op.getOperand(1))) return error(&op,"unknown floating SSA");
      if(cast<arith::ArithFastMathInterface>(op).getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none) return error(&op,"fast-math unsupported");
      auto kind=isa<arith::AddFOp>(op)?Aggregate::Sum:Aggregate::Maximum;
      Aggregate out{kind,0,{}};
      float identity=kind==Aggregate::Sum?0:-std::numeric_limits<float>::infinity();
      for(Value v:op.getOperands()) {
        auto a=floats.lookup(v);
        if(a.kind==Aggregate::Constant && a.constant==identity) continue;
        if(a.kind!=Aggregate::Load && a.kind!=kind) return error(&op,"invalid pool reduction identity or SSA");
        out.reads.append(a.reads.begin(),a.reads.end());
      }
      floats[op.getResult(0)]=std::move(out);
    } else if(isa<arith::MulFOp,arith::DivFOp>(op)) {
      if(!floats.count(op.getOperand(0)) || !floats.count(op.getOperand(1))) return error(&op,"unknown pool scale SSA");
      if(cast<arith::ArithFastMathInterface>(op).getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none) return error(&op,"fast-math unsupported");
      auto a=floats.lookup(op.getOperand(0)),b=floats.lookup(op.getOperand(1));
      if(isa<arith::MulFOp>(op) && a.kind==Aggregate::Constant) std::swap(a,b);
      if(a.kind!=Aggregate::Sum || b.kind!=Aggregate::Constant) return error(&op,"average requires sum scaled by a constant");
      a.kind=Aggregate::Scale;a.constant=isa<arith::DivFOp>(op)?1.0f/b.constant:b.constant;
      floats[op.getResult(0)]=std::move(a);
    } else if(auto store=dyn_cast<ttir::StoreOp>(op)) {
      if(stored || !op.getAttrs().empty() || !pointers.count(store.getPtr()) || !integers.count(store.getMask()) || !floats.count(store.getValue()))
        return error(&op,"requires one supported store");
      stored=true;destination=pointers.lookup(store.getPtr());storeMask=integers.lookup(store.getMask());result=floats.lookup(store.getValue());
    } else return error(&op,"unsupported pool operation");
  }
  bool average=result.kind==Aggregate::Scale;
  if(!stored || (!average && result.kind!=Aggregate::Maximum) || result.reads.size()!=static_cast<size_t>(kh*kw) || reads.size()!=result.reads.size())
    return error(fn,"requires a complete pool reduction and one output store");
  if(average && (result.constant!=1.0f/static_cast<float>(kh*kw)))
    return error(fn,"fixed-window average divisor is incorrect");
  SmallVector<AffineIndex> values;values.reserve(program.size());
  if(failed(program.evaluate(fn,0,c.block,1,values)))return failure();
  llvm::stable_sort(result.reads,[&](int a,int b){return values[reads[a].index].base<values[reads[b].index].base;});
  for(int64_t i=0;i<c.grid*c.block;++i) {
    if(failed(program.evaluate(fn,i,c.block,1,values))) return failure();
    bool valid=i<n;
    if(destination.argument!=1 || values[storeMask].base!=valid || (valid && values[destination.index].base!=i)) return error(fn,"output coverage/mask mismatch");
    for(auto read:reads) if(values[read.mask].base && (values[read.index].base<0 || values[read.index].base>=c.input[0]*channels*hi*wi)) return error(fn,"active pool read exceeds X");
    int64_t channel=i/(ho*wo),oh=(i/wo)%ho,ow=i%wo;
    for(auto [j,id]:llvm::enumerate(result.reads)) {
      auto read=reads[id];int64_t ih=oh*c.strides[0]+j/kw-c.pads[0],iw=ow*c.strides[1]+j%kw-c.pads[1];
      bool active=valid && ih>=0 && ih<hi && iw>=0 && iw<wi;
      float other=average?0:-std::numeric_limits<float>::infinity();
      if(read.other!=other || values[read.mask].base!=active ||
          (active && values[read.index].base!=channel*hi*wi+ih*wi+iw)) return error(fn,"pool window address/mask/padding mismatch");
    }
  }
  proof.output={c.input[0],channels,ho,wo};proof.average=average;return success();
}
}
