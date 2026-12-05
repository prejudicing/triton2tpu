#include "triton2tpu/Analysis/ConvAnalysis.h"
#include "triton2tpu/Analysis/IntegerProgram.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseMap.h"
#include <limits>

using namespace mlir;
namespace triton2tpu {
namespace {
// Integer DAG evaluated for every output lane. CI remains symbolic throughout.
using Code=IndexCode;
using Affine=AffineIndex;
struct Pointer { int argument; int index; };
struct Read { Pointer pointer; int mask; bool inLoop; };
enum class FloatKind { Zero, Read, Product, Sum, Carry, Reduction };
struct Float { FloatKind kind; int a=-1, b=-1; };

class Analyzer {
public:
  Analyzer(ttir::FuncOp fn, const ConvContract &c) : fn(fn), c(c) {}
  LogicalResult run(ConvProof &proof);
private:
  LogicalResult error(Operation *op, const Twine &message) {
    return op->emitError("TTIR Conv: ") << message;
  }
  int node(Code code, int a=-1, int b=-1, int64_t literal=0) {
    return indices.add(code,a,b,literal);
  }
  int floating(FloatKind kind, int a=-1, int b=-1) {
    floats.push_back({kind,a,b}); return floats.size()-1;
  }
  LogicalResult visit(Block &block, bool inLoop);
  LogicalResult flatten(int value, SmallVectorImpl<int> &terms);
  LogicalResult evaluate(int64_t linear, SmallVectorImpl<Affine> &values);
  LogicalResult validate(int64_t linear, ArrayRef<Affine> values);
  LogicalResult contract(ConvProof &proof);
  LogicalResult integerOperand(Operation *op, Value v, int &id) {
    auto it = integer.find(v);
    if (it == integer.end()) return error(op,"requires supported integer SSA operands");
    id=it->second; return success();
  }
  LogicalResult floatOperand(Operation *op, Value v, int &id) {
    auto it = real.find(v);
    if (it == real.end()) return error(op,"requires supported floating SSA operands");
    id=it->second; return success();
  }
  ttir::FuncOp fn;
  const ConvContract &c;
  DenseMap<Value,int> integer, real;
  DenseMap<Value,Pointer> pointers;
  IntegerProgram indices;
  SmallVector<Float> floats;
  SmallVector<Read> reads;
  SmallVector<int> loopProducts, products;
  scf::ForOp loop;
  int yielded=-1, stored=-1, storeMask=-1, biasRead=-1, carry=-1, zero=-1;
  Pointer destination{-1,-1};
  int64_t ci=0, co=0, hi=0, wi=0, kh=0, kw=0, ho=0, wo=0, n=0;
};

LogicalResult Analyzer::contract(ConvProof &proof) {
  if (c.layout!="NCHW" || c.weightLayout!="OIHW" || c.group<=0 || c.dilations.size()!=2 || c.dilations[0]<=0 || c.dilations[1]<=0 || c.dilations[0]>INT32_MAX || c.dilations[1]>INT32_MAX)
    return error(fn,"requires NCHW/OIHW, positive group and positive i32 dilations");
  if (!c.disjoint || c.input.size()!=4 || c.weight.size()!=4 || c.strides.size()!=2 || c.pads.size()!=4)
    return error(fn,"requires static NCHW/OIHW shapes, strides/pads and disjoint-io contract");
  for (auto shape : {ArrayRef<int64_t>(c.input),ArrayRef<int64_t>(c.weight)}) {
    __int128 size=1;
    for (int64_t d : shape) {
      if (d<=0 || d>std::numeric_limits<int32_t>::max()) return error(fn,"invalid static tensor dimension");
      size*=d;
    }
    if (size>std::numeric_limits<int32_t>::max()) return error(fn,"tensor exceeds supported i32 address range");
  }
  ci=c.weight[1]; hi=c.input[2]; wi=c.input[3]; co=c.weight[0]; kh=c.weight[2]; kw=c.weight[3];
  if (__int128(c.input[1])!=__int128(ci)*c.group || co%c.group || kh<=0 || kw<=0)
    return error(fn,"group channels and output channels must agree with OIHW weights");
  for (int64_t s:c.strides) if (s<=0 || s>INT32_MAX) return error(fn,"requires positive i32 strides");
  for (int64_t p:c.pads) if (p<0 || p>std::numeric_limits<int32_t>::max()) return error(fn,"invalid padding");
  int64_t ekh=(kh-1)*c.dilations[0]+1,ekw=(kw-1)*c.dilations[1]+1;
  if (hi+c.pads[0]+c.pads[2]<ekh || wi+c.pads[1]+c.pads[3]<ekw) return error(fn,"empty output window");
  ho=(hi+c.pads[0]+c.pads[2]-ekh)/c.strides[0]+1;
  wo=(wi+c.pads[1]+c.pads[3]-ekw)/c.strides[1]+1;
  if (static_cast<__int128>(c.input[0])*co*ho*wo>std::numeric_limits<int32_t>::max()) return error(fn,"output exceeds i32 range");
  n=c.input[0]*co*ho*wo;
  if (c.block<=0 || c.grid!=(n-1)/c.block+1 || c.grid>std::numeric_limits<int32_t>::max()/c.block)
    return error(fn,"requires complete output coverage: grid=ceil(output_elements/block), with non-overflowing i32 launch");
  if (!llvm::hasSingleElement(fn.getBody()) || fn.getBody().front().getNumArguments()!=(c.bias?4u:3u))
    return error(fn,"requires one block with X/W/[B]/Z arguments");
  proof.output={c.input[0],co,ho,wo};
  proof.checkedLanes=c.grid*c.block;
  return success();
}

LogicalResult Analyzer::flatten(int id, SmallVectorImpl<int> &terms) {
  const auto &v=floats[id];
  if (v.kind==FloatKind::Zero) return success();
  if (v.kind==FloatKind::Sum) {
    if (failed(flatten(v.a,terms))) return failure();
    return flatten(v.b,terms);
  }
  terms.push_back(id); return success();
}

LogicalResult Analyzer::visit(Block &block, bool inLoop) {
  for (Operation &op:block) {
    if (isa<ttir::ReturnOp>(op)) continue;
    if (op.getNumResults()>1) return error(&op,"only single-result expressions are supported");
    if (op.getNumResults()) {
      Type t=op.getResult(0).getType();
      if (auto tensor=dyn_cast<RankedTensorType>(t)) {
        if (tensor.getRank()!=1 || tensor.getDimSize(0)!=c.block || tensor.getEncoding())
          return error(&op,"requires one unencoded BLOCK lane axis");
        t=tensor.getElementType();
      }
      if (!t.isInteger(32) && !t.isInteger(1) && !t.isF32() && !(c.lowPrecision && (t.isF16() || t.isBF16())) && !isa<ttir::PointerType>(t))
        return error(&op,"requires i32 indices, i1 masks and supported floating source types");
    }
    if (auto constant=dyn_cast<arith::ConstantOp>(op)) {
      Attribute attr=constant.getValue();
      if (auto dense=dyn_cast<DenseElementsAttr>(attr)) {
        if (!dense.isSplat()) return error(&op,"requires splat constants");
        if (auto ints=dyn_cast<DenseIntElementsAttr>(dense)) {
          auto value=ints.getSplatValue<APInt>();
          integer[constant.getResult()]=node(Code::Constant,-1,-1,value.getBitWidth()==1?static_cast<int64_t>(value.getZExtValue()):value.getSExtValue());
        }
        else if (isa<FloatType>(dense.getElementType()) && dense.getSplatValue<APFloat>().isZero())
          real[constant.getResult()]=zero;
        else return error(&op,"floating constants must be zero");
      } else if (auto value=dyn_cast<IntegerAttr>(attr))
        integer[constant.getResult()]=node(Code::Constant,-1,-1,value.getType().isInteger(1)?static_cast<int64_t>(value.getValue().getZExtValue()):value.getInt());
      else if (auto value=dyn_cast<FloatAttr>(attr); value && value.getValue().isZero()) real[constant.getResult()]=zero;
      else return error(&op,"unsupported constant");
    } else if (auto pid=dyn_cast<ttir::GetProgramIdOp>(op)) {
      if (pid.getAxis()!=0) return error(&op,"only program_id(0) is supported");
      integer[pid.getResult()]=node(Code::Program);
    } else if (auto range=dyn_cast<ttir::MakeRangeOp>(op)) {
      if (range.getStart()!=0 || range.getEnd()!=c.block) return error(&op,"requires make_range(0,block)");
      integer[range.getResult()]=node(Code::Lane);
    } else if (auto splat=dyn_cast<ttir::SplatOp>(op)) {
      // Copy before operator[]: insertion can rehash and invalidate it->second.
      if (auto it=integer.find(splat.getSrc()); it!=integer.end()) {auto value=it->second;integer[splat.getResult()]=value;}
      else if (auto it=pointers.find(splat.getSrc()); it!=pointers.end()) {auto value=it->second;pointers[splat.getResult()]=value;}
      else if (auto it=real.find(splat.getSrc()); it!=real.end()) {auto value=it->second;real[splat.getResult()]=value;}
      else return error(&op,"unsupported splat operand");
    } else if (isa<arith::AddIOp,arith::SubIOp,arith::MulIOp,arith::DivSIOp,arith::RemSIOp,arith::AndIOp,arith::OrIOp,arith::XOrIOp,arith::ShLIOp,arith::ShRSIOp,arith::ShRUIOp,arith::CmpIOp>(op)) {
      Type operandType=op.getOperand(0).getType();
      if (auto tensor=dyn_cast<RankedTensorType>(operandType)) operandType=tensor.getElementType();
      if (!operandType.isInteger(32) && !(isa<arith::AndIOp,arith::OrIOp,arith::XOrIOp>(op) && operandType.isInteger(1)))
        return error(&op,"integer address arithmetic/comparisons require i32; only mask AND accepts i1");
      int a,b;
      if (failed(integerOperand(&op,op.getOperand(0),a)) || failed(integerOperand(&op,op.getOperand(1),b))) return failure();
      Code code=isa<arith::AddIOp>(op)?Code::Add:isa<arith::SubIOp>(op)?Code::Sub:
                isa<arith::MulIOp>(op)?Code::Mul:isa<arith::DivSIOp>(op)?Code::Div:
                isa<arith::RemSIOp>(op)?Code::Rem:isa<arith::AndIOp>(op)?Code::And:isa<arith::OrIOp>(op)?Code::Or:isa<arith::XOrIOp>(op)?Code::Xor:isa<arith::ShLIOp>(op)?Code::Shl:isa<arith::ShRSIOp>(op)?Code::ShrS:isa<arith::ShRUIOp>(op)?Code::ShrU:Code::Compare;
      int64_t predicate=0;
      if (auto cmp=dyn_cast<arith::CmpIOp>(op)) {
        predicate=static_cast<int64_t>(cmp.getPredicate());
        if (predicate>9) return error(&op,"only signed integer comparisons are supported");
      }
      integer[op.getResult(0)]=node(code,a,b,predicate);
    } else if (auto ptr=dyn_cast<ttir::AddPtrOp>(op)) {
      int index;
      auto it=pointers.find(ptr.getPtr());
      if (it==pointers.end() || failed(integerOperand(&op,ptr.getOffset(),index))) return error(&op,"unsupported pointer SSA");
      auto value=it->second;
      value.index=node(Code::Add,value.index,index);
      pointers[ptr.getResult()]=value;
    } else if (auto load=dyn_cast<ttir::LoadOp>(op)) {
      int mask,other;
      auto it=pointers.find(load.getPtr());
      if (!op.getAttrs().empty() || it==pointers.end() || it->second.argument>=(c.bias?3:2) ||
          failed(integerOperand(&op,load.getMask(),mask)) || failed(floatOperand(&op,load.getOther(),other)) || other!=zero)
        return error(&op,"load must read X/W/[B] with zero padding and no modifiers");
      reads.push_back({it->second,mask,inLoop});
      real[load.getResult()]=floating(FloatKind::Read,reads.size()-1);
    } else if (isa<arith::ExtFOp,arith::TruncFOp>(op)) {
      int value;if(!c.lowPrecision || failed(floatOperand(&op,op.getOperand(0),value)))return error(&op,"source casts require bf16 deployment policy");
      real[op.getResult(0)]=value;
    } else if (isa<arith::MulFOp,arith::AddFOp>(op)) {
      int a,b;
      if (failed(floatOperand(&op,op.getOperand(0),a)) || failed(floatOperand(&op,op.getOperand(1),b))) return failure();
      if (cast<arith::ArithFastMathInterface>(op).getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none)
        return error(&op,"fast-math is not supported");
      if (isa<arith::MulFOp>(op) && (floats[a].kind!=FloatKind::Read || floats[b].kind!=FloatKind::Read))
        return error(&op,"products must connect two actual loads");
      real[op.getResult(0)]=floating(isa<arith::MulFOp>(op)?FloatKind::Product:FloatKind::Sum,a,b);
    } else if (auto forOp=dyn_cast<scf::ForOp>(op)) {
      if (inLoop || loop || forOp.getNumRegionIterArgs()!=1 || forOp.getInductionVar().getType()!=IntegerType::get(fn.getContext(),32))
        return error(&op,"requires one CI loop with one i32 induction variable and one carried accumulator");
      auto constantInt=[](Value v)->std::optional<int64_t> {auto op=v.getDefiningOp<arith::ConstantOp>();auto attr=op?dyn_cast<IntegerAttr>(op.getValue()):IntegerAttr();return attr?std::optional<int64_t>(attr.getInt()):std::nullopt;};
      auto low=constantInt(forOp.getLowerBound()),high=constantInt(forOp.getUpperBound()),step=constantInt(forOp.getStep());int init;
      if(!low || !high || !step || *step<=0 || *high<=*low || (*high-*low-1)/ *step+1!=ci || *low+ci* *step>INT32_MAX || failed(floatOperand(&op,forOp.getInitArgs()[0],init)) || init!=zero)return error(&op,"CI loop must visit each channel once with a static positive step and zero accumulator");
      loop=forOp;
      integer[forOp.getInductionVar()]=node(Code::Add,node(Code::Constant,-1,-1,*low),node(Code::Mul,node(Code::Channel),node(Code::Constant,-1,-1,*step)));
      carry=floating(FloatKind::Carry);
      real[forOp.getRegionIterArgs()[0]]=carry;
      if (failed(visit(*forOp.getBody(),true))) return failure();
      SmallVector<int> terms;
      if (yielded<0 || failed(flatten(yielded,terms)) || terms.size()!=static_cast<size_t>(1+kh*kw) || llvm::count(terms,carry)!=1)
        return error(&op,"CI yield must retain the carried accumulator followed by KH*KW products");
      for (int term:terms) {
        if(term==carry)continue;
        if (floats[term].kind!=FloatKind::Product) return error(&op,"CI yield contains a non-product term");
        loopProducts.push_back(term);
      }
      real[forOp.getResult(0)]=floating(FloatKind::Reduction);
    } else if (auto yield=dyn_cast<scf::YieldOp>(op)) {
      if (!inLoop || yield.getNumOperands()!=1 || failed(floatOperand(&op,yield.getOperand(0),yielded)))
        return error(&op,"requires one yielded accumulator");
    } else if (auto store=dyn_cast<ttir::StoreOp>(op)) {
      auto it=pointers.find(store.getPtr());
      if (inLoop || stored!=-1 || !op.getAttrs().empty() || it==pointers.end() ||
          failed(integerOperand(&op,store.getMask(),storeMask)) || failed(floatOperand(&op,store.getValue(),stored)))
        return error(&op,"requires one post-reduction output store");
      destination=it->second;
    } else return error(&op,"unsupported convolution operation");
  }
  return success();
}

LogicalResult Analyzer::evaluate(int64_t linear, SmallVectorImpl<Affine> &values) {
  return indices.evaluate(fn,linear,c.block,ci,values);
}

LogicalResult Analyzer::validate(int64_t linear, ArrayRef<Affine> values) {
  bool valid=linear<n;
  auto equal=[&](int id,int64_t base,int64_t coefficient) {
    return values[id].base==base && values[id].coefficient==coefficient;
  };
  if (destination.argument!=(c.bias?3:2) || !equal(storeMask,valid,0) || (valid && !equal(destination.index,linear,0)))
    return error(fn,"output store does not completely cover NCHW with the exact mask");
  for (auto read:reads) {
    if (values[read.mask].coefficient) return error(fn,"read mask depends on CI");
    if (!values[read.mask].base) continue;
    auto offset=values[read.pointer.index];
    int64_t size=read.pointer.argument==0?c.input[0]*c.input[1]*hi*wi:read.pointer.argument==1?co*ci*kh*kw:co;
    auto end=offset.base+offset.coefficient*(ci-1);
    if (offset.base<0 || offset.base>=size || end<0 || end>=size) return error(fn,"active read exceeds input/weight/bias tensor");
    if (!read.inLoop && offset.coefficient) return error(fn,"CI-dependent read escapes the loop");
  }
  auto oc=(linear/(ho*wo))%co, batch=linear/(co*ho*wo), oh=(linear/wo)%ho, ow=linear%wo;
  if (c.bias) {
    auto read=reads[biasRead];
    if (read.pointer.argument!=2 || read.inLoop || !equal(read.mask,valid,0) || (valid && !equal(read.pointer.index,oc,0)))
      return error(fn,"bias must be post-reduction B[oc] broadcast");
  }
  for (auto [i,id]:llvm::enumerate(products)) {
    auto product=floats[id];
    auto x=reads[floats[product.a].a], w=reads[floats[product.b].a];
    if (x.pointer.argument!=0) std::swap(x,w);
    int64_t ic=loop?0:i/(kh*kw), row=(i/kw)%kh, col=i%kw;
    int64_t ih=oh*c.strides[0]+row*c.dilations[0]-c.pads[0], iw=ow*c.strides[1]+col*c.dilations[1]-c.pads[1];
    bool active=valid && ih>=0 && ih<hi && iw>=0 && iw<wi;
    if (x.pointer.argument!=0 || w.pointer.argument!=1 || x.inLoop!=static_cast<bool>(loop) || w.inLoop!=static_cast<bool>(loop) ||
        !equal(x.mask,active,0) || !equal(w.mask,valid,0) ||
        (active && !equal(x.pointer.index,(batch*c.input[1]+(oc/(co/c.group))*ci+ic)*hi*wi+ih*wi+iw,loop?hi*wi:0)) ||
        (valid && !equal(w.pointer.index,((oc*ci+ic)*kh+row)*kw+col,loop?kh*kw:0)))
      return error(fn,Twine("NCHW/OIHW window, mask or CI coefficient mismatch at product ")+Twine(i)+", lane "+Twine(linear));
  }
  return success();
}

LogicalResult Analyzer::run(ConvProof &proof) {
  if (failed(contract(proof))) return failure();
  int origin=node(Code::Constant);
  zero=floating(FloatKind::Zero);
  for (auto [i,arg]:llvm::enumerate(fn.getBody().front().getArguments())) {
    auto pointer=dyn_cast<ttir::PointerType>(arg.getType());
    if (!pointer || (!pointer.getPointee().isF32() && !(c.lowPrecision && (pointer.getPointee().isF16() || pointer.getPointee().isBF16())))) return error(fn,"requires supported floating pointer arguments");
    pointers[arg]={static_cast<int>(i),origin};
  }
  if (failed(visit(fn.getBody().front(),false))) return failure();
  SmallVector<int> terms;
  if (stored<0 || failed(flatten(stored,terms))) return error(fn,"missing convolution output");
  if (c.bias) {
    int found=-1;for(auto [i,id]:llvm::enumerate(terms))if(floats[id].kind==FloatKind::Read && reads[floats[id].a].pointer.argument==2 && !reads[floats[id].a].inLoop){if(found>=0)return error(fn,"bias must occur once after reduction");found=i;}
    if(found<0)return error(fn,"bias must be a post-reduction read");biasRead=floats[terms[found]].a;terms.erase(terms.begin()+found);
  }
  if (loop) {
    if (terms.size()!=1 || floats[terms[0]].kind!=FloatKind::Reduction) return error(fn,"output must consume the CI loop result");
    products=loopProducts;
  } else products=terms;
  if (products.size()!=static_cast<size_t>(kh*kw*(loop?1:ci))) return error(fn,"incorrect CI*KH*KW product count");
  for (int id:products) if (floats[id].kind!=FloatKind::Product) return error(fn,"convolution sum contains a non-product term");
  SmallVector<Affine> values;
  values.reserve(indices.size());
  if(failed(evaluate(0,values)))return failure();
  auto weightIndex=[&](int id){auto p=floats[id];auto x=reads[floats[p.a].a],w=reads[floats[p.b].a];if(x.pointer.argument==1)std::swap(x,w);return values[w.pointer.index].base;};
  llvm::stable_sort(products,[&](int x,int y){return weightIndex(x)<weightIndex(y);});
  for(auto [i,id]:llvm::enumerate(products))if(weightIndex(id)!=int64_t(i))return error(fn,"weight product coverage is not a complete convolution window");
  for (int64_t linear=0;linear<c.grid*c.block;++linear)
    if (failed(evaluate(linear,values)) || failed(validate(linear,values))) return failure();
  proof.loop=static_cast<bool>(loop); proof.productsPerIteration=products.size(); proof.channelIterations=loop?ci:1;
  return success();
}
}
LogicalResult analyzeConv(ttir::FuncOp fn,const ConvContract &contract,ConvProof &proof) {
  return Analyzer(fn,contract).run(proof);
}
}
