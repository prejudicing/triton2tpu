#include "triton2tpu/Analysis/ConvAnalysis.h"
#include "triton2tpu/Analysis/PoolAnalysis.h"
#include "triton2tpu/Conversion/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/Pass.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/JSON.h"
#include <functional>

using namespace mlir;
namespace triton2tpu {
namespace {
Value make(PatternRewriter &r,StringRef op,StringRef name,Type type,ValueRange operands,NamedAttrList attrs={}) {
  OperationState state(NameLoc::get(r.getStringAttr(name)),op);state.addTypes(type);state.addOperands(operands);state.addAttributes(attrs);
  return r.create(state)->getResult(0);
}
void metadata(ModuleOp module) {
  Builder b(module.getContext());module.setSymName("kernel");
  for(auto [key,value]:{std::pair{"module.chip","ALL"},{"module.platform","TPULANG"},{"module.state","TOP_F32"},
      {"module.top_run_mode","STATIC"},{"module.weight_file","weights.npz"}}) module->setAttr(key,b.getStringAttr(value));
}
ttir::FuncOp source(ModuleOp module) {
  if(!llvm::hasSingleElement(module.getBody()->getOperations())) return {};
  return dyn_cast<ttir::FuncOp>(module.getBody()->front());
}
Value input(PatternRewriter &r,ttir::FuncOp fn,RankedTensorType x,RankedTensorType y) {
  auto main=r.create<func::FuncOp>(fn.getLoc(),"main",r.getFunctionType({x},{y}));r.setInsertionPointToStart(main.addEntryBlock());
  NamedAttrList attrs;attrs.set("do_preprocess",r.getBoolAttr(false));
  return make(r,"top.Input","X",x,main.getArgument(0),attrs);
}
struct BuildPattern:OpRewritePattern<ttir::FuncOp> {
  using Emitter=std::function<void(ttir::FuncOp,PatternRewriter&)>;
  BuildPattern(MLIRContext *ctx,Emitter emitter):OpRewritePattern(ctx),emitter(std::move(emitter)) {}
  LogicalResult matchAndRewrite(ttir::FuncOp fn,PatternRewriter &r) const override { emitter(fn,r);r.eraseOp(fn);return success(); }
  Emitter emitter;
};
LogicalResult rewrite(ModuleOp module,BuildPattern::Emitter emitter) {
  RewritePatternSet patterns(module.getContext());patterns.add<BuildPattern>(module.getContext(),std::move(emitter));
  if(failed(applyPatternsGreedily(module,std::move(patterns)))) return failure();
  if(!module.getOps<ttir::FuncOp>().empty()) return module.emitError("head function was not converted");
  metadata(module);return success();
}

struct PoolPass:PassWrapper<PoolPass,OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PoolPass)
  PoolPass()=default;PoolPass(const PoolPass &p):PassWrapper(p) {}
  StringRef getArgument() const override { return "convert-ttir-pool-to-top"; }
  StringRef getDescription() const override { return "Prove statically unrolled MaxPool/global AvgPool TTIR"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<top::TopDialect,func::FuncDialect>(); }
  ListOption<int64_t> shape{*this,"input-shape"},kernel{*this,"kernel-shape"},strides{*this,"strides"},pads{*this,"pads"};
  Option<int64_t> grid{*this,"grid",llvm::cl::init(0)},block{*this,"block",llvm::cl::init(0)};
  Option<bool> low{*this,"low-precision",llvm::cl::init(false)};
  Option<bool> disjoint{*this,"disjoint-io",llvm::cl::init(false)},finite{*this,"finite-values",llvm::cl::init(false)};
  Option<std::string> layout{*this,"layout",llvm::cl::init("NCHW")};
  void runOnOperation() override {
    auto module=getOperation();auto fn=source(module);
    if(!fn || layout!="NCHW") { module.emitError("requires one NCHW TTIR pool function");return signalPassFailure(); }
    PoolContract c;c.input.assign(shape.begin(),shape.end());c.kernel.assign(kernel.begin(),kernel.end());
    c.strides.assign(strides.begin(),strides.end());c.pads.assign(pads.begin(),pads.end());c.grid=grid;c.block=block;c.disjoint=disjoint;c.finite=finite;c.lowPrecision=low;
    PoolProof p;if(failed(analyzePool(fn,c,p))) return signalPassFailure();
    if(failed(rewrite(module,[c,p](ttir::FuncOp fn,PatternRewriter &r) {
      auto x=RankedTensorType::get(c.input,r.getF32Type()),y=RankedTensorType::get(p.output,r.getF32Type());
      auto value=input(r,fn,x,y);NamedAttrList attrs;
      attrs.set("kernel_shape",r.getI64ArrayAttr(c.kernel));attrs.set("strides",r.getI64ArrayAttr(c.strides));attrs.set("pads",r.getI64ArrayAttr(c.pads));
      attrs.set("ceil_mode",r.getBoolAttr(false));attrs.set("count_include_pad",r.getBoolAttr(true));attrs.set("do_relu",r.getBoolAttr(false));
      auto out=make(r,p.average?"top.AvgPool":"top.MaxPool","result",y,value,attrs);r.create<func::ReturnOp>(fn.getLoc(),out);
    }))) signalPassFailure();
  }
};

struct LinearPass:PassWrapper<LinearPass,OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinearPass)
  LinearPass()=default;LinearPass(const LinearPass &p):PassWrapper(p) {}
  StringRef getArgument() const override { return "convert-ttir-linear-to-top"; }
  StringRef getDescription() const override { return "Prove biased constant FC using the native H=W=1 dot-product analysis"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<top::TopDialect,func::FuncDialect>(); }
  Option<int64_t> k{*this,"input-features",llvm::cl::init(0)},n{*this,"output-features",llvm::cl::init(0)},grid{*this,"grid",llvm::cl::init(0)},block{*this,"block",llvm::cl::init(0)};
  Option<bool> constants{*this,"constant-weights",llvm::cl::init(false)},disjoint{*this,"disjoint-io",llvm::cl::init(false)};
  Option<std::string> layout{*this,"layout",llvm::cl::init("contiguous")},weightLayout{*this,"weight-layout",llvm::cl::init("OI")};
  void runOnOperation() override {
    auto module=getOperation();auto fn=source(module);
    if(!fn || !constants || layout!="contiguous" || weightLayout!="OI") { module.emitError("FC requires contiguous/OI constant weights and one TTIR function");return signalPassFailure(); }
    ConvContract c;c.input={1,k,1,1};c.weight={n,k,1,1};c.strides={1,1};c.pads={0,0,0,0};c.grid=grid;c.block=block;c.disjoint=disjoint;
    ConvProof p;if(failed(analyzeConv(fn,c,p))) return signalPassFailure();
    int64_t inputs=k,outputs=n;
    if(failed(rewrite(module,[inputs,outputs](ttir::FuncOp fn,PatternRewriter &r) {
      auto x=RankedTensorType::get({1,inputs},r.getF32Type()),y=RankedTensorType::get({1,outputs},r.getF32Type());
      auto value=input(r,fn,x,y);
      auto w=make(r,"top.Weight","W",RankedTensorType::get({outputs,inputs},r.getF32Type()),{});
      auto bias=make(r,"top.Weight","B",RankedTensorType::get({outputs},r.getF32Type()),{});
      NamedAttrList perm;perm.set("order",r.getI64ArrayAttr({1,0}));
      auto kn=make(r,"top.Permute","W_kn",RankedTensorType::get({inputs,outputs},r.getF32Type()),w,perm);
      NamedAttrList attrs;for(StringRef name:{"left_transpose","right_transpose","output_transpose","do_relu"}) attrs.set(name,r.getBoolAttr(false));
      attrs.set("keep_dims",r.getBoolAttr(true));
      auto out=make(r,"top.MatMul","result",y,{value,kn,bias},attrs);r.create<func::ReturnOp>(fn.getLoc(),out);
    }))) signalPassFailure();
  }
};

struct ViewPass:PassWrapper<ViewPass,OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ViewPass)
  ViewPass()=default;ViewPass(const ViewPass &p):PassWrapper(p) {}
  StringRef getArgument() const override { return "convert-contiguous-view-to-top"; }
  StringRef getDescription() const override { return "Convert an explicit contiguous NCHW tensor.collapse_shape into Top Reshape"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<top::TopDialect,func::FuncDialect,tensor::TensorDialect>(); }
  Option<bool> contiguous{*this,"contiguous",llvm::cl::init(false)};
  void runOnOperation() override {
    auto module=getOperation();auto functions=module.getOps<func::FuncOp>();
    if(!contiguous || !llvm::hasSingleElement(module.getBody()->getOperations()) || !llvm::hasSingleElement(functions)) { module.emitError("requires one explicit contiguous view function");return signalPassFailure(); }
    auto fn=*functions.begin();
    if(!llvm::hasSingleElement(fn.getBody()) || fn.getNumArguments()!=1 || fn.getNumResults()!=1 || fn.front().getOperations().size()!=2) { fn.emitError("requires one collapse_shape and return");return signalPassFailure(); }
    auto collapse=dyn_cast<tensor::CollapseShapeOp>(fn.front().front());
    auto ret=dyn_cast<func::ReturnOp>(fn.front().back());
    if(!collapse || !ret || ret.getNumOperands()!=1 || ret.getOperand(0)!=collapse.getResult() || collapse.getSrc()!=fn.getArgument(0)) { fn.emitError("view SSA must directly connect input/collapse/return");return signalPassFailure(); }
    auto x=collapse.getSrcType(),y=collapse.getResultType();auto groups=collapse.getReassociationIndices();
    if(x.getRank()!=4 || y.getRank()!=2 || !x.hasStaticShape() || !y.hasStaticShape() || !x.getElementType().isF32() ||
       groups!=SmallVector<ReassociationIndices>({{0},{1,2,3}})) { collapse.emitError("only contiguous NCHW batch-preserving flatten is supported");return signalPassFailure(); }
    __int128 count=1;
    for(int64_t d:x.getShape()) { if(d<=0 || d>INT32_MAX) { fn.emitError("invalid static view extent");return signalPassFailure(); } count*=d;if(count>INT32_MAX) { fn.emitError("view exceeds supported i32 element count");return signalPassFailure(); } }
    fn.setSymName("main");
    PatternRewriter r(&getContext());r.setInsertionPoint(collapse);
    NamedAttrList attrs;attrs.set("do_preprocess",r.getBoolAttr(false));
    auto in=make(r,"top.Input","X",x,fn.getArgument(0),attrs);attrs.clear();attrs.set("shape",r.getI64ArrayAttr(y.getShape()));
    auto out=make(r,"top.Reshape","result",y,in,attrs);r.replaceOp(collapse,out);metadata(module);
  }
};
}
void registerHeadConversionPasses() { PassRegistration<PoolPass>();PassRegistration<LinearPass>();PassRegistration<ViewPass>(); }
}
