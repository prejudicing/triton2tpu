#include "triton2tpu/Analysis/ConvAnalysis.h"
#include "triton2tpu/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/JSON.h"

using namespace mlir;
namespace triton2tpu {
namespace {
// The enclosing pass proves the complete source kernel before enabling this
// rewrite. Weight operands are frozen by the explicit deployment contract.
struct ConvertConv : OpRewritePattern<ttir::FuncOp> {
  ConvertConv(MLIRContext *context, ConvContract contract, ConvProof proof)
      : OpRewritePattern(context), contract(std::move(contract)), proof(std::move(proof)) {}
  LogicalResult matchAndRewrite(ttir::FuncOp fn, PatternRewriter &r) const override {
    auto input=RankedTensorType::get(contract.input,r.getF32Type());
    auto weight=RankedTensorType::get(contract.weight,r.getF32Type());
    auto output=RankedTensorType::get(proof.output,r.getF32Type());
    auto main=r.create<func::FuncOp>(fn.getLoc(),"main",r.getFunctionType({input},{output}));
    Block *entry=main.addEntryBlock();
    r.setInsertionPointToStart(entry);
    auto make=[&](StringRef kind,StringRef name,Type type,ValueRange operands,NamedAttrList attrs={}) {
      OperationState state(NameLoc::get(r.getStringAttr(name)),kind);
      state.addTypes(type); state.addOperands(operands); state.addAttributes(attrs);
      return r.create(state)->getResult(0);
    };
    NamedAttrList inputAttrs;
    inputAttrs.set("do_preprocess",r.getBoolAttr(false));
    Value x=make("top.Input","X",input,entry->getArgument(0),inputAttrs);
    Value w=make("top.Weight","W",weight,{});
    Value b=contract.bias?make("top.Weight","B",RankedTensorType::get({contract.weight[0]},r.getF32Type()),{}):
                          make("top.None","none",r.getNoneType(),{});
    NamedAttrList attrs;
    attrs.set("kernel_shape",r.getI64ArrayAttr(ArrayRef<int64_t>(contract.weight).drop_front(2)));
    attrs.set("strides",r.getI64ArrayAttr(contract.strides));
    attrs.set("pads",r.getI64ArrayAttr(contract.pads));
    attrs.set("dilations",r.getI64ArrayAttr(contract.dilations));
    attrs.set("group",r.getI64IntegerAttr(contract.group));
    attrs.set("do_relu",r.getBoolAttr(false));
    attrs.set("relu_limit",r.getF64FloatAttr(-1));
    auto result=make("top.Conv","result",output,{x,w,b},attrs);
    r.create<func::ReturnOp>(fn.getLoc(),result);
    r.eraseOp(fn);
    return success();
  }
  ConvContract contract;
  ConvProof proof;
};

struct TTIRConvToTopPass : PassWrapper<TTIRConvToTopPass,OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TTIRConvToTopPass)
  TTIRConvToTopPass()=default;
  TTIRConvToTopPass(const TTIRConvToTopPass &p):PassWrapper(p) {}
  StringRef getArgument() const override { return "convert-ttir-conv-to-top"; }
  StringRef getDescription() const override { return "Prove NCHW/OIHW TTIR convolution and CI reduction, then raise to Top Conv"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<top::TopDialect,func::FuncDialect,scf::SCFDialect,arith::ArithDialect>();
  }
  ListOption<int64_t> input{*this,"input-shape",llvm::cl::desc("Static NCHW input shape")};
  ListOption<int64_t> weight{*this,"weight-shape",llvm::cl::desc("Static OIHW weight shape")};
  ListOption<int64_t> strides{*this,"strides",llvm::cl::desc("Height/width strides")};
  ListOption<int64_t> pads{*this,"pads",llvm::cl::desc("Top/left/bottom/right padding")};
  ListOption<int64_t> dilations{*this,"dilations",llvm::cl::desc("Positive height/width dilations; default 1,1")};
  Option<std::string> layout{*this,"layout",llvm::cl::init("NCHW")};
  Option<std::string> weightLayout{*this,"weight-layout",llvm::cl::init("OIHW")};
  Option<int64_t> group{*this,"group",llvm::cl::init(1)};
  Option<int64_t> grid{*this,"grid",llvm::cl::init(0)};
  Option<int64_t> block{*this,"block",llvm::cl::init(0)};
  Option<bool> low{*this,"low-precision",llvm::cl::init(false)};
  Option<bool> bias{*this,"bias",llvm::cl::init(true)};
  Option<bool> disjoint{*this,"disjoint-io",llvm::cl::init(false)};
  Option<bool> constants{*this,"constant-weights",llvm::cl::desc("Caller binds W/[B] to weights.npz constants"),llvm::cl::init(false)};
  Option<bool> printProof{*this,"print-proof",llvm::cl::desc("Print the completed native proof summary as JSON"),llvm::cl::init(false)};
  Statistic lanes{this,"checked-output-lanes","All launched output lanes verified without sampling"};
  Statistic products{this,"checked-products-per-lane","Products verified per lane (CI is symbolic)"};
  Statistic iterations{this,"channel-iterations","Channel iterations represented by the loop proof"};
  void runOnOperation() override {
    auto module=getOperation();
    if (!constants) {
      module.emitError("Conv requires explicit constant-weights contract"); return signalPassFailure();
    }
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) || !isa<ttir::FuncOp>(module.getBody()->front())) {
      module.emitError("requires exactly one TTIR function"); return signalPassFailure();
    }
    ConvContract contract;
    contract.input.assign(input.begin(),input.end()); contract.weight.assign(weight.begin(),weight.end());
    contract.strides.assign(strides.begin(),strides.end()); contract.pads.assign(pads.begin(),pads.end());
    if (!dilations.empty()) contract.dilations.assign(dilations.begin(),dilations.end());
    contract.layout=layout; contract.weightLayout=weightLayout; contract.group=group;
    contract.grid=grid; contract.block=block; contract.bias=bias; contract.disjoint=disjoint;contract.lowPrecision=low;
    ConvProof proof;
    auto fn=cast<ttir::FuncOp>(module.getBody()->front());
    if (failed(analyzeConv(fn,contract,proof))) return signalPassFailure();
    if (printProof) {
      llvm::json::Object summary{{"reduction",proof.loop?"scf.for":"static-unroll"},
          {"checked_lanes",proof.checkedLanes},{"products_per_lane",proof.productsPerIteration},
          {"channel_iterations",proof.channelIterations},{"total_products_per_valid_output",contract.weight[1]*contract.weight[2]*contract.weight[3]},
          {"coverage","all launched lanes; exact CI base/coefficient; no channel enumeration"}};
      llvm::errs()<<"triton2tpu-conv-proof: "<<llvm::json::Value(std::move(summary))<<"\n";
    }
    lanes+=proof.checkedLanes; products+=proof.productsPerIteration; iterations+=proof.channelIterations;
    RewritePatternSet patterns(&getContext());
    patterns.add<ConvertConv>(&getContext(),contract,proof);
    if (failed(applyPatternsGreedily(module,std::move(patterns)))) return signalPassFailure();
    if (!module.getOps<ttir::FuncOp>().empty()) { module.emitError("Conv was not converted"); return signalPassFailure(); }
    Builder b(&getContext());
    module.setSymName("kernel");
    for (auto [key,value]:{std::pair{"module.chip","ALL"},{"module.platform","TPULANG"},
         {"module.state","TOP_F32"},{"module.top_run_mode","STATIC"},{"module.weight_file","weights.npz"}})
      module->setAttr(key,b.getStringAttr(value));
  }
};
}
void registerConvConversionPass() { PassRegistration<TTIRConvToTopPass>(); }
}
