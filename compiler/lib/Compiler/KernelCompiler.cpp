#include "triton2tpu/Compiler/KernelCompiler.h"
#include "triton2tpu/IR/Dialects.h"
#include "triton2tpu/Conversion/Structured.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mlir;
namespace triton2tpu {
namespace {
struct Argument {std::string name,role;SmallVector<int64_t,4> shape;};
LogicalResult reject(MLIRContext &ctx,const Twine &reason) {
  return emitError(UnknownLoc::get(&ctx),"kernel compiler: ")<<reason;
}
std::string list(ArrayRef<int64_t> values) {
  std::string s;for(auto v:values){if(!s.empty())s+=",";s+=std::to_string(v);}return s;
}
int64_t count(const Argument &a) {int64_t n=1;for(auto d:a.shape)n*=d;return n;}
}
FailureOr<OwningOpRef<ModuleOp>> compileKernel(MLIRContext &ctx,StringRef text,
    const llvm::json::Object &invocation,llvm::json::Object &report) {
  SmallVector<Argument> args;SmallVector<unsigned> inputs;int weight=-1,bias=-1,output=-1;
  auto entries=invocation.getArray("arguments");auto grid=invocation.getArray("grid");
  auto block=invocation.getInteger("block");
  if(!entries || !grid || grid->empty() || grid->size()>3 || !(*grid)[0].getAsInteger() || !block ||
     invocation.getString("aliasing")!=std::optional<StringRef>("disjoint") ||
     invocation.getString("layout")!=std::optional<StringRef>("contiguous")) {
    (void)reject(ctx,"requires arguments, static grid, block, disjoint aliasing and contiguous layout");return failure();
  }
  llvm::StringSet<> names;
  for(const auto &entry:*entries) {
    auto object=entry.getAsObject();auto name=object?object->getString("name"):std::nullopt;
    auto role=object?object->getString("role"):std::nullopt;auto shape=object?object->getArray("shape"):nullptr;
    if(!name || name->empty() || !names.insert(*name).second || !role || !shape || shape->empty() ||
       object->getString("dtype")!=std::optional<StringRef>("float32")) {
      (void)reject(ctx,"requires unique named float32 pointer arguments with static shapes and roles");return failure();
    }
    Argument a{name->str(),role->str(),{}};__int128 n=1;
    for(const auto &extent:*shape) {
      auto d=extent.getAsInteger();if(!d || *d<=0 || *d>INT32_MAX || (n*=*d)>INT32_MAX) {
        (void)reject(ctx,"shape exceeds positive static i32 indexing");return failure();
      }a.shape.push_back(*d);
    }
    int index=args.size();
    if(*role=="input") inputs.push_back(index);
    else {
      int *slot=*role=="weight"?&weight:*role=="bias"?&bias:*role=="output"?&output:nullptr;
      if(!slot || *slot!=-1){(void)reject(ctx,"requires one output and at most one frozen weight/bias");return failure();}*slot=index;
    }
    args.push_back(std::move(a));
  }
  if(inputs.empty() || output<0 || (bias>=0 && weight<0)) {
    (void)reject(ctx,"unsupported pointer roles: inputs, one output, optional frozen W/B");return failure();
  }
  auto original=parseSourceString<ModuleOp>(text,&ctx,"user-kernel.ttir");if(!original)return failure();
  auto functions=original->getOps<ttir::FuncOp>();
  if(original->getBody()->getOperations().size()!=1 || !llvm::hasSingleElement(functions)) {
    (void)reject(ctx,"requires exactly one specialized TTIR entry function");return failure();
  }
  auto fn=*functions.begin();
  if(!llvm::hasSingleElement(fn.getBody()) || fn.getBody().front().getNumArguments()!=args.size()) {
    (void)reject(ctx,"invocation argument order/count differs from specialized TTIR");return failure();
  }
  // Canonicalize pointer ABI by SSA replacement, independent of user names/order.
  SmallVector<int> order;for(auto i:inputs)order.push_back(i);
  bool pointwise=weight<0 && args[inputs[0]].shape==args[output].shape;
  if(weight>=0) {order.push_back(weight);if(bias>=0)order.push_back(bias);}
  order.push_back(output);
  auto &body=fn.getBody().front();unsigned oldCount=body.getNumArguments();
  SmallVector<Type> types;SmallVector<BlockArgument> replacement;
  for(int index:order) {
    Type type=body.getArgument(index).getType();
    auto ptr=dyn_cast<ttir::PointerType>(type);
    if(!ptr || !ptr.getPointee().isF32()) {(void)reject(ctx,"only float32 pointers are supported");return failure();}
    types.push_back(type);replacement.push_back(body.addArgument(type,fn.getLoc()));
  }
  for(auto [i,index]:llvm::enumerate(order))body.getArgument(index).replaceAllUsesWith(replacement[i]);
  body.eraseArguments(0,oldCount);fn->setAttr("function_type",TypeAttr::get(FunctionType::get(&ctx,types,{})));
  fn->removeAttr("arg_attrs");
  auto &x=args[inputs[0]];auto &z=args[output];
  std::string common="grid="+std::to_string(*(*grid)[0].getAsInteger())+" block="+std::to_string(*block)+" disjoint-io=true ";
  bool finite=invocation.getBoolean("finite_values").value_or(false);
  std::string finiteOption="finite-values="+std::string(finite?"true ":"false ");
  SmallVector<std::string> candidates;
  if(grid->size()==1 && pointwise && (x.shape.size()==1 || x.shape.size()==2 || x.shape.size()==4) &&
     llvm::all_of(inputs,[&](unsigned i){return args[i].shape==x.shape;}))
    candidates.push_back("convert-ttir-to-top{"+common+finiteOption+"num-elements="+std::to_string(count(x))+" logical-shape="+list(x.shape)+"}");
  if(grid->size()==1 && weight>=0 && inputs.size()==1) {
    auto &w=args[weight];
    if(x.shape.size()==2 && w.shape.size()==2 && x.shape[0]==1 && x.shape[1]==w.shape[1] &&
       z.shape==SmallVector<int64_t,4>({1,w.shape[0]}) && bias>=0 && args[bias].shape==SmallVector<int64_t,4>({w.shape[0]}))
      candidates.push_back("convert-ttir-linear-to-top{"+common+"input-features="+std::to_string(x.shape[1])+" output-features="+std::to_string(w.shape[0])+" layout=contiguous weight-layout=OI constant-weights=true}");
    if(x.shape.size()==4 && w.shape.size()==4 && z.shape.size()==4 && x.shape[0]==1 && z.shape[0]==1 &&
       x.shape[1]==w.shape[1] && z.shape[1]==w.shape[0] &&
       (bias<0 || args[bias].shape==SmallVector<int64_t,4>({w.shape[0]}))) {
      for(int64_t stride:{1,2})for(int64_t pad:{int64_t(0),w.shape[2]/2}) {
        if(z.shape[2]!=(x.shape[2]+2*pad-w.shape[2])/stride+1 || z.shape[3]!=(x.shape[3]+2*pad-w.shape[3])/stride+1)continue;
        auto pipeline="convert-ttir-conv-to-top{"+common+"input-shape="+list(x.shape)+" weight-shape="+list(w.shape)+
          " strides="+std::to_string(stride)+","+std::to_string(stride)+" pads="+list({pad,pad,pad,pad})+
          " dilations=1,1 layout=NCHW weight-layout=OIHW group=1 constant-weights=true bias="+(bias>=0?"true":"false")+"}";
        if(!llvm::is_contained(candidates,pipeline))candidates.push_back(std::move(pipeline));
      }
    }
  }
  if(grid->size()==1 && weight<0 && inputs.size()==1 && x.shape.size()==4 && z.shape.size()==4 && x.shape[0]==1 && z.shape[0]==1 && x.shape[1]==z.shape[1]) {
    std::string prefix="convert-ttir-pool-to-top{"+common+finiteOption+"layout=NCHW input-shape="+list(x.shape);
    if(z.shape[2]==(x.shape[2]+1)/2 && z.shape[3]==(x.shape[3]+1)/2)
      candidates.push_back(prefix+" kernel-shape=3,3 strides=2,2 pads=1,1,1,1}");
    if(z.shape[2]==1 && z.shape[3]==1)
      candidates.push_back(prefix+" kernel-shape="+list({x.shape[2],x.shape[3]})+" strides=1,1 pads=0,0,0,0}");
  }
  if(grid->size()==1 && weight<0 && x.shape.size()==2 && z.shape.size()==2 &&
     llvm::all_of(inputs,[&](unsigned i){return args[i].shape==x.shape;}))
    candidates.push_back("convert-ttir-rows-to-top{"+common+finiteOption+"input-shape="+list(x.shape)+" output-shape="+list(z.shape)+"}");
  if(grid->size()==2 && ((weight<0 && (inputs.size()==2 || inputs.size()==3)) || (weight>=0 && inputs.size()==1))) {
    auto &a=args[inputs[0]];auto &b=args[weight>=0?weight:inputs[1]];
    if(a.shape.size()==2 && b.shape.size()==2 && a.shape[1]==b.shape[0] && z.shape==SmallVector<int64_t,4>({a.shape[0],b.shape[1]})) {
      bool hasBias=bias>=0 || inputs.size()==3;
      if(hasBias && args[bias>=0?bias:inputs[2]].shape!=SmallVector<int64_t,4>({b.shape[1]})){(void)reject(ctx,"matmul bias must be [N]");return failure();}
      SmallVector<int64_t> launch;for(auto &g:*grid) {auto n=g.getAsInteger();if(!n || *n<=0){(void)reject(ctx,"invalid static grid");return failure();}launch.push_back(*n);}
      candidates.push_back("convert-ttir-matmul-to-top{left-shape="+list(a.shape)+" right-shape="+list(b.shape)+" grid-shape="+list(launch)+" block="+std::to_string(*block)+" bias="+(hasBias?"true":"false")+" constant-right="+(weight>=0?"true ":"false ")+"disjoint-io=true "+finiteOption+"}");
    }
  }
  llvm::json::Array attempts;
  for(const auto &pipeline:candidates) {
    OwningOpRef<ModuleOp> candidate(cast<ModuleOp>((*original)->clone()));
    std::string diagnostics;llvm::raw_string_ostream diagnosticStream(diagnostics);
    bool passed=false;
    {
      ScopedDiagnosticHandler handler(&ctx,[&](Diagnostic &d){d.print(diagnosticStream);diagnosticStream<<"\n";return success();});
      PassManager pm(&ctx);passed=succeeded(parsePassPipeline(pipeline,pm)) && succeeded(pm.run(*candidate));
    }
    if(!passed) {attempts.push_back(llvm::json::Object{{"pipeline",pipeline},{"diagnostic",diagnostics}});continue;}
    auto main=candidate->lookupSymbol<func::FuncOp>("main");
    auto resultType=RankedTensorType::get(z.shape,Float32Type::get(&ctx));
    if(!main || main.getNumResults()!=1 || main.getResultTypes()[0]!=resultType) {
      attempts.push_back(llvm::json::Object{{"pipeline",pipeline},{"diagnostic","proven result shape differs from invocation"}});continue;
    }
    llvm::json::Array runtime;llvm::BitVector unused(main.getNumArguments());
    for(auto [i,arg]:llvm::enumerate(main.getArguments())) {
      if(arg.use_empty()) {unused.set(i);continue;}
      if(i>=inputs.size() || arg.getType()!=RankedTensorType::get(args[inputs[i]].shape,Float32Type::get(&ctx))) {
        (void)reject(ctx,"proven runtime shape differs from invocation");return failure();
      }
      std::string tensorName = i == 0 ? "X" : i == 1 ? "Y" : "X"+std::to_string(i);
      runtime.push_back(llvm::json::Object{{"argument",args[inputs[i]].name},{"tensor",tensorName}});
    }
    main.eraseArguments(unused);
    if(failed(verify(*candidate)))return failure();
    llvm::json::Array constants;
    if(weight>=0)constants.push_back(llvm::json::Object{{"argument",args[weight].name},{"tensor","W"}});
    if(bias>=0)constants.push_back(llvm::json::Object{{"argument",args[bias].name},{"tensor","B"}});
    llvm::json::Array operations;main.walk([&](Operation *op){if(op->getName().getDialectNamespace()=="top")operations.push_back(op->getName().getStringRef().str());});
    auto digest=llvm::SHA256::hash(llvm::arrayRefFromStringRef(text));
    report=llvm::json::Object{{"status","passed"},{"ttir_sha256",llvm::toHex(ArrayRef<uint8_t>(digest),true)},
      {"pipeline",pipeline},{"inputs",std::move(runtime)},{"constants",std::move(constants)},
      {"generated_constants",generatedConstants(*candidate)},{"output",z.name},{"operations",std::move(operations)},{"rejected_candidates",std::move(attempts)}};
    return std::move(candidate);
  }
  (void)reject(ctx,"unsupported Triton kernel: no candidate passed native semantic proof");
  for(const auto &attempt:attempts)llvm::errs()<<llvm::formatv("{0:2}\n",attempt);
  return failure();
}
}
