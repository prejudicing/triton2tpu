#include "triton2tpu/Compiler/ModelCompiler.h"
#include "triton2tpu/Compiler/KernelCompiler.h"
#include "triton2tpu/IR/Dialects.h"
#include "triton2tpu/Conversion/Structured.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/ADT/StringExtras.h"

using namespace mlir;
namespace triton2tpu {
namespace {
struct Node { std::string name,op;SmallVector<int64_t,4> shape;SmallVector<std::string> inputs; };
std::string path(StringRef root,StringRef part) { llvm::SmallString<256> p(root);llvm::sys::path::append(p,part);return std::string(p); }
llvm::Expected<llvm::json::Value> jsonFile(StringRef file) {
  auto buffer=llvm::MemoryBuffer::getFile(file);
  if(!buffer) return llvm::errorCodeToError(buffer.getError());
  return llvm::json::parse((*buffer)->getBuffer());
}
LogicalResult error(MLIRContext &ctx,const Twine &message) { return emitError(UnknownLoc::get(&ctx),"model compiler: ")<<message; }
LogicalResult integers(MLIRContext &ctx,const llvm::json::Array *array,SmallVectorImpl<int64_t> &values,bool shape=false) {
  if(!array || array->empty()) return error(ctx,"missing/nonempty integer array");
  __int128 size=1;
  for(const auto &entry:*array) {
    auto value=entry.getAsInteger();if(!value) return error(ctx,"expected integer array element");
    if(shape) { if(*value<=0 || *value>INT32_MAX) return error(ctx,"invalid static shape");size*=*value;if(size>INT32_MAX)return error(ctx,"shape exceeds i32 element count"); }
    values.push_back(*value);
  }
  return success();
}
LogicalResult strings(MLIRContext &ctx,const llvm::json::Array *array,SmallVectorImpl<std::string> &values) {
  if(!array) return error(ctx,"missing binding/output string array");
  for(const auto &entry:*array) { auto value=entry.getAsString();if(!value || value->empty())return error(ctx,"invalid binding name");values.push_back(value->str()); }
  return success();
}
LogicalResult optionsFor(MLIRContext &ctx,const Node &node,const llvm::json::Object &c,bool finite,std::string &pipeline) {
  std::string options;
  auto field=[&](StringRef out,StringRef key,bool array=false)->bool {
    std::string value;
    if(array) {
      SmallVector<int64_t> values;if(failed(integers(ctx,c.getArray(key),values)))return false;
      for(auto [i,v]:llvm::enumerate(values)) {if(i)value+=",";value+=std::to_string(v);}
    } else if(auto integer=c.getInteger(key)) value=std::to_string(*integer);
    else if(auto string=c.getString(key)) value=string->str();
    else {(void)error(ctx,"missing contract field "+key);return false;}
    options+=out.str()+"="+value+" ";return true;
  };
  if(node.op=="Reshape") {pipeline="convert-contiguous-view-to-top{contiguous=true}";return success();}
  auto alias=c.getString("aliasing");auto grid=c.getArray("grid");
  if(!alias || !grid || grid->size()!=1 || !(*grid)[0].getAsInteger()) return error(ctx,"requires explicit one-axis launch/alias contract");
  options+="grid="+std::to_string(*(*grid)[0].getAsInteger())+" disjoint-io="+(*alias=="disjoint"?"true ":"false ");
  if(!field("block","block"))return failure();
  std::string pass;
  if(node.op=="Conv") {
    pass="convert-ttir-conv-to-top";
    for(auto [out,key]:{std::pair{"input-shape","input_shape"},{"weight-shape","weight_shape"},{"strides","strides"},{"pads","pads"},{"dilations","dilations"}})
      if(!field(out,key,true))return failure();
    for(auto [out,key]:{std::pair{"layout","layout"},{"weight-layout","weight_layout"},{"group","group"}})if(!field(out,key))return failure();
    auto bias=c.getBoolean("bias");if(!bias)return error(ctx,"missing bias contract");
    options+="bias="+std::string(*bias?"true ":"false ")+"constant-weights=true";
  } else if(node.op=="MatMul") {
    pass="convert-ttir-linear-to-top";
    SmallVector<int64_t> input,weight;
    if(failed(integers(ctx,c.getArray("input_shape"),input,true)) || failed(integers(ctx,c.getArray("weight_shape"),weight,true)))return failure();
    if(input.size()!=2 || weight.size()!=2 || input[0]!=1 || input[1]!=weight[1])return error(ctx,"invalid FC contract shape");
    options+="input-features="+std::to_string(input[1])+" output-features="+std::to_string(weight[0])+" constant-weights=true ";
    if(!field("layout","layout") || !field("weight-layout","weight_layout"))return failure();
  } else if(node.op=="MaxPool" || node.op=="AvgPool") {
    pass="convert-ttir-pool-to-top";
    for(auto [out,key]:{std::pair{"input-shape","input_shape"},{"kernel-shape","kernel_shape"},{"strides","strides"},{"pads","pads"}})
      if(!field(out,key,true))return failure();
    if(!field("layout","layout"))return failure();
    options+="finite-values="+std::string(finite?"true":"false");
  } else if(node.op=="Add" || node.op=="Sub" || node.op=="Mul" || node.op=="Relu") {
    pass="convert-ttir-to-top";
    if(c.getString("layout")!=std::optional<StringRef>("contiguous"))return error(ctx,"pointwise requires a contiguous logical layout");
    if(!field("num-elements","n") || !field("logical-shape","logical_shape",true))return failure();
    options+="finite-values="+std::string(finite?"true":"false");
  } else return error(ctx,"unsupported kernel candidate "+node.op);
  pipeline=pass+"{"+options+"}";return success();
}
OwningOpRef<ModuleOp> viewModule(MLIRContext &ctx,const llvm::json::Object &c) {
  if(c.getString("layout")!=std::optional<StringRef>("NCHW-contiguous")) {(void)error(ctx,"view requires explicit NCHW-contiguous contract");return {};}
  SmallVector<int64_t> shape;
  if(failed(integers(ctx,c.getArray("input_shape"),shape,true)) || shape.size()!=4) {(void)error(ctx,"view requires a rank4 static shape");return {};}
  auto module=ModuleOp::create(UnknownLoc::get(&ctx));OpBuilder b(&ctx);b.setInsertionPointToStart(module.getBody());
  auto input=RankedTensorType::get(shape,b.getF32Type()),output=RankedTensorType::get({shape[0],shape[1]*shape[2]*shape[3]},b.getF32Type());
  auto fn=b.create<func::FuncOp>(module.getLoc(),"main",b.getFunctionType({input},{output}));b.setInsertionPointToStart(fn.addEntryBlock());
  auto collapse=b.create<tensor::CollapseShapeOp>(module.getLoc(),output,fn.getArgument(0),SmallVector<ReassociationIndices>{{0},{1,2,3}});
  b.create<func::ReturnOp>(module.getLoc(),collapse.getResult());return OwningOpRef<ModuleOp>(module);
}
std::string sha(StringRef bytes) { auto value=llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes));return llvm::toHex(ArrayRef<uint8_t>(value),true); }
}

FailureOr<OwningOpRef<ModuleOp>> compileModel(MLIRContext &ctx,const ModelCompileOptions &o,llvm::json::Object &report) {
  auto graph=jsonFile(o.graph.empty()?path(o.source,"graph.json"):o.graph);
  if(!graph) {(void)error(ctx,llvm::toString(graph.takeError()));return failure();}
  auto object=graph->getAsObject();auto array=object?object->getArray("nodes"):nullptr;
  if(!array) {(void)error(ctx,"missing graph nodes");return failure();}
  SmallVector<Node> nodes;llvm::StringMap<RankedTensorType> types;llvm::StringSet<> names;
  SmallVector<Type> inputs,outputs;
  for(const auto &entry:*array) {
    auto v=entry.getAsObject();auto name=v?v->getString("name"):std::nullopt,op=v?v->getString("op"):std::nullopt;
    if(!v || !name || name->empty() || !op || !names.insert(*name).second) {(void)error(ctx,"invalid or duplicate node name/op");return failure();}
    Node n;n.name=name->str();n.op=op->str();
    if(failed(integers(ctx,v->getArray("shape"),n.shape,true)))return failure();
    if(n.op!="input" && n.op!="weight" && failed(strings(ctx,v->getArray("inputs"),n.inputs)))return failure();
    auto type=RankedTensorType::get(n.shape,Float32Type::get(&ctx));types[n.name]=type;
    if(n.op=="input")inputs.push_back(type);nodes.push_back(std::move(n));
  }
  SmallVector<std::string> selected=o.outputs;
  if(selected.empty() && failed(strings(ctx,object->getArray("outputs"),selected)))return failure();
  llvm::StringSet<> outputNames;
  for(const auto &name:selected) {
    if(!types.count(name) || !outputNames.insert(name).second) {(void)error(ctx,"unknown or duplicate requested output "+name);return failure();}
    outputs.push_back(types.lookup(name));
  }
  if(inputs.empty() || outputs.empty()) {(void)error(ctx,"model requires runtime inputs and outputs");return failure();}
  OwningOpRef<ModuleOp> model(ModuleOp::create(UnknownLoc::get(&ctx)));OpBuilder b(&ctx);b.setInsertionPointToStart(model->getBody());
  auto main=b.create<func::FuncOp>(model->getLoc(),"main",b.getFunctionType(inputs,outputs));b.setInsertionPointToStart(main.addEntryBlock());
  llvm::StringMap<Value> values;unsigned inputIndex=0;llvm::json::Array kernels;
  unsigned realKernels=0,views=0,weightCount=0;
  auto create=[&](StringRef kind,StringRef name,Type type,ValueRange operands,NamedAttrList attrs={}) {
    OperationState state(NameLoc::get(b.getStringAttr(name)),kind);state.addTypes(type);state.addOperands(operands);state.addAttributes(attrs);return b.create(state)->getResult(0);
  };
  if(!o.dumpDirectory.empty()) if(auto ec=llvm::sys::fs::create_directories(o.dumpDirectory)) {(void)error(ctx,ec.message());return failure();}
  for(const auto &n:nodes) {
    if(n.op=="input") {NamedAttrList attrs;attrs.set("do_preprocess",b.getBoolAttr(false));values[n.name]=create("top.Input",n.name,types.lookup(n.name),main.getArgument(inputIndex++),attrs);continue;}
    if(n.op=="weight") {values[n.name]=create("top.Weight",n.name,types.lookup(n.name),{});++weightCount;continue;}
    for(const auto &binding:n.inputs) if(!values.count(binding)) {(void)error(ctx,"forward/missing binding "+binding+" in "+n.name);return failure();}
    auto folder=path(path(o.source,"layers"),n.name);auto contract=jsonFile(path(folder,"contract.json"));
    if(!contract) {(void)error(ctx,llvm::toString(contract.takeError()));return failure();}
    auto c=contract->getAsObject();auto bindingObject=c?c->getObject("bindings"):nullptr;SmallVector<std::string> bindings;
    if(!bindingObject || failed(strings(ctx,bindingObject->getArray("inputs"),bindings)) || bindings!=n.inputs || bindingObject->getString("output")!=std::optional<StringRef>(n.name)) {
      (void)error(ctx,"graph/contract binding mismatch in "+n.name);return failure();
    }
    bool generic=n.op=="kernel";
    std::string pipeline;
    if(!generic && failed(optionsFor(ctx,n,*c,o.finite,pipeline)))return failure();
    OwningOpRef<ModuleOp> local;llvm::json::Object item{{"name",n.name},{"candidate",n.op},{"pipeline",pipeline}};
    auto contractBuffer=llvm::MemoryBuffer::getFile(path(folder,"contract.json"));
    if(!contractBuffer) {(void)error(ctx,"cannot read contract provenance");return failure();}
    item["contract_sha256"]=sha((*contractBuffer)->getBuffer());
    llvm::json::Object kernelProof;
    if(n.op=="Reshape") {local=viewModule(ctx,*c);++views;item["origin"]="explicit contiguous host view; not TTIR";}
    else {
      auto filename=path(folder,"kernel.ttir");auto buffer=llvm::MemoryBuffer::getFile(filename);
      if(!buffer) {(void)error(ctx,"cannot read real TTIR "+filename);return failure();}
      item["ttir_sha256"]=sha((*buffer)->getBuffer());
      if(generic) {
        auto invocation=jsonFile(path(folder,"invocation.json"));
        auto abi=invocation?invocation->getAsObject():nullptr;
        if(!abi) {(void)error(ctx,"missing generated kernel invocation in "+n.name);return failure();}
        if(abi->getBoolean("finite_values").value_or(false) && !o.finite) {
          (void)error(ctx,"kernel finite-values assumption requires the model finite-values contract");return failure();
        }
        if(abi->getString("precision_policy")==std::optional<StringRef>("bf16") && object->getString("precision_policy")!=std::optional<StringRef>("bf16")) {(void)error(ctx,"kernel bf16 precision policy requires model agreement");return failure();}
        auto proven=compileKernel(ctx,(*buffer)->getBuffer(),*abi,kernelProof);
        if(failed(proven))return failure();
        local=std::move(*proven);
        item["pipeline"]=kernelProof.getString("pipeline").value_or("").str();
      } else local=parseSourceString<ModuleOp>((*buffer)->getBuffer(),&ctx,filename);
      ++realKernels;
    }
    if(!local)return failure();
    if(!generic) {
      PassManager pm(&ctx);if(failed(parsePassPipeline(pipeline,pm)) || failed(pm.run(*local)))return failure();
    }
    auto functions=local->getOps<func::FuncOp>();if(!llvm::hasSingleElement(functions)) {(void)error(ctx,"native kernel did not produce one function");return failure();}
    auto fn=*functions.begin();auto ret=dyn_cast<func::ReturnOp>(fn.front().back());
    if(!ret || ret.getNumOperands()!=1 || ret.getOperand(0).getType()!=types.lookup(n.name) ||
        !ret.getOperand(0).getDefiningOp() || (!generic && ret.getOperand(0).getDefiningOp()->getName().getStringRef()!="top."+n.op)) {
      (void)error(ctx,"native result op/shape disagrees with graph candidate "+n.name);return failure();
    }
    unsigned runtimeCount=n.inputs.size();
    if(n.op=="Conv" || n.op=="MatMul") {
      if(n.inputs.size()<2 || n.inputs.size()>3) {(void)error(ctx,"invalid constant operand bindings");return failure();}
      runtimeCount=1;
      for(unsigned i=1;i<n.inputs.size();++i) if(!values.lookup(n.inputs[i]).getDefiningOp<top::WeightOp>()) {(void)error(ctx,"W/B must be frozen graph weights");return failure();}
    }
    SmallVector<Value> runtimeSources;
    llvm::StringMap<Value> constantSources;
    if(generic) {
      auto arguments=c->getObject("arguments");
      auto destination=kernelProof.getString("output");
      if(!arguments || !destination || arguments->getString(*destination)!=std::optional<StringRef>(n.name)) {
        (void)error(ctx,"kernel output argument binding disagrees with graph in "+n.name);return failure();
      }
      auto resolve=[&](const llvm::json::Value &entry)->Value {
        auto object=entry.getAsObject();
        auto argument=object?object->getString("argument"):std::nullopt;
        auto tensor=argument && arguments?arguments->getString(*argument):std::nullopt;
        if(!tensor || !llvm::is_contained(n.inputs,tensor->str()))return {};
        return values.lookup(*tensor);
      };
      for(const auto &entry:*kernelProof.getArray("inputs")) {
        auto value=resolve(entry);
        if(!value || value.getDefiningOp<top::WeightOp>()) {(void)error(ctx,"invalid runtime argument binding in "+n.name);return failure();}
        runtimeSources.push_back(value);
      }
      for(const auto &entry:*kernelProof.getArray("constants")) {
        auto value=resolve(entry);
        if(!value || !value.getDefiningOp<top::WeightOp>()) {(void)error(ctx,"kernel constant must bind a frozen graph weight in "+n.name);return failure();}
        constantSources[*entry.getAsObject()->getString("tensor")]=value;
      }
      runtimeCount=runtimeSources.size();
      item["native_proof"]=std::move(kernelProof);
    } else for(unsigned i=0;i<runtimeCount;++i)runtimeSources.push_back(values.lookup(n.inputs[i]));
    IRMapping mapping;
    for(auto [i,arg]:llvm::enumerate(fn.getArguments())) {
      if(i>=runtimeCount) {if(!arg.use_empty()) {(void)error(ctx,"unbound live kernel input");return failure();}continue;}
      auto value=runtimeSources[i];if(value.getType()!=arg.getType()) {(void)error(ctx,"logical input shape mismatch at "+n.name);return failure();}mapping.map(arg,value);
    }
    if(runtimeCount>fn.getNumArguments()) {(void)error(ctx,"extra runtime bindings");return failure();}
    unsigned ordinal=0;
    for(Operation &op:fn.front()) {
      if(isa<func::ReturnOp>(op))continue;
      if(auto input=dyn_cast<top::InputOp>(op)) {
        if(!mapping.contains(input.getInput())) {(void)error(ctx,"unbound Top input");return failure();}
        mapping.map(input.getResult(),mapping.lookup(input.getInput()));continue;
      }
      if(auto weight=dyn_cast<top::WeightOp>(op);weight && !op.hasAttr("t2t.scalar_value")) {
        if(generic) {
          auto loc=dyn_cast<NameLoc>(weight.getLoc());
          auto source=loc?constantSources.lookup(loc.getName()):Value();
          if(!source || source.getType()!=weight.getResult().getType()) {(void)error(ctx,"constant shape/name mismatch at "+n.name);return failure();}
          mapping.map(weight.getResult(),source);continue;
        }
        auto loc=dyn_cast<NameLoc>(weight.getLoc());unsigned i=loc && loc.getName()=="W"?1:loc && loc.getName()=="B"?2:0;
        if(!i || i>=n.inputs.size() || values.lookup(n.inputs[i]).getType()!=weight.getResult().getType()) {(void)error(ctx,"constant shape/name mismatch at "+n.name);return failure();}
        mapping.map(weight.getResult(),values.lookup(n.inputs[i]));continue;
      }
      if(op.getName().getDialectNamespace()!="top") {(void)error(ctx,"unconverted kernel operation");return failure();}
      for(Value operand:op.getOperands())if(!mapping.contains(operand)) {(void)error(ctx,"kernel SSA escapes conversion");return failure();}
      auto clone=b.clone(op,mapping);std::string location;
      if(op.getNumResults()==1 && op.getResult(0)==ret.getOperand(0)) location=n.name;
      else {do {location="__t2t_"+n.name+"_"+std::to_string(ordinal++);}while(!names.insert(location).second);}
      clone->setLoc(NameLoc::get(b.getStringAttr(location)));
    }
    values[n.name]=mapping.lookup(ret.getOperand(0));
    if(!o.dumpDirectory.empty()) {
      std::error_code ec;llvm::raw_fd_ostream out(path(o.dumpDirectory,n.name+".top.mlir"),ec);
      if(ec) {(void)error(ctx,ec.message());return failure();}local->print(out,OpPrintingFlags().enableDebugInfo());
    }
    kernels.push_back(std::move(item));
  }
  SmallVector<Value> results;for(const auto &name:selected) results.push_back(values.lookup(name));
  b.create<func::ReturnOp>(model->getLoc(),results);model->setSymName("kernel");
  for(auto [key,value]:{std::pair{"module.chip","ALL"},{"module.platform","TPULANG"},{"module.state","TOP_F32"},{"module.top_run_mode","STATIC"},{"module.weight_file","weights.npz"}}) (*model)->setAttr(key,b.getStringAttr(value));
  deduplicateNone(*model);
  if(failed(verify(*model)))return failure();
  llvm::json::Array outputJson;for(const auto &name:selected)outputJson.push_back(name);
  report=llvm::json::Object{{"status","passed"},{"real_ttir_kernels",realKernels},{"explicit_views",views},
      {"precision_policy",object->getString("precision_policy").value_or("strict").str()},{"global_codegen",requiresGlobalCodegen(*model)},{"generated_constants",generatedConstants(*model)},{"weights",weightCount},{"outputs",std::move(outputJson)},{"kernels",std::move(kernels)}};
  return std::move(model);
}
}
