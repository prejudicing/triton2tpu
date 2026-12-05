#include "triton2tpu/Compiler/ModelCompiler.h"
#include "triton2tpu/Conversion/Passes.h"
#include "triton2tpu/Conversion/TensorToTop.h"
#include "triton2tpu/IR/Dialects.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/FileSystem.h"

int main(int argc,char **argv) {
  llvm::cl::opt<std::string> source("source",llvm::cl::Required,llvm::cl::desc("Kernel package directory: graph.json, layers/, weights.npz"));
  llvm::cl::opt<std::string> graph("graph",llvm::cl::desc("Override graph manifest"));
  llvm::cl::opt<std::string> output("o",llvm::cl::Required),reportFile("report"),dump("dump-kernels");
  llvm::cl::opt<bool> finite("finite-values",llvm::cl::init(false));
  llvm::cl::list<std::string> outputs("outputs",llvm::cl::CommaSeparated);
  llvm::cl::ParseCommandLineOptions(argc,argv,"Triton2TPU native model compiler\n");
  mlir::DialectRegistry registry;registry.insert<triton2tpu::ttir::TTIRDialect,triton2tpu::top::TopDialect,
      mlir::arith::ArithDialect,mlir::math::MathDialect,mlir::func::FuncDialect,mlir::scf::SCFDialect,mlir::tensor::TensorDialect>();
  mlir::MLIRContext context(registry);context.disableMultithreading();context.loadAllAvailableDialects();
  triton2tpu::registerConversionPasses();triton2tpu::registerTensorConversionPass();triton2tpu::registerStructuredConversionPasses();triton2tpu::registerMatMulConversionPass();triton2tpu::registerConvConversionPass();triton2tpu::registerHeadConversionPasses();
  triton2tpu::ModelCompileOptions options;options.source=source;options.graph=graph;options.dumpDirectory=dump;options.finite=finite;
  options.outputs.assign(outputs.begin(),outputs.end());llvm::json::Object report;
  auto result=triton2tpu::compileModel(context,options,report);if(mlir::failed(result))return 1;
  std::error_code ec;llvm::ToolOutputFile file(output,ec,llvm::sys::fs::OF_Text);if(ec){llvm::errs()<<ec.message()<<"\n";return 1;}
  (*result)->print(file.os(),mlir::OpPrintingFlags().enableDebugInfo());file.os()<<"\n";file.keep();
  if(!reportFile.empty()) {llvm::ToolOutputFile json(reportFile,ec,llvm::sys::fs::OF_Text);if(ec){llvm::errs()<<ec.message()<<"\n";return 1;}json.os()<<llvm::formatv("{0:2}\n",llvm::json::Value(std::move(report)));json.keep();}
  return 0;
}
