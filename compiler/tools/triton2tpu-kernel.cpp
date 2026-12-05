#include "triton2tpu/Compiler/KernelCompiler.h"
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

#include "llvm/Support/MemoryBuffer.h"
int main(int argc,char **argv) {
  llvm::cl::opt<std::string> source(llvm::cl::Positional,llvm::cl::Required,llvm::cl::desc("Real specialized TTIR"));
  llvm::cl::opt<std::string> invocation("invocation",llvm::cl::Required);
  llvm::cl::opt<std::string> output("o",llvm::cl::Required),reportFile("report",llvm::cl::Required);
  llvm::cl::ParseCommandLineOptions(argc,argv,"Triton2TPU automatic kernel compiler\n");
  mlir::DialectRegistry registry;registry.insert<triton2tpu::ttir::TTIRDialect,triton2tpu::top::TopDialect,
      mlir::arith::ArithDialect,mlir::math::MathDialect,mlir::func::FuncDialect,mlir::scf::SCFDialect,mlir::tensor::TensorDialect>();
  mlir::MLIRContext context(registry);context.disableMultithreading();context.loadAllAvailableDialects();
  triton2tpu::registerConversionPasses();triton2tpu::registerTensorConversionPass();triton2tpu::registerStructuredConversionPasses();triton2tpu::registerMatMulConversionPass();triton2tpu::registerConvConversionPass();triton2tpu::registerHeadConversionPasses();
  auto text=llvm::MemoryBuffer::getFile(source),manifest=llvm::MemoryBuffer::getFile(invocation);
  if(!text || !manifest){llvm::errs()<<"cannot read TTIR/invocation\n";return 1;}
  auto json=llvm::json::parse((*manifest)->getBuffer());
  if(!json){llvm::errs()<<llvm::toString(json.takeError())<<"\n";return 1;}
  auto object=json->getAsObject();if(!object){llvm::errs()<<"expected invocation object\n";return 1;}
  llvm::json::Object report;auto result=triton2tpu::compileKernel(context,(*text)->getBuffer(),*object,report);
  if(mlir::failed(result))return 1;
  std::error_code ec;llvm::ToolOutputFile file(output,ec,llvm::sys::fs::OF_Text);
  if(ec){llvm::errs()<<ec.message()<<"\n";return 1;}
  (*result)->print(file.os(),mlir::OpPrintingFlags().enableDebugInfo());file.os()<<"\n";file.keep();
  llvm::ToolOutputFile reportOut(reportFile,ec,llvm::sys::fs::OF_Text);
  if(ec){llvm::errs()<<ec.message()<<"\n";return 1;}
  reportOut.os()<<llvm::formatv("{0:2}\n",llvm::json::Value(std::move(report)));reportOut.keep();return 0;
}
