include "mlir/IR/OpBase.td"

// A registered, deliberately restricted textual interface to real TTIR.
// Not the full upstream Triton dialect or a binary-compatible replacement.
def TTIR_Dialect : Dialect {
  let name = "tt";
  let cppNamespace = "::triton2tpu::ttir";
  let summary = "Supported TTIR input schema for the standalone compiler";
  let useDefaultTypePrinterParser = 0;
  let extraClassDeclaration = [{
    ::mlir::Type parseType(::mlir::DialectAsmParser &parser) const override;
    void printType(::mlir::Type type, ::mlir::DialectAsmPrinter &printer) const override;
  }];
}
// The output subset is checked again by the official TPU-MLIR parser/backend.
def Top_Dialect : Dialect {
  let name = "top";
  let cppNamespace = "::triton2tpu::top";
  let summary = "Supported TPU-MLIR Top interchange schema";
  let usePropertiesForAttributes = 0;
}
