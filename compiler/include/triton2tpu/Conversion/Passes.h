#pragma once
namespace triton2tpu {
void registerConversionPasses();
void registerStructuredConversionPasses();
void registerMatMulConversionPass();
void registerConvConversionPass();
void registerHeadConversionPasses();
}
