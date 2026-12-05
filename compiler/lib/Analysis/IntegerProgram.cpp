#include "triton2tpu/Analysis/IntegerProgram.h"
#include <limits>
using namespace mlir;
namespace triton2tpu {
using Code=IndexCode;
using Affine=AffineIndex;
LogicalResult IntegerProgram::evaluate(Operation *anchor,int64_t linear,int64_t block,int64_t channels,
                                      llvm::SmallVectorImpl<AffineIndex> &values) const {
  auto error=[&](const llvm::Twine &message)->LogicalResult { return anchor->emitError("TTIR integer proof: ")<<message; };
  values.clear();
  for (auto expr:expressions) {
    Affine a=expr.a>=0?values[expr.a]:Affine{}, b=expr.b>=0?values[expr.b]:Affine{};
    __int128 base=0, coefficient=0;
    switch (expr.code) {
    case Code::Constant: base=expr.literal; break;
    case Code::Program: base=linear/block; break;
    case Code::Lane: base=linear%block; break;
    case Code::Channel: coefficient=1; break;
    case Code::Add: base=static_cast<__int128>(a.base)+b.base; coefficient=static_cast<__int128>(a.coefficient)+b.coefficient; break;
    case Code::Sub: base=static_cast<__int128>(a.base)-b.base; coefficient=static_cast<__int128>(a.coefficient)-b.coefficient; break;
    case Code::Mul:
      if (a.coefficient && b.coefficient) return error("non-affine CI multiplication");
      base=static_cast<__int128>(a.base)*b.base;
      coefficient=static_cast<__int128>(a.coefficient)*b.base+static_cast<__int128>(b.coefficient)*a.base; break;
    default:
      if (b.coefficient) return error("index divisor/shift/mask must be independent of CI");
      if(a.coefficient && (expr.code==Code::Div || expr.code==Code::Rem) && b.base>0 && a.coefficient%b.base==0 &&
         (a.base%b.base==0 || (a.base>=0 && a.base+a.coefficient*(channels-1)>=0) || (a.base<=0 && a.base+a.coefficient*(channels-1)<=0))) {
        base=expr.code==Code::Div?a.base/b.base:a.base%b.base;coefficient=expr.code==Code::Div?a.coefficient/b.base:0;break;
      }
      if(expr.code==Code::Shl) {
        if(b.base<0 || b.base>=32)return error("undefined i32 shift");
        base=__int128(a.base)*(int64_t(1)<<b.base);coefficient=__int128(a.coefficient)*(int64_t(1)<<b.base);break;
      }
      if (a.coefficient) return error("non-affine CI division/remainder/bitwise/mask");
      if ((expr.code==Code::Div || expr.code==Code::Rem) &&
          (b.base==0 || (a.base==std::numeric_limits<int32_t>::min() && b.base==-1)))
        return error("undefined signed division/remainder in index expression");
      if (expr.code==Code::Div) base=a.base/b.base;
      else if (expr.code==Code::Rem) base=a.base%b.base;
      else if (expr.code==Code::And) base=a.base & b.base;
      else if (expr.code==Code::Or) base=a.base | b.base;
      else if (expr.code==Code::Xor) base=a.base ^ b.base;
      else if (expr.code==Code::ShrS || expr.code==Code::ShrU) {
        if(b.base<0 || b.base>=32)return error("undefined i32 shift");
        base=expr.code==Code::ShrS?int64_t(int32_t(a.base)>>b.base):int64_t(uint32_t(a.base)>>b.base);
      }
      else switch(expr.literal) {
        case 0: base=a.base==b.base; break; case 1: base=a.base!=b.base; break;
        case 2: base=a.base<b.base; break; case 3: base=a.base<=b.base; break;
        case 4: base=a.base>b.base; break; case 5: base=a.base>=b.base; break;
        case 6: base=uint32_t(a.base)<uint32_t(b.base);break;case 7: base=uint32_t(a.base)<=uint32_t(b.base);break;
        case 8: base=uint32_t(a.base)>uint32_t(b.base);break;case 9: base=uint32_t(a.base)>=uint32_t(b.base);break;
      }
    }
    auto end=base+coefficient*(channels-1);
    auto fits=[](__int128 v) { return v>=std::numeric_limits<int32_t>::min() && v<=std::numeric_limits<int32_t>::max(); };
    if (!fits(base) || !fits(end) || !fits(coefficient)) return error("CI affine arithmetic can overflow i32");
    values.push_back({static_cast<int64_t>(base),static_cast<int64_t>(coefficient)});
  }
  return success();
}

}
