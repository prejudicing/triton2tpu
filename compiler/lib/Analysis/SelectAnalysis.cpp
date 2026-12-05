#include "triton2tpu/Analysis/SelectAnalysis.h"
#include "triton2tpu/IR/Dialects.h"
using namespace mlir;
namespace triton2tpu {
namespace {
Value unsplat(Value v) {
  while(auto s=v.getDefiningOp<ttir::SplatOp>())v=s.getSrc();
  return v;
}
bool same(SelectValue a,SelectValue b) {
  if(a.tensor && b.tensor)return a.tensor==b.tensor;
  return a.constant && b.constant && a.constant.getValue()==b.constant.getValue();
}
bool zero(SelectValue a) {return a.constant && a.constant.getValue().isZero();}
bool ordered(arith::CmpFPredicate p) {
  return p==arith::CmpFPredicate::OGT || p==arith::CmpFPredicate::OGE ||
         p==arith::CmpFPredicate::OLT || p==arith::CmpFPredicate::OLE;
}
bool greater(arith::CmpFPredicate p) {return p==arith::CmpFPredicate::OGT || p==arith::CmpFPredicate::OGE;}
}
FailureOr<SelectPlan> analyzeSelect(arith::SelectOp select,
    llvm::function_ref<SelectValue(Value)> lookup,bool finite) {
  auto reject=[&](StringRef why)->FailureOr<SelectPlan> {select.emitError("select semantics: ")<<why;return failure();};
  if(!finite)return reject("requires finite-values for valid operands and intermediates");
  auto cmp=unsplat(select.getCondition()).getDefiningOp<arith::CmpFOp>();
  if(!cmp || !ordered(cmp.getPredicate()))return reject("requires an ordered <, <=, > or >= floating comparison");
  if(cmp.getFastmath()!=arith::FastMathFlags::none)return reject("comparison fastmath is unsupported");
  Value lhs=cmp.getLhs(),rhs=cmp.getRhs();
  auto a=lookup(lhs),b=lookup(rhs),t=lookup(select.getTrueValue()),f=lookup(select.getFalseValue());
  for(auto v:{a,b,t,f}) {
    if(!v.tensor && !v.constant)return reject("comparison/branches must be proven FP32 tensor expressions or constants");
    if(v.constant && (!v.constant.getType().isF32() || !v.constant.getValue().isFinite()))return reject("data select constants must be finite FP32");
  }
  bool direct=same(t,a) && same(f,b),reverse=same(t,b) && same(f,a);
  if(direct || reverse) {
    bool maximum=greater(cmp.getPredicate())==direct;
    if(a.tensor && b.tensor)return SelectPlan{maximum?"top.Max":"top.Min",{lhs,rhs},{}};
    if(a.tensor!=Value() || b.tensor!=Value()) {
      Value tensor=a.tensor?lhs:rhs;FloatAttr scalar=a.constant?a.constant:b.constant;
      if(maximum && scalar.getValue().isZero())return SelectPlan{"top.Relu",{tensor},{}};
      return SelectPlan{maximum?"top.MaxConst":"top.MinConst",{tensor},scalar};
    }
  }
  // Normalize a comparison against zero to its positive/negative branches.
  bool positive=greater(cmp.getPredicate());Value x=lhs;SelectValue data=a;
  if(zero(a) && b.tensor) {x=rhs;data=b;positive=!positive;}
  else if(!a.tensor || !zero(b))return reject("unproven selection; supports min/max, zero-threshold Abs/ReLU/LeakyReLU");
  Value negBranch=positive?select.getFalseValue():select.getTrueValue();
  auto pos=positive?t:f;
  if(!same(pos,data))return reject("positive branch must preserve the compared tensor expression");
  Value branch=unsplat(negBranch);
  if(auto neg=branch.getDefiningOp<arith::NegFOp>();neg && same(lookup(neg.getOperand()),data) && neg.getFastmath()==arith::FastMathFlags::none)
    return SelectPlan{"top.Abs",{x},{}};
  auto mul=branch.getDefiningOp<arith::MulFOp>();
  if(!mul || mul.getFastmath()!=arith::FastMathFlags::none)return reject("negative branch must be the same tensor times a finite slope");
  auto l=lookup(mul.getLhs()),r=lookup(mul.getRhs());
  FloatAttr slope=same(l,data)?r.constant:same(r,data)?l.constant:FloatAttr();
  if(!slope || !slope.getType().isF32() || !slope.getValue().isFinite())return reject("slope must multiply the compared tensor, with a finite FP32 constant");
  if(slope.getValueAsDouble()==-1.)return SelectPlan{"top.Abs",{x},{}};
  if(slope.getValueAsDouble()<0. || slope.getValueAsDouble()>1.)return reject("LeakyReLU slope is supported in [0,1]");
  if(slope.getValue().isZero())return SelectPlan{"top.Relu",{x},{}};
  return SelectPlan{"top.LeakyRelu",{x},slope};
}
}
