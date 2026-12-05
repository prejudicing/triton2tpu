// Members of Lift: reduce in a proven domain of independent groups. Only
// compile-time indices/padding are evaluated here, never runtime tensor data.
struct Padding {bool known=false;double value=0;bool finite=false;};
std::map<std::tuple<void*,int64_t,int64_t>,Padding> paddingCache;
Padding padding(Value v,int64_t lane,int64_t program) {
 auto key=std::make_tuple(v.getAsOpaquePointer(),lane,program);auto found=paddingCache.find(key);if(found!=paddingCache.end())return found->second;
 Padding p;auto *op=v.getDefiningOp();if(!op)return p;
 auto known=[&](double x){return Padding{true,x,std::isfinite(x)};};
 if(auto c=dyn_cast<arith::ConstantOp>(op)) {
  Attribute a=c.getValue();if(auto d=dyn_cast<DenseFPElementsAttr>(a))p=known(d.getValues<APFloat>()[d.isSplat()?0:lane].convertToDouble());
  else if(auto f=dyn_cast<FloatAttr>(a))p=known(f.getValueAsDouble());
  else if(isa<IntegerAttr,DenseIntElementsAttr>(a))p=known(integer(v,lane,program).value);
 } else if(isa<ttir::SplatOp,ttir::ExpandDimsOp,ttir::BroadcastOp,ttir::ReshapeOp,ttir::TransOp>(op))p=padding(op->getOperand(0),project(op,lane),program);
 else if(auto load=dyn_cast<ttir::LoadOp>(op)) {
  auto mask=load.getMask()?integer(load.getMask(),lane,program):Atom{1,-1};p=mask.value?Padding{false,0,contract.finite}:padding(load.getOther(),lane,program);
 } else if(auto select=dyn_cast<arith::SelectOp>(op)) {
  auto condition=dynamic(select.getCondition())?padding(select.getCondition(),lane,program):known(integer(select.getCondition(),lane,program).value);
  if(condition.known)p=padding(condition.value?select.getTrueValue():select.getFalseValue(),lane,program);
 } else if(auto reduce=dyn_cast<ttir::ReduceOp>(op)) {
  Shape s=dims(reduce.getInput().getType()),r=dims(v.getType());int axis=reduce.getAxis();
  if(axis>=0 && axis<int(s.size())) {
   auto c=coordinates(lane,r);bool allIdentity=true;auto &body=reduce.getCombine().front();bool sum=isa<arith::AddFOp>(body.front());double identity=sum?0:-std::numeric_limits<double>::infinity();
   for(int64_t k=0;k<s[axis];++k){Shape q=c;q.insert(q.begin()+axis,k);auto a=padding(reduce.getInput(),linear(q,s),program);allIdentity&=a.known && a.value==identity;}
   p=allIdentity?known(identity):Padding{false,0,contract.finite};
  }
 } else if(isa<arith::ExtFOp,arith::TruncFOp>(op)) {
  p=padding(op->getOperand(0),lane,program);
  Type type=v.getType();if(auto shaped=dyn_cast<RankedTensorType>(type))type=shaped.getElementType();
  if(p.known){APFloat rounded(p.value);bool losesInfo=false;rounded.convert(cast<FloatType>(type).getFloatSemantics(),APFloat::rmNearestTiesToEven,&losesInfo);p=known(rounded.convertToDouble());}
  else if(isa<arith::TruncFOp>(op))p.finite=false;
 } else if(isa<arith::ExtUIOp,arith::UIToFPOp>(op))p=padding(op->getOperand(0),lane,program);
 else if(op->getNumOperands()==2) {
  auto a=padding(op->getOperand(0),lane,program),d=padding(op->getOperand(1),lane,program);
  if(a.known && d.known) {
   double x=a.value,y=d.value;
   if(isa<arith::AddFOp,arith::SubFOp,arith::MulFOp,arith::DivFOp>(op)) {
    Type type=v.getType();if(auto shaped=dyn_cast<RankedTensorType>(type))type=shaped.getElementType();
    auto &semantics=cast<FloatType>(type).getFloatSemantics();APFloat lhs(x),rhs(y);bool losesInfo=false;
    lhs.convert(semantics,APFloat::rmNearestTiesToEven,&losesInfo);rhs.convert(semantics,APFloat::rmNearestTiesToEven,&losesInfo);
    if(isa<arith::AddFOp>(op))lhs.add(rhs,APFloat::rmNearestTiesToEven);else if(isa<arith::SubFOp>(op))lhs.subtract(rhs,APFloat::rmNearestTiesToEven);else if(isa<arith::MulFOp>(op))lhs.multiply(rhs,APFloat::rmNearestTiesToEven);else lhs.divide(rhs,APFloat::rmNearestTiesToEven);
    p=known(lhs.convertToDouble());
   } else if(isa<arith::MaxNumFOp,arith::MaximumFOp>(op))p=known(std::max(x,y));
   else if(isa<arith::AndIOp>(op))p=known(bool(x)&&bool(y));else if(isa<arith::OrIOp>(op))p=known(bool(x)||bool(y));else if(isa<arith::XOrIOp>(op))p=known(bool(x)!=bool(y));
   else if(auto cmp=dyn_cast<arith::CmpFOp>(op)) {
    switch(cmp.getPredicate()) {case arith::CmpFPredicate::OGT:p=known(x>y);break;case arith::CmpFPredicate::OGE:p=known(x>=y);break;case arith::CmpFPredicate::OLT:p=known(x<y);break;case arith::CmpFPredicate::OLE:p=known(x<=y);break;case arith::CmpFPredicate::OEQ:p=known(x==y);break;case arith::CmpFPredicate::ONE:case arith::CmpFPredicate::UNE:p=known(x!=y);break;default:break;}
   }
  } else if(isa<arith::AddFOp,arith::SubFOp>(op)) {
   if(a.known && std::isinf(a.value) && d.finite)p=known(a.value);
   else if(d.known && std::isinf(d.value) && a.finite)p=known(isa<arith::SubFOp>(op)?-d.value:d.value);
  } else if(isa<arith::MulFOp>(op)) {
   if((a.known && a.value==0 && d.finite) || (d.known && d.value==0 && a.finite))p=known(0);
  }
 } else if(op->getNumOperands()==1) {
  auto a=padding(op->getOperand(0),lane,program);
  if(a.known){double x=a.value;
   if(isa<math::ExpOp>(op))p=known(float(std::exp(x)));else if(isa<math::LogOp>(op))p=known(float(std::log(x)));else if(isa<math::SqrtOp>(op))p=known(float(std::sqrt(x)));else if(isa<math::RsqrtOp>(op))p=known(float(1/std::sqrt(x)));else if(isa<math::AbsFOp>(op))p=known(std::abs(x));else if(isa<arith::NegFOp>(op))p=known(-x);
  }
 }
 paddingCache[key]=p;return p;
}
struct Reduction {
 ttir::ReduceOp op;Shape local,groupShape,activeAxes;std::vector<int64_t> groupMap,resultLanes;
 SmallVector<Point> groups;int64_t width=0;bool sum=false;
};
std::optional<Reduction> planReduction(ttir::ReduceOp op,const std::vector<int64_t> &lanes) {
 if(!contract.finite){(void)fail(op,"reductions require finite valid operands/intermediates");return {};}
 Reduction p;p.op=op;p.local=dims(op.getInput().getType());int axis=op.getAxis();
 auto &region=op.getCombine();
 if(axis<0 || axis>=int(p.local.size()) || p.local.size()>3 || !llvm::hasSingleElement(region) || region.front().getNumArguments()!=2 || region.front().getOperations().size()!=2){(void)fail(op,"requires one static rank1..3 sum/max reduction axis");return {};}
 Shape expected=p.local;expected.erase(expected.begin()+axis);
 if(expected!=dims(op.getResult().getType()) || !cast<RankedTensorType>(op.getInput().getType()).getElementType().isF32()){(void)fail(op,"reduction shape/type must match an FP32 input and accumulator");return {};}
 auto &body=region.front();auto &combine=body.front();auto ret=dyn_cast<ttir::ReduceReturnOp>(body.back());
 p.sum=isa<arith::AddFOp>(combine);bool max=isa<arith::MaxNumFOp,arith::MaximumFOp>(combine);
 if((!p.sum && !max) || !body.getArgument(0).getType().isF32() || !body.getArgument(1).getType().isF32() || !ret || ret.getValue()!=combine.getResult(0) ||
    combine.getOperand(0)!=body.getArgument(0) || combine.getOperand(1)!=body.getArgument(1) || cast<arith::ArithFastMathInterface>(combine).getFastMathFlagsAttr().getValue()!=arith::FastMathFlags::none){(void)fail(op,"unproven FP32 reduction combine region");return {};}
 std::map<std::pair<int64_t,int64_t>,int64_t> groups;
 for(int64_t i=0;i<total;++i){auto key=std::make_pair(points[i].program,lanes[i]);auto [it,newGroup]=groups.emplace(key,groups.size());if(newGroup){p.groups.push_back({points[i].program,lanes[i]});p.resultLanes.push_back(lanes[i]);}p.groupMap.push_back(it->second);}
 // Recover independent global group axes, including axes separated by a
 // broadcast reduction dimension in a full-size Norm/Softmax expression.
 for(unsigned d=0;d<output.size();++d)if(output[d]>1){Shape c(output.size(),0);c[d]=1;if(p.groupMap[linear(c,output)]!=p.groupMap[0]){p.activeAxes.push_back(d);p.groupShape.push_back(output[d]);}}
 if(p.groupShape.empty())p.groupShape={1};
 if(count(p.groupShape)!=int64_t(p.groups.size())){(void)fail(op,"reduction groups do not form a rectangular output domain");return {};}
 for(int64_t i=0;i<total;++i){auto c=coordinates(i,output);Shape g;for(auto axis:p.activeAxes)g.push_back(c[axis]);if(p.groupMap[i]!=linear(g,p.groupShape)){(void)fail(op,"reduction groups are not an independent static axis mapping");return {};}}
 double identity=p.sum?0:-std::numeric_limits<double>::infinity();
 for(auto point:p.groups)for(int64_t k=0;k<p.local[axis];++k){auto c=coordinates(point.lane,expected);c.insert(c.begin()+axis,k);auto pad=padding(op.getInput(),linear(c,p.local),point.program);if(!pad.known || pad.value!=identity)p.width=std::max(p.width,k+1);if(bad)return {};}
 if(!p.width)p.width=p.local[axis];
 return p;
}
Value emitReduction(const Reduction &p,StringRef mode) {
 auto op=p.op;
 auto savedOutput=output;auto savedTotal=total;auto savedPoints=std::move(points);auto savedGraph=std::move(graph);
 output=p.groupShape;output.push_back(p.width);total=count(output);points.clear();graph.clear();std::vector<int64_t> lanes;
 Shape localResult=p.local;int axis=op.getAxis();localResult.erase(localResult.begin()+axis);
 for(auto group:p.groups)for(int64_t k=0;k<p.width;++k){auto c=coordinates(group.lane,localResult);c.insert(c.begin()+axis,k);int64_t lane=linear(c,p.local);points.push_back({group.program,lane});lanes.push_back(lane);}
 Value input=data(op.getInput(),lanes);if(!bad && input)input=tile(input,output);Shape reduced=output;reduced.back()=1;Value result;
 if(!bad && input)result=emit("top.Reduce",input,reduced,{attr("axes",b.getI64ArrayAttr({int64_t(output.size()-1)})),attr("keepdims",b.getBoolAttr(true)),attr("mode",b.getStringAttr(mode))});
 output=std::move(savedOutput);total=savedTotal;points=std::move(savedPoints);graph=std::move(savedGraph);
 if(bad || !result)return {};
 Shape broadcast(output.size(),1);for(auto axis:p.activeAxes)broadcast[axis]=output[axis];
 return tile(reshape(result,broadcast),output);
}
std::optional<double> floatingConstant(Value v) {
 while(auto *op=v.getDefiningOp()){
  if(isa<ttir::SplatOp,ttir::ExpandDimsOp,ttir::BroadcastOp,ttir::ReshapeOp,ttir::TransOp>(op)){v=op->getOperand(0);continue;}
  if(auto c=dyn_cast<arith::ConstantOp>(op)){if(auto f=dyn_cast<FloatAttr>(c.getValue()))return f.getValueAsDouble();if(auto d=dyn_cast<DenseFPElementsAttr>(c.getValue());d && d.isSplat())return d.getSplatValue<APFloat>().convertToDouble();}break;
 }
 return {};
}
Value mean(Value lhs,Value rhs,const std::vector<int64_t> &lanes,bool divide) {
 auto factor=floatingConstant(rhs);if(!factor)return {};
 auto projected=lanes;while(auto *op=lhs.getDefiningOp()) {
  if(isa<ttir::SplatOp,ttir::ExpandDimsOp,ttir::BroadcastOp,ttir::ReshapeOp,ttir::TransOp>(op)){for(auto &lane:projected)lane=project(op,lane);lhs=op->getOperand(0);continue;}break;
 }
 auto reduce=lhs.getDefiningOp<ttir::ReduceOp>();if(!reduce || !isa<arith::AddFOp>(reduce.getCombine().front().front()))return {};
 auto p=planReduction(reduce,projected);if(!p)return {};
 if(*factor!=(divide?double(p->width):double(float(1.0/p->width))))return {};
 return emitReduction(*p,"ReduceMean");
}
