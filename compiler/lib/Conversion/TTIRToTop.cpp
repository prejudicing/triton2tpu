#include "triton2tpu/Conversion/Passes.h"
#include "triton2tpu/IR/Dialects.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include <limits>

using namespace mlir;
namespace triton2tpu {
namespace {
// Exact affine address in (program_id, lane), not a sample of selected lanes.
struct Affine {
  int64_t program = 0, lane = 0, constant = 0;
  bool operator==(const Affine &b) const {
    return program == b.program && lane == b.lane && constant == b.constant;
  }
  bool scalar() const { return program == 0 && lane == 0; }
};
struct Symbolic {
  enum Kind { Index, Pointer, Mask, Tensor, Float } kind;
  Affine address;
  int argument = -1;
  Value mask;
  bool isZero = false;
};
struct Contract { int64_t n, grid, block; bool disjoint, finite; SmallVector<int64_t,4> logicalShape; };
struct Computation {
  StringRef target;
  Value result;
  SmallVector<Value, 2> operands;
};
struct Analysis {
  llvm::DenseMap<Value, int> loads;
  SmallVector<Computation, 2> computations;
  Value output;
};

LogicalResult analyze(ttir::FuncOp fn, Contract c, Analysis &result) {
  auto reject = [&](Operation *op, const Twine &reason) -> LogicalResult {
    return op->emitError("TTIR-to-Top: ") << reason;
  };
  if (!c.disjoint) return reject(fn, "requires explicit disjoint-io contract");
  __int128 elements=1;
  if(c.logicalShape.size()!=4) return reject(fn,"logical-shape must be rank4");
  for(int64_t extent:c.logicalShape) {
    if(extent<=0 || extent>INT32_MAX) return reject(fn,"invalid logical-shape extent");
    elements*=extent;if(elements>INT32_MAX) return reject(fn,"logical-shape exceeds i32 element count");
  }
  if(elements!=c.n) return reject(fn,"logical-shape element count differs from N");
  if (c.n <= 0 || c.block <= 0 || c.grid != (c.n-1)/c.block+1 ||
      c.n > std::numeric_limits<int32_t>::max() ||
      c.grid > std::numeric_limits<int32_t>::max()/c.block)
    return reject(fn, "requires positive static N/block, grid=ceil(N/block), and non-overflowing i32 indices");
  auto &body = fn.getBody();
  if (!llvm::hasSingleElement(body) || body.front().getNumArguments() != 3)
    return reject(fn, "requires one block and X/Y/Z pointer arguments");
  Block &block = body.front();
  llvm::DenseMap<Value, Symbolic> values;
  for (auto [i, arg] : llvm::enumerate(block.getArguments())) {
    auto ptr = dyn_cast<ttir::PointerType>(arg.getType());
    if (!ptr || !ptr.getPointee().isF32()) return reject(fn, "only FP32 pointers are supported");
    values.insert({arg, {Symbolic::Pointer, {}, static_cast<int>(i), {}}});
  }
  auto canonical = Affine{c.block, 1, 0};
  auto vec = RankedTensorType::get({c.block}, Float32Type::get(fn.getContext()));
  int stores = 0, binaries = 0, relus = 0, loads = 0;
  for (Operation &op : block) {
    if (isa<ttir::ReturnOp>(op)) continue;
    SmallVector<Symbolic> inputs;
    for (Value v : op.getOperands()) {
      auto it = values.find(v);
      if (it == values.end()) return reject(&op, "operand is not part of the supported SSA expression");
      inputs.push_back(it->second);
    }
    Symbolic out{Symbolic::Index, {}};
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
      Attribute attr = constant.getValue();
      if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
        if (!dense.isSplat()) return reject(&op, "requires splat constants");
        if (auto ints = dyn_cast<DenseIntElementsAttr>(dense)) {
          if (!ints.getElementType().isInteger(32)) return reject(&op, "only i32 index constants are supported");
          out.address.constant = ints.getSplatValue<APInt>().getSExtValue();
        } else if (dense.getElementType().isF32()) {
          out.kind = Symbolic::Float;
          out.isZero = dense.getSplatValue<APFloat>().isZero();
        }
        else return reject(&op, "unsupported constant type");
      } else if (auto integer = dyn_cast<IntegerAttr>(attr)) {
        if (!integer.getType().isInteger(32)) return reject(&op, "only i32 index constants are supported");
        out.address.constant = integer.getInt();
      } else if (auto floating = dyn_cast<FloatAttr>(attr); floating && floating.getType().isF32()) {
        out.kind = Symbolic::Float;
        out.isZero = floating.getValue().isZero();
      } else return reject(&op, "unsupported constant");
    } else if (auto pid = dyn_cast<ttir::GetProgramIdOp>(op)) {
      if (pid.getAxis() != 0) return reject(&op, "only program_id(0) is supported");
      out.address.program = 1;
    } else if (auto range = dyn_cast<ttir::MakeRangeOp>(op)) {
      if (range.getStart() != 0 || range.getEnd() != c.block)
        return reject(&op, "requires make_range(0, block)");
      out.address.lane = 1;
    } else if (isa<ttir::SplatOp>(op)) {
      out = inputs[0];
    } else if (isa<arith::AddIOp, arith::MulIOp>(op)) {
      if (inputs[0].kind != Symbolic::Index || inputs[1].kind != Symbolic::Index)
        return reject(&op, "index arithmetic requires integer affine operands");
      auto a = inputs[0].address, b = inputs[1].address;
      if (isa<arith::MulIOp>(op)) {
        if (!a.scalar() && !b.scalar()) return reject(&op, "non-affine multiplication");
        if (!b.scalar()) std::swap(a,b);
        // No host overflow: every intermediate must also fit signed i32.
        auto scale = [&](int64_t x) { return x*b.constant; };
        out.address = {scale(a.program), scale(a.lane), scale(a.constant)};
      } else out.address = {a.program+b.program, a.lane+b.lane, a.constant+b.constant};
    } else if (auto cmp = dyn_cast<arith::CmpIOp>(op)) {
      if (cmp.getPredicate() != arith::CmpIPredicate::slt ||
          inputs[0].kind != Symbolic::Index || inputs[1].kind != Symbolic::Index ||
          !(inputs[0].address == canonical) || !inputs[1].address.scalar() ||
          inputs[1].address.constant != c.n)
        return reject(&op, "requires exact mask (program_id*block+lane) < N");
      out.kind = Symbolic::Mask;
    } else if (isa<ttir::AddPtrOp>(op)) {
      if (inputs[0].kind != Symbolic::Pointer || inputs[1].kind != Symbolic::Index)
        return reject(&op, "requires pointer plus affine index");
      out = inputs[0];
      auto b = inputs[1].address;
      out.address = {out.address.program+b.program, out.address.lane+b.lane, out.address.constant+b.constant};
    } else if (auto load = dyn_cast<ttir::LoadOp>(op)) {
      if (!op.getAttrs().empty()) return reject(&op, "load modifiers are not supported");
      if (inputs[0].kind != Symbolic::Pointer || inputs[0].argument == 2 ||
          !(inputs[0].address == canonical) || inputs[1].kind != Symbolic::Mask ||
          inputs[2].kind != Symbolic::Float || load.getResult().getType() != vec)
        return reject(&op, "load must read X/Y at the exact flat index with the canonical mask");
      out = {Symbolic::Tensor, {}, inputs[0].argument, load.getMask()};
      result.loads.insert({load.getResult(), inputs[0].argument});
      ++loads;
    } else if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp>(op)) {
      auto fastmath = cast<arith::ArithFastMathInterface>(op).getFastMathFlagsAttr().getValue();
      if (inputs[0].kind != Symbolic::Tensor || inputs[1].kind != Symbolic::Tensor ||
          inputs[0].argument < 0 || inputs[1].argument < 0 ||
          inputs[0].argument == inputs[1].argument ||
          inputs[0].mask != inputs[1].mask || op.getResult(0).getType() != vec ||
          fastmath != arith::FastMathFlags::none)
        return reject(&op, "binary op requires two distinct input loads with identical masks and no fast-math");
      StringRef target = isa<arith::AddFOp>(op) ? "top.Add" : isa<arith::SubFOp>(op) ? "top.Sub" : "top.Mul";
      result.computations.push_back({target, op.getResult(0), {op.getOperand(0), op.getOperand(1)}});
      out = {Symbolic::Tensor, {}, -1, inputs[0].mask};
      ++binaries;
    } else if (isa<arith::MaximumFOp, arith::MaxNumFOp>(op)) {
      if (!c.finite) return reject(&op, "ReLU requires an explicit finite-values contract; NaN semantics are not supported");
      unsigned tensorIndex = inputs[0].kind == Symbolic::Tensor ? 0 : 1;
      auto tensor = inputs[tensorIndex], zero = inputs[1-tensorIndex];
      auto fastmath = cast<arith::ArithFastMathInterface>(op).getFastMathFlagsAttr().getValue();
      if (tensor.kind != Symbolic::Tensor || zero.kind != Symbolic::Float || !zero.isZero ||
          op.getResult(0).getType() != vec || fastmath != arith::FastMathFlags::none)
        return reject(&op, "ReLU requires maximum(tensor, zero) with no fast-math");
      if (tensor.argument < 0 && (result.computations.size() != 1 ||
          result.computations.back().target != "top.Add" ||
          result.computations.back().result != op.getOperand(tensorIndex)))
        return reject(&op, "only standalone ReLU or Add followed by ReLU is supported");
      result.computations.push_back({"top.Relu", op.getResult(0), {op.getOperand(tensorIndex)}});
      out = {Symbolic::Tensor, {}, -1, tensor.mask};
      ++relus;
    } else if (auto store = dyn_cast<ttir::StoreOp>(op)) {
      if (!op.getAttrs().empty()) return reject(&op, "store modifiers are not supported");
      if (inputs[0].kind != Symbolic::Pointer || inputs[0].argument != 2 ||
          !(inputs[0].address == canonical) || inputs[1].kind != Symbolic::Tensor ||
          inputs[1].argument != -1 || inputs[2].kind != Symbolic::Mask ||
          inputs[1].mask != store.getMask())
        return reject(&op, "store must write the computed result to Z with matching flat index/mask");
      result.output = store.getValue();
      ++stores;
    } else return reject(&op, "unsupported operation");
    if (out.kind == Symbolic::Index) {
      auto a = out.address;
      for (int64_t coefficient : {a.program, a.lane, a.constant})
        if (coefficient < std::numeric_limits<int32_t>::min() || coefficient > std::numeric_limits<int32_t>::max())
          return reject(&op, "affine coefficient exceeds the supported i32 range");
      // Affine extrema on the whole launch rectangle: no lane sampling.
      int64_t lo = a.constant + std::min<int64_t>(0,a.program*(c.grid-1)) + std::min<int64_t>(0,a.lane*(c.block-1));
      int64_t hi = a.constant + std::max<int64_t>(0,a.program*(c.grid-1)) + std::max<int64_t>(0,a.lane*(c.block-1));
      if (lo < std::numeric_limits<int32_t>::min() || hi > std::numeric_limits<int32_t>::max())
        return reject(&op, "index arithmetic can overflow signed i32");
    }
    if (op.getNumResults()) {
      if (auto tensor = dyn_cast<RankedTensorType>(op.getResult(0).getType());
          tensor && (tensor.getRank() != 1 || tensor.getShape()[0] != c.block))
        return reject(&op, "requires a single block-sized lane axis");
      values.insert({op.getResult(0), out});
    }
  }
  if (stores != 1 || binaries > 1 || relus > 1 || binaries+relus < 1 ||
      loads != (binaries ? 2 : 1) || result.computations.back().result != result.output)
    return reject(fn, "requires one pointwise result: Add/Sub/Mul, ReLU, or Add followed by ReLU");
  if (binaries && relus && (result.computations.front().target != "top.Add" ||
      result.computations.back().target != "top.Relu" ||
      result.computations.back().operands.front() != result.computations.front().result))
    return reject(fn, "only a connected Add followed by ReLU is supported");
  return success();
}

struct ConvertPointwise : OpRewritePattern<ttir::FuncOp> {
  ConvertPointwise(MLIRContext *c, Contract contract) : OpRewritePattern(c), contract(contract) {}
  LogicalResult matchAndRewrite(ttir::FuncOp fn, PatternRewriter &rewriter) const override {
    Analysis analysis;
    if (failed(analyze(fn, contract, analysis))) return failure();
    auto type = RankedTensorType::get(contract.logicalShape, rewriter.getF32Type());
    auto functionType = rewriter.getFunctionType({type,type}, {type});
    auto function = rewriter.create<func::FuncOp>(fn.getLoc(), "main", functionType);
    Block *entry = function.addEntryBlock();
    rewriter.setInsertionPointToStart(entry);
    SmallVector<Value> inputs;
    for (auto [i, arg] : llvm::enumerate(entry->getArguments())) {
      OperationState state(NameLoc::get(rewriter.getStringAttr(i == 0 ? "X" : "Y")), top::InputOp::getOperationName());
      state.addOperands(arg); state.addTypes(type);
      state.addAttribute("do_preprocess", rewriter.getBoolAttr(false));
      inputs.push_back(rewriter.create(state)->getResult(0));
    }
    llvm::DenseMap<Value, Value> tensors;
    for (auto [value, argument] : analysis.loads) tensors.insert({value, inputs[argument]});
    for (const auto &computation : analysis.computations) {
      bool last = computation.result == analysis.output;
      StringRef name = last ? "result" : "binary";
      OperationState state(NameLoc::get(rewriter.getStringAttr(name)), computation.target);
      for (Value value : computation.operands) state.addOperands(tensors.lookup(value));
      state.addTypes(type);
      if (computation.target != "top.Relu") {
        state.addAttribute("do_relu", rewriter.getBoolAttr(false));
        state.addAttribute("is_scalar", rewriter.getBoolAttr(false));
      }
      if (computation.target == "top.Sub") state.addAttribute("is_reverse", rewriter.getBoolAttr(false));
      state.addAttribute("relu_limit", rewriter.getF64FloatAttr(-1.));
      tensors.insert({computation.result, rewriter.create(state)->getResult(0)});
    }
    rewriter.create<func::ReturnOp>(fn.getLoc(), tensors.lookup(analysis.output));
    rewriter.eraseOp(fn);
    return success();
  }
  Contract contract;
};

struct TTIRToTopPass : PassWrapper<TTIRToTopPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TTIRToTopPass)
  TTIRToTopPass() = default;
  TTIRToTopPass(const TTIRToTopPass &p) : PassWrapper(p) {}
  StringRef getArgument() const override { return "convert-ttir-to-top"; }
  StringRef getDescription() const override { return "Recover supported flat TTIR pointwise computations as TPU-MLIR Top"; }
  void getDependentDialects(DialectRegistry &r) const override { r.insert<top::TopDialect, func::FuncDialect>(); }
  Option<int64_t> n{*this,"num-elements",llvm::cl::desc("Static logical element count"),llvm::cl::init(0)};
  Option<int64_t> grid{*this,"grid",llvm::cl::desc("Number of programs on axis 0"),llvm::cl::init(0)};
  Option<int64_t> block{*this,"block",llvm::cl::desc("Lanes per program"),llvm::cl::init(0)};
  Option<bool> disjoint{*this,"disjoint-io",llvm::cl::desc("Caller guarantees distinct X/Y/Z storage"),llvm::cl::init(false)};
  Option<bool> finite{*this,"finite-values",llvm::cl::desc("Caller guarantees finite values for ReLU; no NaN equivalence is claimed"),llvm::cl::init(false)};
  ListOption<int64_t> logicalShape{*this,"logical-shape",llvm::cl::desc("Contiguous rank4 logical shape; defaults to 1,1,1,N")};
  void runOnOperation() override {
    auto module = getOperation();
    if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
        !isa<ttir::FuncOp>(module.getBody()->front())) {
      module.emitError("requires exactly one TTIR function"); return signalPassFailure();
    }
    auto fn = cast<ttir::FuncOp>(module.getBody()->front());
    Analysis analysis;
    Contract contract{n,grid,block,disjoint,finite,{}};
    if(logicalShape.empty()) contract.logicalShape={1,1,1,n};
    else contract.logicalShape.assign(logicalShape.begin(),logicalShape.end());
    // Analyze before rewriting: failure must not leave a partially converted graph.
    if (failed(analyze(fn, contract, analysis))) return signalPassFailure();
    RewritePatternSet patterns(&getContext());
    patterns.add<ConvertPointwise>(&getContext(), contract);
    if (failed(applyPatternsGreedily(module, std::move(patterns)))) return signalPassFailure();
    if (!module.getOps<ttir::FuncOp>().empty()) {
      module.emitError("TTIR function was not converted"); return signalPassFailure();
    }
    Builder b(&getContext());
    module.setSymName("kernel");
    for (auto [name,value] : {std::pair{"module.chip","ALL"}, {"module.platform","TPULANG"},
          {"module.state","TOP_F32"}, {"module.top_run_mode","STATIC"}, {"module.weight_file","weights.npz"}})
      module->setAttr(name,b.getStringAttr(value));
  }
};
}
void registerConversionPasses() { PassRegistration<TTIRToTopPass>(); }
}
