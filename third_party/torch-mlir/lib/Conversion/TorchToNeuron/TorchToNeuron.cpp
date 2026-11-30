//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Conversion/TorchToNeuron/TorchToNeuron.h"

#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "torch-mlir/Conversion/Passes.h"
#include "torch-mlir/Conversion/TorchToStablehlo/StablehloLegalizeUtils.h"
#include "torch-mlir/Conversion/Utils/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchDialect.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionDialect.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h"
#include "torch-mlir/Dialect/TorchConversion/Transforms/BackendTypeConversion.h"
#include <limits>
#include <regex>

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;
namespace mlir::torch {

#define GEN_PASS_DEF_CONVERTTORCHTONEURON
#include "torch-mlir/Conversion/Passes.h.inc"

namespace {

// Returns true if `t` is one of the FP8 element types supported by the MX
// custom ops (E5M2 or E4M3FN). The E8M0FNU type is used only for MX scale
// factors and is intentionally excluded here.
static bool isSupportedFp8(Type t) {
  return isa<Float8E5M2Type, Float8E4M3FNType>(t);
}

// Maps the backend_config `dtype` string to the corresponding FP8 MLIR type.
// Returns a null `Type` for unrecognized values so callers can error out.
static Type fp8TypeFromStr(StringRef s, MLIRContext *ctx) {
  if (s == "float8_e5m2")
    return Float8E5M2Type::get(ctx);
  if (s == "float8_e4m3fn")
    return Float8E4M3FNType::get(ctx);
  return {};
}

class ConvertNeuronOperatorOp : public OpConversionPattern<Torch::OperatorOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  using OpAdaptor = typename Torch::OperatorOp::Adaptor;

private:
  // Counter for generating unique channel IDs for collective operations.
  // Channel ID > 0 combined with use_global_device_ids enables flattenedIds
  // mode in StableHLO, which interprets replica group entries as global device
  // IDs rather than replica IDs. This is required for sub-group collectives
  // (e.g., TP groups) where global ranks like [40, 41, 42, 43] are used.
  mutable int64_t nextChannelId = 1;

  // Helper to create a channel handle for collective operations that use
  // global device IDs in replica groups.
  stablehlo::ChannelHandleAttr
  createChannelHandle(ConversionPatternRewriter &rewriter) const {
    return stablehlo::ChannelHandleAttr::get(rewriter.getContext(),
                                             nextChannelId++,
                                             /*type=*/1);
  }

  // A lowering of a collective that takes a group name, and the number of
  // operands of that collective. The dispatcher checks the number of operands
  // and the group, and passes the replica groups to the lowering.
  using GroupedLowering = LogicalResult (ConvertNeuronOperatorOp::*)(
      Torch::OperatorOp, OpAdaptor, ConversionPatternRewriter &,
      DenseIntElementsAttr) const;
  struct GroupedCollective {
    GroupedLowering lowering;
    size_t numOperands;
  };

  // Helper to create replica groups for collective operations.
  // Returns a null attribute and emits an error if the group has none.
  DenseIntElementsAttr
  createReplicaGroups(ConversionPatternRewriter &rewriter, Operation *op,
                      Value group) const {
    SmallVector<SmallVector<int64_t>> replicaIds;

    if (auto constOp = group.getDefiningOp<Torch::ConstantStrOp>()) {
      std::string groupStr = constOp.getValue().str();
      std::regex row_regex(R"(\[([\d,\s]+)\])");
      std::regex num_regex(R"(\d+)");

      auto rows_begin =
          std::sregex_iterator(groupStr.begin(), groupStr.end(), row_regex);
      auto rows_end = std::sregex_iterator();

      for (auto i = rows_begin; i != rows_end; ++i) {
        std::string row_str = (*i)[1].str();
        SmallVector<int64_t> row;

        auto nums_begin =
            std::sregex_iterator(row_str.begin(), row_str.end(), num_regex);
        auto nums_end = std::sregex_iterator();

        for (auto j = nums_begin; j != nums_end; ++j) {
          row.push_back(std::stoi(j->str()));
        }
        if (!row.empty()) {
          replicaIds.push_back(row);
        }
      }
    }

    // A world-size group gives wrong results for a subgroup. Fail instead.
    if (replicaIds.empty()) {
      op->emitError("Collective has no replica groups. Pass a group string "
                    "such as [[0,1]].");
      return {};
    }

    int64_t groupSize = replicaIds[0].size();
    for (const auto &row : replicaIds) {
      if (static_cast<int64_t>(row.size()) != groupSize) {
        op->emitError("Collective replica groups must all have the same size.");
        return {};
      }
    }

    SmallVector<int64_t> flatIds;
    for (const auto &group : replicaIds) {
      for (int64_t id : group) {
        flatIds.push_back(id);
      }
    }

    auto attr = DenseIntElementsAttr::get(
        RankedTensorType::get(
            {static_cast<int64_t>(replicaIds.size()), groupSize},
            rewriter.getI64Type()),
        flatIds);
    return attr;
  }

  // Helper to create reduction computation block
  template <typename OpType>
  LogicalResult createReductionComputation(OpType &op,
                                           const std::string &reduceOp,
                                           RankedTensorType inputType,
                                           ConversionPatternRewriter &rewriter,
                                           Location loc) const {
    Block *block = rewriter.createBlock(&op.getComputation());
    auto scalarType = RankedTensorType::get({}, inputType.getElementType());
    block->addArgument(scalarType, loc);
    block->addArgument(scalarType, loc);

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(block);
    Value result;
    if (reduceOp == "sum" || reduceOp == "avg") {
      result = stablehlo::AddOp::create(rewriter, loc, block->getArgument(0),
                                        block->getArgument(1));
    } else if (reduceOp == "product" || reduceOp == "prod") {
      result = stablehlo::MulOp::create(rewriter, loc, block->getArgument(0),
                                        block->getArgument(1));
    } else if (reduceOp == "min") {
      result = stablehlo::MinOp::create(rewriter, loc, block->getArgument(0),
                                        block->getArgument(1));
    } else if (reduceOp == "max") {
      result = stablehlo::MaxOp::create(rewriter, loc, block->getArgument(0),
                                        block->getArgument(1));
    } else {
      return failure();
    }

    stablehlo::ReturnOp::create(rewriter, loc, result);
    return success();
  }

  // Helper to handle average division
  Value handleAverageReduction(Value result, const std::string &reduceOp,
                               int64_t groupSize, RankedTensorType outType,
                               ConversionPatternRewriter &rewriter,
                               Location loc) const {
    if (reduceOp == "avg" && groupSize > 1) {
      auto elementType = outType.getElementType();
      Attribute divisorAttr;
      if (isa<mlir::FloatType>(elementType)) {
        divisorAttr =
            rewriter.getFloatAttr(elementType, static_cast<double>(groupSize));
      } else {
        divisorAttr = rewriter.getIntegerAttr(elementType, groupSize);
      }
      Value divisor = stablehlo::ConstantOp::create(
          rewriter, loc, DenseElementsAttr::get(outType, divisorAttr));
      return stablehlo::DivOp::create(rewriter, loc, result, divisor);
    }
    return result;
  }

  // Helper to create output operand aliases
  LogicalResult
  createOutputOperandAliases(ArrayAttr outputAliasing, bool isMultiResult,
                             ConversionPatternRewriter &rewriter,
                             Torch::OperatorOp op,
                             ArrayAttr &outputOperandAliases) const {
    if (!outputAliasing) {
      outputOperandAliases = nullptr;
      return success();
    }

    SmallVector<Attribute> aliases;
    for (auto aliasAttr : outputAliasing) {
      auto tupleAttr = dyn_cast<ArrayAttr>(aliasAttr);
      if (!tupleAttr || tupleAttr.size() != 2) {
        return op->emitError("output_operand_aliases tuple must have exactly 2 "
                             "elements [operandIndex, outputIndex]");
      }

      auto operandIndexAttr = dyn_cast<IntegerAttr>(tupleAttr[0]);
      if (!operandIndexAttr) {
        return op->emitError(
            "output_operand_aliases tuple elements must be integers");
      }

      int64_t operandIndex = operandIndexAttr.getInt();

      if (isMultiResult) {
        auto outputIndexAttr = dyn_cast<IntegerAttr>(tupleAttr[1]);
        if (!outputIndexAttr) {
          return op->emitError(
              "output_operand_aliases tuple elements must be integers");
        }
        int64_t outputIndex = outputIndexAttr.getInt();

        auto alias = stablehlo::OutputOperandAliasAttr::get(
            rewriter.getContext(), rewriter.getDenseI64ArrayAttr({outputIndex}),
            operandIndex, rewriter.getDenseI64ArrayAttr({}));
        aliases.push_back(alias);
      } else {
        auto alias = stablehlo::OutputOperandAliasAttr::get(
            rewriter.getContext(), rewriter.getDenseI64ArrayAttr({}),
            operandIndex, rewriter.getDenseI64ArrayAttr({}));
        aliases.push_back(alias);
      }
    }
    outputOperandAliases = rewriter.getArrayAttr(aliases);
    return success();
  }

public:
  LogicalResult
  matchAndRewrite(Torch::OperatorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    std::string opName = op.getName().str();

    // Collectives that take a group name. The group name is the last operand of
    // each of them. Check the group here, once, so that a lowering cannot skip
    // the check. Add every new grouped collective to this table.
    static const llvm::StringMap<GroupedCollective> groupedCollectives = {
        {"torch._c10d_functional.all_reduce",
         {&ConvertNeuronOperatorOp::transformAllReduce, 3}},
        {"torch._c10d_functional.all_reduce_coalesced",
         {&ConvertNeuronOperatorOp::transformAllReduceCoalesced, 3}},
        {"torch._c10d_functional.all_gather_into_tensor",
         {&ConvertNeuronOperatorOp::transformAllGather, 3}},
        {"torch._c10d_functional.all_gather_into_tensor_coalesced",
         {&ConvertNeuronOperatorOp::transformAllGatherCoalesced, 3}},
        {"torch._c10d_functional.reduce_scatter_tensor",
         {&ConvertNeuronOperatorOp::transformReduceScatter, 4}},
        {"torch._c10d_functional.reduce_scatter_tensor_coalesced",
         {&ConvertNeuronOperatorOp::transformReduceScatterCoalesced, 4}},
        {"torch._c10d_functional.all_to_all_single",
         {&ConvertNeuronOperatorOp::transformAllToAllSingle, 4}},
        {"torch._c10d_functional.broadcast",
         {&ConvertNeuronOperatorOp::transformCollectiveBroadcast, 3}},
        {"torch._dtensor.shard_dim_alltoall",
         {&ConvertNeuronOperatorOp::transformShardDimAllToAll, 4}},
    };
    auto collective = groupedCollectives.find(opName);
    if (collective != groupedCollectives.end()) {
      ValueRange operands = adaptor.getOperands();
      size_t numOperands = collective->second.numOperands;
      if (operands.size() != numOperands)
        return rewriter.notifyMatchFailure(
            op, "expected " + std::to_string(numOperands) + " operands");
      auto replicaGroupsAttr =
          createReplicaGroups(rewriter, op, operands.back());
      if (!replicaGroupsAttr)
        return failure();
      return (this->*collective->second.lowering)(op, adaptor, rewriter,
                                                  replicaGroupsAttr);
    }

    if (opName == "stablehlo.custom_call") {
      return CustomCallConversion(op, adaptor, rewriter);
    } else if (opName == "torch.neuron.rand") {
      return transformNeuronRand(op, adaptor, rewriter);
    } else if (opName == "torch._c10d_functional.wait_tensor" ||
               opName == "torch._c10d_functional.wait_tensors") {
      return transformWaitTensor(op, adaptor, rewriter);
    } else if (opName == "torch.neuron.fused_quantize_mx_scaled_mm") {
      return transformFusedQuantizeMxScaledMm(op, adaptor, rewriter);
    } else if (opName == "torch.neuron._scaled_mm") {
      return transformScaledMm(op, adaptor, rewriter);
    } else if (opName == "torch.neuron.mxfp8_scaled_mm") {
      return transformMxfp8ScaledMm(op, adaptor, rewriter);
    } else if (opName == "torch.aten._fused_rms_norm") {
      return transformFusedRmsNorm(op, adaptor, rewriter);
    }

    return failure();
  }
  LogicalResult
  CustomCallConversion(Torch::OperatorOp op, OpAdaptor adaptor,
                       ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    const TypeConverter *typeConverter = getTypeConverter();
    auto callTargetName = op->getAttrOfType<StringAttr>("call_target_name");
    auto backendConfig = op->getAttrOfType<StringAttr>("backend_config");
    ArrayAttr outputAliasing =
        op->getAttrOfType<ArrayAttr>("operand_output_aliases");

    if (!callTargetName)
      return op->emitError(
          "stablehlo.custom_call must have a call_target_name attribute");
    if (!backendConfig)
      backendConfig = rewriter.getStringAttr("");

    auto callTarget = callTargetName.str();

    // Check if the op is marked as having side effects (e.g. RNG kernels)
    bool hasSideEffect = false;
    if (auto sideEffectAttr = op->getAttrOfType<BoolAttr>("has_side_effect"))
      hasSideEffect = sideEffectAttr.getValue();

    SmallVector<Value> operands;
    SmallVector<Value> newOperands;

    for (unsigned int i = 0; i < op->getNumOperands(); i++) {
      operands.push_back(adaptor.getOperands()[i]);
    }
    for (Value input : operands) {
      RankedTensorType inputType = cast<RankedTensorType>(input.getType());
      if (inputType) {
        Type inElemTy = inputType.getElementType();
        Value newOperand =
            hlo::promoteType(rewriter, op.getLoc(), input, inElemTy);
        newOperands.push_back(newOperand);
      } else {
        //  Non-tensor arguments had already been included to the kernel while
        //  tracing
        // the backend_config. Hence, the kernel only takes tensor arguments.
        continue;
      }
    }
    // Create output operand aliases if needed
    ArrayAttr outputOperandAliases = nullptr;

    if (op->getNumResults() == 1) {
      auto resultTy = cast<TensorType>(
          typeConverter->convertType(op->getResult(0).getType()));
      if (failed(createOutputOperandAliases(outputAliasing, false, rewriter, op,
                                            outputOperandAliases))) {
        return failure();
      }
      auto newop = stablehlo::CustomCallOp::create(
          rewriter, loc, resultTy, newOperands, callTargetName, hasSideEffect,
          backendConfig, stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
          nullptr,             // called_computations
          nullptr,             // operand_layouts
          nullptr,             // result_layouts
          outputOperandAliases // use the created aliases
      );

      rewriter.replaceOp(op, newop);
      return success();
    } else if (op->getNumResults() > 1) {
      // Handle multi-result ops
      SmallVector<Type> resultTypes;
      for (auto result : op->getResults()) {
        auto convertedType = typeConverter->convertType(result.getType());
        if (!convertedType) {
          return op->emitError("Failed to convert result type for multi-result "
                               "stablehlo.custom_call");
        }
        resultTypes.push_back(cast<TensorType>(convertedType));
      }
      if (failed(createOutputOperandAliases(outputAliasing, true, rewriter, op,
                                            outputOperandAliases))) {
        return failure();
      }
      auto newop = stablehlo::CustomCallOp::create(
          rewriter, loc,
          resultTypes, // SmallVector<Type> -> TypeRange (implicit conversion)
          newOperands, callTargetName,
          hasSideEffect, // has_side_effect
          backendConfig, stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
          nullptr,             // called_computations
          nullptr,             // operand_layouts
          nullptr,             // result_layouts
          outputOperandAliases // output_operand_aliases
      );
      rewriter.replaceOp(op, newop);
      return success();
    } else {
      // TODO: is there a case where we need non-returning custom_call??
      return op->emitError("stablehlo.custom_call must return a value");
    }

    return failure();
  }

  // torch.aten._fused_rms_norm(input, normalized_shape, weight, eps)
  //   -> (output, rstd)
  // Map the forward to stablehlo.custom_call @AwsNeuronRmsNorm(input, weight,
  // eps_f32) {backend_config="<reduce_dim>"}. The op has a 2nd result (rstd)
  // consumed only by the (decomposed) backward: it is dead in inference (DCE'd),
  // and recomputed as rsqrt(mean(x^2)+eps) when used so the decomposed backward
  // gets a correct value in training.
  LogicalResult transformFusedRmsNorm(Torch::OperatorOp op, OpAdaptor adaptor,
                                      ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    ValueRange operands = adaptor.getOperands();

    Value input = operands[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "input must be a ranked tensor");
    int64_t reduceDim = inputType.getRank() - 1; // RMSNorm normalizes last dim

    SmallVector<Value> normShape;
    if (!getListConstructElements(op.getOperand(1), normShape))
      return rewriter.notifyMatchFailure(
          op, "normalized_shape must come from a PrimListConstructOp");
    if (normShape.size() != 1)
      return rewriter.notifyMatchFailure(
          op, "only single-trailing-dim RMSNorm (normalized_shape of length 1) "
              "is supported");
    // When the last dim is static, defensively confirm normalized_shape matches
    // it; PyTorch guarantees this for a well-formed graph.
    int64_t normDim0;
    if (!inputType.isDynamicDim(reduceDim) &&
        matchPattern(normShape[0], Torch::m_TorchConstantInt(&normDim0)) &&
        normDim0 != inputType.getDimSize(reduceDim))
      return rewriter.notifyMatchFailure(
          op, "normalized_shape does not match the last input dim");

    if (isa<Torch::NoneType>(operands[2].getType()))
      return rewriter.notifyMatchFailure(op, "weight must be present");
    Value weight = operands[2];

    auto epsC = op.getOperand(3).getDefiningOp<Torch::ConstantFloatOp>();
    if (!epsC)
      return rewriter.notifyMatchFailure(op, "eps must be a constant float");
    double epsVal = epsC.getValue().convertToDouble();

    Type outType = getTypeConverter()->convertType(op.getResult(0).getType());
    if (!outType)
      return rewriter.notifyMatchFailure(op, "failed to convert output type");

    auto f32 = rewriter.getF32Type();
    auto scalarF32 = RankedTensorType::get({}, f32);

    // eps as an f32 scalar constant operand (AwsNeuronRmsNorm's 3rd operand).
    Value epsConst = stablehlo::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(scalarF32,
                               rewriter.getF32FloatAttr(static_cast<float>(epsVal))));

    auto callTargetName = rewriter.getStringAttr("AwsNeuronRmsNorm");
    auto backendConfig = rewriter.getStringAttr(std::to_string(reduceDim));
    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, loc, outType, ValueRange{input, weight, epsConst}, callTargetName,
        /*has_side_effect=*/false, backendConfig,
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        /*called_computations=*/nullptr, /*operand_layouts=*/nullptr,
        /*result_layouts=*/nullptr, /*output_operand_aliases=*/nullptr);
    Value output = customCall.getResult(0);

    // rstd (result 1) = rsqrt(mean(x^2)+eps), consumed by the decomposed backward.
    // Always compute it so training gradients are always correct; when unused
    // (inference) the whole chain is dead-code-eliminated, so there is no cost.
    Type rstdType = getTypeConverter()->convertType(op.getResult(1).getType());
    Value rstd;
    {
      int64_t reduceSize = inputType.getDimSize(reduceDim);
      // rstd = rsqrt(mean(x^2) + eps), reduced over the last dim (keepdim).
      Value xf =
          stablehlo::ConvertOp::create(rewriter, loc, inputType.clone(f32), input);
      Value sq = stablehlo::MulOp::create(rewriter, loc, xf, xf);
      Value zero = stablehlo::ConstantOp::create(rewriter, loc,
                                                 rewriter.getZeroAttr(scalarF32));
      SmallVector<int64_t> reducedShape(inputType.getShape().begin(),
                                        inputType.getShape().end());
      reducedShape.pop_back();
      auto reducedType = RankedTensorType::get(reducedShape, f32);
      auto reduceOp = stablehlo::ReduceOp::create(
          rewriter, loc, reducedType, sq, zero,
          rewriter.getDenseI64ArrayAttr({reduceDim}));
      Block &block = reduceOp.getBody().emplaceBlock();
      block.addArguments({scalarF32, scalarF32}, {loc, loc});
      {
        OpBuilder::InsertionGuard g(rewriter);
        rewriter.setInsertionPointToStart(&block);
        Value s = stablehlo::AddOp::create(rewriter, loc, block.getArgument(0),
                                           block.getArgument(1));
        stablehlo::ReturnOp::create(rewriter, loc, s);
      }
      Value sumSq =
          stablehlo::ReshapeOp::create(rewriter, loc, rstdType, reduceOp.getResult(0));
      auto rstdShaped = cast<ShapedType>(rstdType);
      Value nConst = stablehlo::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(
              rstdShaped, rewriter.getF32FloatAttr(static_cast<float>(reduceSize))));
      Value mean = stablehlo::DivOp::create(rewriter, loc, sumSq, nConst);
      Value epsB = stablehlo::ConstantOp::create(
          rewriter, loc,
          DenseElementsAttr::get(
              rstdShaped, rewriter.getF32FloatAttr(static_cast<float>(epsVal))));
      Value denom = stablehlo::AddOp::create(rewriter, loc, mean, epsB);
      rstd = stablehlo::RsqrtOp::create(rewriter, loc, denom);
    }

    rewriter.replaceOp(op, {output, rstd});
    return success();
  }

  LogicalResult
  transformAllReduce(Torch::OperatorOp op, OpAdaptor adaptor,
                     ConversionPatternRewriter &rewriter,
                     DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value input = operands[0];
    Value reduceOpValue = operands[1];

    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");

    // Extract reduce operation (sum is default)
    std::string reduceOp = "";
    if (auto constOp = reduceOpValue.getDefiningOp<Torch::ConstantStrOp>()) {
      reduceOp = constOp.getValue().str();
    }

    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(0)));

    auto allReduceOp = stablehlo::AllReduceOp::create(
        rewriter, op.getLoc(), outType, input, replicaGroupsAttr,
        createChannelHandle(rewriter),
        /*use_global_device_ids=*/rewriter.getUnitAttr());

    if (failed(createReductionComputation(allReduceOp, reduceOp, inputType,
                                          rewriter, op.getLoc()))) {
      return rewriter.notifyMatchFailure(
          op, "reduce op must be one of the following: sum, avg, product/prod, "
              "min, or max");
    }

    rewriter.setInsertionPointAfter(allReduceOp);
    Value finalResult = allReduceOp.getResult(0);

    int64_t groupSize = replicaGroupsAttr.getType().getShape()[1];
    finalResult = handleAverageReduction(finalResult, reduceOp, groupSize,
                                         outType, rewriter, op.getLoc());

    rewriter.replaceOp(op, finalResult);
    return success();
  }

  LogicalResult transformNeuronRand(Torch::OperatorOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(0)));

    // Extract seed from operands
    ValueRange operands = adaptor.getOperands();
    if (operands.size() < 2)
      return rewriter.notifyMatchFailure(op, "expected at least 2 operands");

    Value seed = operands[1];

    // Create initial state tensor [seed, 0] for rng_bit_generator
    auto ui64Type = rewriter.getIntegerType(64, /*isSigned=*/false);
    auto stateType = RankedTensorType::get({2}, ui64Type);

    // Convert seed to u64 and reshape to [1]
    auto scalarType = RankedTensorType::get({}, ui64Type);
    auto seedU64 =
        stablehlo::ConvertOp::create(rewriter, loc, scalarType, seed);
    auto seedReshaped = stablehlo::ReshapeOp::create(
        rewriter, loc, RankedTensorType::get({1}, ui64Type), seedU64);

    // Create zero and reshape to [1]
    auto zero = stablehlo::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(scalarType,
                               rewriter.getIntegerAttr(ui64Type, 0)));
    auto zeroReshaped = stablehlo::ReshapeOp::create(
        rewriter, loc, RankedTensorType::get({1}, ui64Type), zero);

    // Concatenate to create [seed, 0]
    auto initialState = stablehlo::ConcatenateOp::create(
        rewriter, loc, ValueRange{seedReshaped, zeroReshaped}, 0);

    auto rngAlgorithm = stablehlo::RngAlgorithmAttr::get(
        rewriter.getContext(), stablehlo::RngAlgorithm::DEFAULT);

    // Generate u32 random bits
    auto ui32Type = rewriter.getIntegerType(32, /*isSigned=*/false);
    auto ui32OutputType = RankedTensorType::get(outType.getShape(), ui32Type);
    auto rngOp = stablehlo::RngBitGeneratorOp::create(
        rewriter, loc, stateType, ui32OutputType, rngAlgorithm, initialState);

    Value randomBits = rngOp.getOutput();

    // Shift right by 9 bits to get [0, 2^23)
    auto shift9 = stablehlo::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(ui32OutputType,
                               rewriter.getIntegerAttr(ui32Type, 9)));
    auto shifted = stablehlo::ShiftRightLogicalOp::create(rewriter, loc,
                                                          randomBits, shift9);

    // Convert to f32
    auto f32Type =
        RankedTensorType::get(outType.getShape(), rewriter.getF32Type());
    auto asFloat =
        stablehlo::ConvertOp::create(rewriter, loc, f32Type, shifted);

    // Multiply by 1.1920929e-07 (1.0 / 2^23) to get [0, 1)
    auto scale = stablehlo::ConstantOp::create(
        rewriter, loc,
        DenseElementsAttr::get(f32Type,
                               rewriter.getF32FloatAttr(1.1920929e-07f)));
    Value result = stablehlo::MulOp::create(rewriter, loc, asFloat, scale);

    // Convert to target type if not f32
    if (outType.getElementType() != rewriter.getF32Type()) {
      result = stablehlo::ConvertOp::create(rewriter, loc, outType, result);
    }

    rewriter.replaceOp(op, result);
    return success();
  }

  LogicalResult
  transformAllReduceCoalesced(Torch::OperatorOp op, OpAdaptor adaptor,
                              ConversionPatternRewriter &rewriter,
                              DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value inputList = operands[0];
    Value reduceOpValue = operands[1];

    SmallVector<Value> inputs;
    if (!getListConstructElements(inputList, inputs)) {
      return rewriter.notifyMatchFailure(
          op, "input should comes from a PrimListConstructOp");
    }

    // Extract reduce operation
    std::string reduceOp = "";
    if (auto constOp = reduceOpValue.getDefiningOp<Torch::ConstantStrOp>()) {
      reduceOp = constOp.getValue().str();
    }

    SmallVector<Type> resultTypes;
    SmallVector<Value> convertedInputs;
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto convertedType = getTypeConverter()->convertType(inputs[i].getType());
      resultTypes.push_back(cast<RankedTensorType>(convertedType));

      Value convertedInput = getTypeConverter()->materializeTargetConversion(
          rewriter, op.getLoc(), convertedType, inputs[i]);
      convertedInputs.push_back(convertedInput);
    }

    auto allReduceOp = stablehlo::AllReduceOp::create(
        rewriter, op.getLoc(), resultTypes, convertedInputs, replicaGroupsAttr,
        createChannelHandle(rewriter),
        /*use_global_device_ids=*/rewriter.getUnitAttr());

    RankedTensorType inputType = cast<RankedTensorType>(resultTypes[0]);
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");

    if (failed(createReductionComputation(allReduceOp, reduceOp, inputType,
                                          rewriter, op.getLoc()))) {
      return rewriter.notifyMatchFailure(
          op, "reduce op must be one of the following: sum, avg, product/prod, "
              "min, or max");
    }

    rewriter.setInsertionPointAfter(allReduceOp);
    SmallVector<Value> results;
    int64_t groupSize = replicaGroupsAttr.getType().getShape()[1];
    for (size_t i = 0; i < allReduceOp.getResults().size(); ++i) {
      Value result = handleAverageReduction(
          allReduceOp.getResult(i), reduceOp, groupSize,
          cast<RankedTensorType>(resultTypes[i]), rewriter, op.getLoc());
      results.push_back(result);
    }

    // Create tuple with all results
    auto tupleType = rewriter.getTupleType(resultTypes);
    Value tupleResult =
        stablehlo::TupleOp::create(rewriter, op.getLoc(), tupleType, results);

    // Replace each use with get_tuple_element
    for (auto &use : llvm::make_early_inc_range(op->getUses())) {
      Operation *user = use.getOwner();
      if (auto listUnpack = dyn_cast<Torch::PrimListUnpackOp>(user)) {
        // Replace ListUnpack results with get_tuple_element operations
        SmallVector<Value> unpackResults;
        for (size_t i = 0; i < listUnpack.getNumResults(); ++i) {
          Value element = stablehlo::GetTupleElementOp::create(
              rewriter, listUnpack.getLoc(), resultTypes[i], tupleResult, i);
          unpackResults.push_back(element);
        }
        rewriter.replaceOp(listUnpack, unpackResults);
      }
    }

    rewriter.replaceOp(op, tupleResult);
    return success();
  }

  LogicalResult
  transformAllGather(Torch::OperatorOp op, OpAdaptor adaptor,
                     ConversionPatternRewriter &rewriter,
                     DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value input = operands[0];

    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");

    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(0)));

    // all_gather_into_tensor always uses gather dimension 0
    auto gatherDimAttr = rewriter.getI64IntegerAttr(0);

    auto allGatherOp = stablehlo::AllGatherOp::create(
        rewriter, op.getLoc(), outType, ValueRange{input}, gatherDimAttr,
        replicaGroupsAttr, createChannelHandle(rewriter),
        /*use_global_device_ids=*/rewriter.getUnitAttr());

    rewriter.replaceOp(op, allGatherOp.getResult(0));
    return success();
  }

  LogicalResult
  transformAllGatherCoalesced(Torch::OperatorOp op, OpAdaptor adaptor,
                              ConversionPatternRewriter &rewriter,
                              DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value inputList = operands[0];

    SmallVector<Value> inputs;
    if (!getListConstructElements(inputList, inputs)) {
      return rewriter.notifyMatchFailure(
          op, "input should come from a PrimListConstructOp");
    }

    Value groupSizeValue = operands[1];
    if (auto castOp =
            groupSizeValue.getDefiningOp<UnrealizedConversionCastOp>()) {
      groupSizeValue = castOp.getInputs()[0];
    }

    int64_t groupSizeVal;
    if (!matchPattern(groupSizeValue,
                      Torch::m_TorchConstantInt(&groupSizeVal))) {
      return rewriter.notifyMatchFailure(
          op, "group size must be a constant integer");
    }

    SmallVector<Type> resultTypes;
    SmallVector<Value> convertedInputs;
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto convertedType = getTypeConverter()->convertType(inputs[i].getType());
      auto inputType = cast<RankedTensorType>(convertedType);

      Value convertedInput = getTypeConverter()->materializeTargetConversion(
          rewriter, op.getLoc(), convertedType, inputs[i]);
      convertedInputs.push_back(convertedInput);

      // Calculate result type with expanded gather dimension
      auto shape = inputType.getShape().vec();
      shape[0] = shape[0] * groupSizeVal;
      auto resultType =
          RankedTensorType::get(shape, inputType.getElementType());
      resultTypes.push_back(resultType);
    }

    auto gatherDimAttr = rewriter.getI64IntegerAttr(0);

    auto allGatherOp = stablehlo::AllGatherOp::create(
        rewriter, op.getLoc(), resultTypes, convertedInputs, gatherDimAttr,
        replicaGroupsAttr, createChannelHandle(rewriter),
        /*use_global_device_ids=*/rewriter.getUnitAttr());

    SmallVector<Value> results = allGatherOp.getResults();

    // Create tuple with all results
    auto tupleType = rewriter.getTupleType(resultTypes);
    Value tupleResult =
        stablehlo::TupleOp::create(rewriter, op.getLoc(), tupleType, results);

    // Replace each use with get_tuple_element
    for (auto &use : llvm::make_early_inc_range(op->getUses())) {
      Operation *user = use.getOwner();
      if (auto listUnpack = dyn_cast<Torch::PrimListUnpackOp>(user)) {
        SmallVector<Value> unpackResults;
        for (size_t i = 0; i < listUnpack.getNumResults(); ++i) {
          Value element = stablehlo::GetTupleElementOp::create(
              rewriter, listUnpack.getLoc(), resultTypes[i], tupleResult, i);
          unpackResults.push_back(element);
        }
        rewriter.replaceOp(listUnpack, unpackResults);
      }
    }

    rewriter.replaceOp(op, tupleResult);
    return success();
  }

  LogicalResult
  transformReduceScatter(Torch::OperatorOp op, OpAdaptor adaptor,
                         ConversionPatternRewriter &rewriter,
                         DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value input = operands[0];
    Value reduceOpValue = operands[1];

    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");

    std::string reduceOp = "";
    if (auto constOp = reduceOpValue.getDefiningOp<Torch::ConstantStrOp>()) {
      reduceOp = constOp.getValue().str();
    }

    auto scatterDimAttr = rewriter.getI64IntegerAttr(0);
    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(0)));

    auto reduceScatterOp = stablehlo::ReduceScatterOp::create(
        rewriter, op.getLoc(), outType, input, scatterDimAttr,
        replicaGroupsAttr, createChannelHandle(rewriter),
        /*use_global_device_ids=*/rewriter.getUnitAttr());

    if (failed(createReductionComputation(reduceScatterOp, reduceOp, inputType,
                                          rewriter, op.getLoc()))) {
      return rewriter.notifyMatchFailure(
          op, "reduce op must be one of the following: sum, avg, product/prod, "
              "min, or max");
    }

    rewriter.setInsertionPointAfter(reduceScatterOp);
    Value finalResult = reduceScatterOp.getResult();

    int64_t groupSize = replicaGroupsAttr.getType().getShape()[1];
    finalResult = handleAverageReduction(finalResult, reduceOp, groupSize,
                                         outType, rewriter, op.getLoc());

    rewriter.replaceOp(op, finalResult);
    return success();
  }

  LogicalResult
  transformReduceScatterCoalesced(
      Torch::OperatorOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter,
      DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value inputList = operands[0];
    Value reduceOpValue = operands[1];

    SmallVector<Value> inputs;
    if (!getListConstructElements(inputList, inputs)) {
      return rewriter.notifyMatchFailure(
          op, "input should come from a PrimListConstructOp");
    }

    std::string reduceOp = "";
    if (auto constOp = reduceOpValue.getDefiningOp<Torch::ConstantStrOp>()) {
      reduceOp = constOp.getValue().str();
    }

    Value groupSizeValue = operands[2];
    if (auto castOp =
            groupSizeValue.getDefiningOp<UnrealizedConversionCastOp>()) {
      groupSizeValue = castOp.getInputs()[0];
    }

    int64_t groupSizeVal;
    if (!matchPattern(groupSizeValue,
                      Torch::m_TorchConstantInt(&groupSizeVal))) {
      return rewriter.notifyMatchFailure(
          op, "group size must be a constant integer");
    }

    SmallVector<Type> resultTypes;
    SmallVector<Value> convertedInputs;
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto convertedType = getTypeConverter()->convertType(inputs[i].getType());
      auto inputType = cast<RankedTensorType>(convertedType);

      Value convertedInput = getTypeConverter()->materializeTargetConversion(
          rewriter, op.getLoc(), convertedType, inputs[i]);
      convertedInputs.push_back(convertedInput);

      // Calculate result type with reduced scatter dimension
      auto shape = inputType.getShape().vec();
      shape[0] = shape[0] / groupSizeVal;
      auto resultType =
          RankedTensorType::get(shape, inputType.getElementType());
      resultTypes.push_back(resultType);
    }

    auto scatterDimAttr = rewriter.getI64IntegerAttr(0);
    int64_t groupSize = replicaGroupsAttr.getType().getShape()[1];

    SmallVector<Value> results;
    for (size_t i = 0; i < convertedInputs.size(); ++i) {
      auto reduceScatterOp = stablehlo::ReduceScatterOp::create(
          rewriter, op.getLoc(), resultTypes[i], convertedInputs[i],
          scatterDimAttr, replicaGroupsAttr, createChannelHandle(rewriter),
          /*use_global_device_ids=*/rewriter.getUnitAttr());

      RankedTensorType inputType =
          cast<RankedTensorType>(convertedInputs[i].getType());
      if (failed(createReductionComputation(
              reduceScatterOp, reduceOp, inputType, rewriter, op.getLoc()))) {
        return rewriter.notifyMatchFailure(
            op, "reduce op must be one of the following: sum, avg, "
                "product/prod, min, or max");
      }

      rewriter.setInsertionPointAfter(reduceScatterOp);
      Value result = handleAverageReduction(
          reduceScatterOp.getResult(), reduceOp, groupSize,
          cast<RankedTensorType>(resultTypes[i]), rewriter, op.getLoc());
      results.push_back(result);
    }

    // Create tuple with all results
    auto tupleType = rewriter.getTupleType(resultTypes);
    Value tupleResult =
        stablehlo::TupleOp::create(rewriter, op.getLoc(), tupleType, results);

    // Replace each use with get_tuple_element
    for (auto &use : llvm::make_early_inc_range(op->getUses())) {
      Operation *user = use.getOwner();
      if (auto listUnpack = dyn_cast<Torch::PrimListUnpackOp>(user)) {
        SmallVector<Value> unpackResults;
        for (size_t i = 0; i < listUnpack.getNumResults(); ++i) {
          Value element = stablehlo::GetTupleElementOp::create(
              rewriter, listUnpack.getLoc(), resultTypes[i], tupleResult, i);
          unpackResults.push_back(element);
        }
        rewriter.replaceOp(listUnpack, unpackResults);
      }
    }

    rewriter.replaceOp(op, tupleResult);
    return success();
  }

  LogicalResult transformWaitTensor(Torch::OperatorOp op, OpAdaptor adaptor,
                                    ConversionPatternRewriter &rewriter) const {
    ValueRange operands = adaptor.getOperands();
    if (operands.size() != 1)
      return rewriter.notifyMatchFailure(op, "expected 1 operand");

    // Compiled collectives carry completion through dataflow. Both wait forms
    // preserve their input, whether it is a tensor or a tensor list.
    rewriter.replaceOp(op, operands[0]);
    return success();
  }

  // Lower all_to_all_single to StableHLO operations.
  //
  // PyTorch all_to_all_single(input, output_split_sizes, input_split_sizes,
  // group) semantics:
  // - input_split_sizes[i]: how much data rank i wants from the gathered tensor
  // - output_split_sizes[i]: how much data rank i contributes (unused in this
  // implementation)
  // - Each rank gathers all data, then extracts only what it needs based on
  // input_split_sizes
  //
  // Two lowering strategies:
  // 1. Uniform splits (all elements equal): Use AllToAllOp directly for
  // efficiency
  // 2. Non-uniform splits: Use AllGatherOp + slice operations to handle permute
  // gather patterns
  //    - AllGatherOp collects all tensors: [rank0_data, rank1_data, ...]
  //    - Slice operations extract portions based on input_split_sizes
  //    - Offset calculation: each rank contributes actualRankSize to gathered
  //    tensor
  //    - Example: input_splits=[0,4] means rank 0 wants 0 elements, rank 1
  //    wants 4 elements
  //      from gathered tensor layout [rank0_4_elements, rank1_4_elements]
  LogicalResult
  transformAllToAllSingle(Torch::OperatorOp op, OpAdaptor adaptor,
                          ConversionPatternRewriter &rewriter,
                          DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value input = operands[0];
    Value inputSplitSizes = operands[1];
    Value outputSplitSizes = operands[2];

    // Handle non-uniform split sizes for permute gather
    SmallVector<int64_t> outputSplits, inputSplits;
    bool hasOutputSplits = false, hasInputSplits = false;

    if (!outputSplitSizes.getDefiningOp<Torch::ConstantNoneOp>()) {
      if (auto listOp =
              outputSplitSizes.getDefiningOp<Torch::PrimListConstructOp>()) {
        for (Value elem : listOp.getElements()) {
          int64_t val;
          if (!matchPattern(elem, Torch::m_TorchConstantInt(&val))) {
            return rewriter.notifyMatchFailure(
                op, "outputSplitSizes must be constants");
          }
          outputSplits.push_back(val);
        }
        hasOutputSplits = true;
      } else {
        return rewriter.notifyMatchFailure(
            op, "outputSplitSizes must be None or list");
      }
    }

    if (!inputSplitSizes.getDefiningOp<Torch::ConstantNoneOp>()) {
      if (auto listOp =
              inputSplitSizes.getDefiningOp<Torch::PrimListConstructOp>()) {
        for (Value elem : listOp.getElements()) {
          int64_t val;
          if (!matchPattern(elem, Torch::m_TorchConstantInt(&val))) {
            return rewriter.notifyMatchFailure(
                op, "inputSplitSizes must be constants");
          }
          inputSplits.push_back(val);
        }
        hasInputSplits = true;
      } else {
        return rewriter.notifyMatchFailure(
            op, "inputSplitSizes must be None or list");
      }
    }

    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");

    int64_t groupSize = replicaGroupsAttr.getType().getShape()[1];
    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(0)));

    // all_to_all uses split dimension 0
    uint64_t splitDim = 0;
    uint64_t concatDim = 0;
    int64_t worldSize = groupSize;

    // Check if splits are uniform
    bool isUniform = true;
    if (hasOutputSplits && outputSplits.size() > 1) {
      int64_t firstVal = outputSplits[0];
      isUniform =
          std::all_of(outputSplits.begin() + 1, outputSplits.end(),
                      [firstVal](int64_t val) { return val == firstVal; });
    }
    if (hasInputSplits && inputSplits.size() > 1) {
      int64_t firstVal = inputSplits[0];
      isUniform =
          isUniform &&
          std::all_of(inputSplits.begin() + 1, inputSplits.end(),
                      [firstVal](int64_t val) { return val == firstVal; });
    }

    Value allToAllResult;
    if ((hasOutputSplits || hasInputSplits) && !isUniform) {
      // Use all_gather + slice for non-uniform splits
      auto gatheredType = RankedTensorType::get(
          {inputType.getDimSize(0) * worldSize}, inputType.getElementType());
      auto allGatherOp = stablehlo::AllGatherOp::create(
          rewriter, op.getLoc(), gatheredType, ValueRange{input},
          /*all_gather_dim=*/rewriter.getI64IntegerAttr(0), replicaGroupsAttr,
          createChannelHandle(rewriter),
          /*use_global_device_ids=*/rewriter.getUnitAttr());

      SmallVector<int64_t> inputSplitSizes =
          hasInputSplits ? inputSplits
                         : SmallVector<int64_t>(
                               worldSize, inputType.getDimSize(0) / worldSize);
      SmallVector<int64_t> outputSplitSizes =
          hasOutputSplits ? outputSplits : inputSplitSizes;

      SmallVector<Value> slices;
      int64_t offset = 0;
      int64_t actualRankSize = inputType.getDimSize(0);
      for (int64_t i = 0; i < worldSize; ++i) {
        int64_t inputSize = inputSplitSizes[i];
        if (inputSize > 0) {
          auto sliceType =
              RankedTensorType::get({inputSize}, inputType.getElementType());
          auto slice = stablehlo::SliceOp::create(
              rewriter, op.getLoc(), sliceType, allGatherOp.getResult(0),
              rewriter.getDenseI64ArrayAttr({offset}),
              rewriter.getDenseI64ArrayAttr({offset + inputSize}),
              rewriter.getDenseI64ArrayAttr({1}));
          slices.push_back(slice.getResult());
        }
        offset += actualRankSize;
      }

      if (slices.empty()) {
        // All input splits are zero - create empty slice
        auto emptyType = RankedTensorType::get({0}, inputType.getElementType());
        allToAllResult =
            stablehlo::SliceOp::create(rewriter, op.getLoc(), emptyType,
                                       allGatherOp.getResult(0),
                                       rewriter.getDenseI64ArrayAttr({0}),
                                       rewriter.getDenseI64ArrayAttr({0}),
                                       rewriter.getDenseI64ArrayAttr({1}))
                .getResult();
      } else {
        allToAllResult =
            stablehlo::ConcatenateOp::create(rewriter, op.getLoc(), slices, 0)
                .getResult();
      }
    } else {
      auto allToAllOp = stablehlo::AllToAllOp::create(
          rewriter, op.getLoc(), outType, input, splitDim, concatDim,
          /*split_count=*/worldSize, replicaGroupsAttr,
          createChannelHandle(rewriter));
      allToAllResult = allToAllOp.getResult(0);
    }

    rewriter.replaceOp(op, allToAllResult);
    return success();
  }

  // Lower _dtensor.shard_dim_alltoall.default to StableHLO AllToAllOp.
  // Args: (input_tensor, gather_dim, shard_dim, group_name)
  LogicalResult
  transformShardDimAllToAll(Torch::OperatorOp op, OpAdaptor adaptor,
                            ConversionPatternRewriter &rewriter,
                            DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value input = operands[0];
    Value gatherDimVal = operands[1];
    Value shardDimVal = operands[2];

    int64_t gatherDim, shardDim;
    if (!extractConstantInt(gatherDimVal, gatherDim))
      return rewriter.notifyMatchFailure(op, "gather_dim must be a constant");
    if (!extractConstantInt(shardDimVal, shardDim))
      return rewriter.notifyMatchFailure(op, "shard_dim must be a constant");

    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");

    int64_t groupSize = replicaGroupsAttr.getType().getShape()[1];
    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(0)));

    auto allToAllOp = stablehlo::AllToAllOp::create(
        rewriter, op.getLoc(), outType, input,
        /*split_dimension=*/static_cast<uint64_t>(shardDim),
        /*concat_dimension=*/static_cast<uint64_t>(gatherDim),
        /*split_count=*/groupSize, replicaGroupsAttr,
        createChannelHandle(rewriter));

    rewriter.replaceOp(op, allToAllOp.getResult(0));
    return success();
  }

  LogicalResult
  transformCollectiveBroadcast(Torch::OperatorOp op, OpAdaptor adaptor,
                               ConversionPatternRewriter &rewriter,
                               DenseIntElementsAttr replicaGroupsAttr) const {
    ValueRange operands = adaptor.getOperands();

    Value input = operands[0];

    auto inputType = dyn_cast<RankedTensorType>(
        getTypeConverter()->convertType(input.getType()));
    if (!inputType)
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");

    // Get output type from type converter
    auto outType =
        cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(0)));

    auto broadcastOp = stablehlo::CollectiveBroadcastOp::create(
        rewriter, op.getLoc(), outType, input, replicaGroupsAttr,
        createChannelHandle(rewriter));

    rewriter.replaceOp(op, broadcastOp.getResult());
    return success();
  }

  // Helper to extract a constant integer from a torch.operator operand,
  // unwrapping UnrealizedConversionCastOp if needed.
  static bool extractConstantInt(Value operand, int64_t &result) {
    if (auto castOp = operand.getDefiningOp<UnrealizedConversionCastOp>()) {
      operand = castOp.getInputs()[0];
    }
    return matchPattern(operand, Torch::m_TorchConstantInt(&result));
  }

  // Validate the block_scaled_dot operands: FP8 lhs [..., M, K] and rhs
  // [..., N, K], and f8E8M0FNU scales [..., M, K/32] and [..., N, K/32].
  static LogicalResult
  checkBlockScaledDotOperands(Operation *op, Value mat1, Value scaleA,
                              Value mat2, Value scaleB,
                              ConversionPatternRewriter &rewriter) {
    // The downstream Neuron backend handles any target-specific ui32
    // (FP8_x4) repacking, so this lowering stays FP8-native.
    auto mat1Type = dyn_cast<RankedTensorType>(mat1.getType());
    auto mat2Type = dyn_cast<RankedTensorType>(mat2.getType());
    if (!mat1Type || !mat2Type)
      return rewriter.notifyMatchFailure(op,
                                         "lhs and rhs must be ranked tensors");
    if (!isSupportedFp8(mat1Type.getElementType()) ||
        !isSupportedFp8(mat2Type.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "lhs and rhs element types must be FP8 (E5M2 or E4M3FN)");
    int64_t mat1Rank = mat1Type.getRank();
    int64_t mat2Rank = mat2Type.getRank();
    if (mat1Rank < 2 || mat2Rank < 2)
      return rewriter.notifyMatchFailure(
          op, "lhs and rhs must be at least 2D tensors");

    auto scaleAType = dyn_cast<RankedTensorType>(scaleA.getType());
    auto scaleBType = dyn_cast<RankedTensorType>(scaleB.getType());
    if (!scaleAType || !scaleBType)
      return rewriter.notifyMatchFailure(
          op, "lhs_scale and rhs_scale must be ranked tensors");
    if (!isa<Float8E8M0FNUType>(scaleAType.getElementType()) ||
        !isa<Float8E8M0FNUType>(scaleBType.getElementType()))
      return rewriter.notifyMatchFailure(
          op, "lhs_scale and rhs_scale element types must be f8E8M0FNU");
    if (scaleAType.getRank() != mat1Rank || scaleBType.getRank() != mat2Rank)
      return rewriter.notifyMatchFailure(
          op, "scale tensors must have the same rank as their data tensors");
    // Reject dynamic contracting (K) dims: the contract-vs-scale and
    // K-divisibility checks below cannot be enforced otherwise, and the
    // downstream backend would surface an unhelpful runtime error.
    constexpr int64_t kBlockSize = 32;
    int64_t kMat1 = mat1Type.getDimSize(mat1Rank - 1);
    int64_t kMat2 = mat2Type.getDimSize(mat2Rank - 1);
    if (kMat1 == ShapedType::kDynamic || kMat2 == ShapedType::kDynamic)
      return rewriter.notifyMatchFailure(
          op, "lhs and rhs contracting (K) dimensions must be static");
    if (kMat1 % kBlockSize != 0 || kMat2 % kBlockSize != 0)
      return rewriter.notifyMatchFailure(
          op, "lhs and rhs contracting (K) dimensions must be divisible "
              "by block_size (32)");
    // Validate scale contracting dim equals FP8 contracting dim / block_size.
    int64_t scaleKA = scaleAType.getDimSize(mat1Rank - 1);
    int64_t scaleKB = scaleBType.getDimSize(mat2Rank - 1);
    if (scaleKA != ShapedType::kDynamic && scaleKA != kMat1 / kBlockSize)
      return rewriter.notifyMatchFailure(
          op, "lhs_scale contracting dimension size must equal lhs "
              "contracting dimension size divided by block_size (32)");
    if (scaleKB != ShapedType::kDynamic && scaleKB != kMat2 / kBlockSize)
      return rewriter.notifyMatchFailure(
          op, "rhs_scale contracting dimension size must equal rhs "
              "contracting dimension size divided by block_size (32)");
    return success();
  }

  // Parse an out_dtype operand (None or a constant ScalarType int) into the
  // block_scaled_dot dequantize type. None means BF16. neuronx-cc supports
  // only a BF16 or F32 output.
  static LogicalResult parseScaledDotOutDtype(Operation *op, Value operand,
                                              ConversionPatternRewriter &rewriter,
                                              Type &outElemType,
                                              std::string &outDtypeStr) {
    if (isa<Torch::NoneType>(operand.getType())) {
      outDtypeStr = "BF16";
      outElemType = BFloat16Type::get(rewriter.getContext());
      return success();
    }
    int64_t outDtypeInt;
    if (!extractConstantInt(operand, outDtypeInt))
      return rewriter.notifyMatchFailure(
          op, "out_dtype must be a constant integer or None");
    if (outDtypeInt ==
        static_cast<int64_t>(torch_upstream::ScalarType::BFloat16)) {
      outDtypeStr = "BF16";
      outElemType = BFloat16Type::get(rewriter.getContext());
    } else if (outDtypeInt ==
               static_cast<int64_t>(torch_upstream::ScalarType::Float)) {
      outDtypeStr = "F32";
      outElemType = Float32Type::get(rewriter.getContext());
    } else {
      return rewriter.notifyMatchFailure(
          op, "out_dtype must be BFloat16 (15) or Float (6). neuronx-cc "
              "does not support a Half (5) output");
    }
    return success();
  }

  // Emit block_scaled_dot(lhs [..., M, K], rhs [..., N, K], scales) ->
  // [..., M, N]. The caller validates the operands.
  static Value emitBlockScaledDot(ConversionPatternRewriter &rewriter,
                                  Location loc, Value mat1, Value scaleA,
                                  Value mat2, Value scaleB, Type outElemType,
                                  StringRef outDtypeStr,
                                  StringRef fp8DtypeStr) {
    auto mat1Type = cast<RankedTensorType>(mat1.getType());
    auto mat2Type = cast<RankedTensorType>(mat2.getType());
    int64_t mat1Rank = mat1Type.getRank();
    int64_t mat2Rank = mat2Type.getRank();

    SmallVector<int64_t> resultShape;
    for (int64_t i = 0; i < mat1Rank - 2; ++i)
      resultShape.push_back(mat1Type.getDimSize(i));
    resultShape.push_back(mat1Type.getDimSize(mat1Rank - 2)); // M
    resultShape.push_back(mat2Type.getDimSize(mat2Rank - 2)); // N
    auto resultType = RankedTensorType::get(resultShape, outElemType);

    auto formatDimList = [](const SmallVector<int64_t> &dims) -> std::string {
      std::string s = "[";
      for (size_t i = 0; i < dims.size(); ++i) {
        if (i > 0)
          s += ", ";
        s += std::to_string(dims[i]);
      }
      s += "]";
      return s;
    };

    SmallVector<int64_t> batchDims;
    for (int64_t i = 0; i < mat1Rank - 2; ++i)
      batchDims.push_back(i);
    int64_t contractDim = mat1Rank - 1;
    SmallVector<int64_t> contractDimVec = {contractDim};

    std::string dotConfigStr =
        "{\"scaled_dot_backend_config\": {"
        "\"lhs_batch_dimensions\": " +
        formatDimList(batchDims) +
        ", \"rhs_batch_dimensions\": " + formatDimList(batchDims) +
        ", \"lhs_contracting_dimensions\": " + formatDimList(contractDimVec) +
        ", \"rhs_contracting_dimensions\": " + formatDimList(contractDimVec) +
        ", \"dequantize_type\": \"" + outDtypeStr.str() +
        "\", \"element_dtype\": \"" + fp8DtypeStr.str() + "\"}}";
    auto dotConfig = rewriter.getStringAttr(dotConfigStr);
    auto dotCallTarget = rewriter.getStringAttr("__op$block_scaled_dot");

    // Operand order: (lhs, rhs, lhs_scale, rhs_scale).
    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, loc, TypeRange{resultType},
        ValueRange{mat1, mat2, scaleA, scaleB}, dotCallTarget, false, dotConfig,
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL, nullptr, nullptr,
        nullptr, nullptr);
    return customCall.getResult(0);
  }

  LogicalResult transformScaledMm(Torch::OperatorOp op, OpAdaptor adaptor,
                                  ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    ValueRange operands = adaptor.getOperands();

    // Expect 8 operands: lhs, lhs_scale, rhs, rhs_scale, bias, scale_result,
    //                    out_dtype, fp8_dtype
    if (operands.size() != 8)
      return rewriter.notifyMatchFailure(op, "expected 8 operands");

    // mat1: [..., M, K] FP8, mat2: [..., N, K] FP8 (rhs is already transposed).
    Value mat1 = operands[0];
    Value scaleA = operands[1];
    Value mat2 = operands[2];
    Value scaleB = operands[3];
    if (failed(checkBlockScaledDotOperands(op, mat1, scaleA, mat2, scaleB,
                                           rewriter)))
      return failure();

    // Validate bias and scale_result are None (unsupported for now)
    if (!isa<Torch::NoneType>(operands[4].getType()))
      return rewriter.notifyMatchFailure(op, "bias must be None");
    if (!isa<Torch::NoneType>(operands[5].getType()))
      return rewriter.notifyMatchFailure(op, "scale_result must be None");

    Type outElemType;
    std::string outDtypeStr;
    if (failed(parseScaledDotOutDtype(op, operands[6], rewriter, outElemType,
                                      outDtypeStr)))
      return failure();

    // Extract fp8_dtype (None defaults to float8_e4m3fn)
    std::string fp8DtypeStr;
    if (isa<Torch::NoneType>(operands[7].getType())) {
      fp8DtypeStr = "float8_e4m3fn";
    } else {
      int64_t fp8DtypeInt;
      if (!extractConstantInt(operands[7], fp8DtypeInt))
        return rewriter.notifyMatchFailure(
            op, "fp8_dtype must be a constant integer or None");
      if (fp8DtypeInt ==
          static_cast<int64_t>(torch_upstream::ScalarType::Float8_e5m2)) {
        fp8DtypeStr = "float8_e5m2";
      } else if (fp8DtypeInt ==
                 static_cast<int64_t>(
                     torch_upstream::ScalarType::Float8_e4m3fn)) {
        fp8DtypeStr = "float8_e4m3fn";
      } else {
        return rewriter.notifyMatchFailure(
            op, "fp8_dtype must be Float8_e5m2 (23) or Float8_e4m3fn (24)");
      }
    }

    rewriter.replaceOp(op, emitBlockScaledDot(rewriter, loc, mat1, scaleA, mat2,
                                              scaleB, outElemType, outDtypeStr,
                                              fp8DtypeStr));
    return success();
  }

  // torch.neuron.mxfp8_scaled_mm(self [M, K], mat2 [K, N], scale_a [M, K/32],
  //     scale_b [N, K/32], out_dtype) -> Tensor [M, N]
  // torch-neuronx emits this op for MXFP8 aten._scaled_mm and aten._scaled_mm_v2,
  // and checks the recipe, the bias, and the shapes there. block_scaled_dot takes
  // a [N, K] rhs, so transpose mat2. scale_b is already [N, K/32].
  LogicalResult transformMxfp8ScaledMm(Torch::OperatorOp op, OpAdaptor adaptor,
                                       ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    ValueRange operands = adaptor.getOperands();
    if (operands.size() != 5)
      return rewriter.notifyMatchFailure(op, "expected 5 operands");

    Value mat1 = operands[0];
    Value mat2KN = operands[1];
    Value scaleA = operands[2];
    Value scaleB = operands[3];

    auto mat1Type = dyn_cast<RankedTensorType>(mat1.getType());
    auto mat2Type = dyn_cast<RankedTensorType>(mat2KN.getType());
    if (!mat1Type || !mat2Type || mat1Type.getRank() != 2 ||
        mat2Type.getRank() != 2)
      return rewriter.notifyMatchFailure(op, "self and mat2 must be 2D");
    Type fp8Type = mat1Type.getElementType();
    if (fp8Type != mat2Type.getElementType())
      return rewriter.notifyMatchFailure(
          op, "self and mat2 must have the same FP8 element type");

    auto mat2NKType = RankedTensorType::get(
        {mat2Type.getDimSize(1), mat2Type.getDimSize(0)}, fp8Type);
    Value mat2NK =
        stablehlo::TransposeOp::create(rewriter, loc, mat2NKType, mat2KN,
                                       rewriter.getDenseI64ArrayAttr({1, 0}));
    if (failed(checkBlockScaledDotOperands(op, mat1, scaleA, mat2NK, scaleB,
                                           rewriter)))
      return failure();

    if (isa<Torch::NoneType>(operands[4].getType()))
      return rewriter.notifyMatchFailure(op, "out_dtype must be set");
    Type outElemType;
    std::string outDtypeStr;
    if (failed(parseScaledDotOutDtype(op, operands[4], rewriter, outElemType,
                                      outDtypeStr)))
      return failure();
    StringRef fp8DtypeStr =
        isa<Float8E5M2Type>(fp8Type) ? "float8_e5m2" : "float8_e4m3fn";

    int64_t k = mat1Type.getDimSize(1);
    // Direct MLIR input can bypass the Python shape checks.
    if (k != mat2Type.getDimSize(0))
      return rewriter.notifyMatchFailure(
          op, "self and mat2 must have equal contracting dimensions");
    if (k == 0) {
      auto outType = RankedTensorType::get(
          {mat1Type.getDimSize(0), mat2Type.getDimSize(1)}, outElemType);
      if (!outType.hasStaticShape())
        return rewriter.notifyMatchFailure(
            op, "K=0 needs static output dimensions");
      rewriter.replaceOp(op, stablehlo::ConstantOp::create(
                                 rewriter, loc, rewriter.getZeroAttr(outType)));
      return success();
    }
    constexpr int64_t kMinContractingSize = 128;
    constexpr int64_t kContractingTileSize = 512;
    constexpr int64_t kBlockSize = 32;
    int64_t tail = k % kContractingTileSize;
    int64_t paddedTail = tail;
    // Complete partial tiles to avoid compiler tail bugs, including K=768.
    // TODO: Use smaller tails after compiler fixes (K=672 to 768; K=768 unchanged).
    // TODO: Move K padding into NeuronCompiler for all block_scaled_dot callers.
    if (tail > 0) {
      paddedTail =
          k > kContractingTileSize ? kContractingTileSize : kMinContractingSize;
      while (paddedTail < tail)
        paddedTail *= 2;
    }
    int64_t padding = paddedTail - tail;
    if (padding > 0) {
      auto padK = [&](Value input, int64_t padding, double value) -> Value {
        auto inputType = cast<RankedTensorType>(input.getType());
        auto scalarType = RankedTensorType::get({}, inputType.getElementType());
        Value padValue = stablehlo::ConstantOp::create(
            rewriter, loc,
            DenseElementsAttr::get(
                scalarType,
                rewriter.getFloatAttr(inputType.getElementType(), value)));
        return stablehlo::PadOp::create(
            rewriter, loc, input, padValue,
            rewriter.getDenseI64ArrayAttr({0, 0}),
            rewriter.getDenseI64ArrayAttr({0, padding}),
            rewriter.getDenseI64ArrayAttr({0, 0}));
      };
      mat1 = padK(mat1, padding, 0.0);
      mat2NK = padK(mat2NK, padding, 0.0);
      // E8M0 has no zero. A scale of one keeps the padded data zero.
      scaleA = padK(scaleA, padding / kBlockSize, 1.0);
      scaleB = padK(scaleB, padding / kBlockSize, 1.0);
    }

    rewriter.replaceOp(op, emitBlockScaledDot(rewriter, loc, mat1, scaleA,
                                              mat2NK, scaleB, outElemType,
                                              outDtypeStr, fp8DtypeStr));
    return success();
  }

  LogicalResult
  transformFusedQuantizeMxScaledMm(Torch::OperatorOp op, OpAdaptor adaptor,
                                   ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    ValueRange operands = adaptor.getOperands();

    // Expect 6 operands: lhs, rhs, bias, scale_result, out_dtype, fp8_dtype
    if (operands.size() != 6)
      return rewriter.notifyMatchFailure(op, "expected 6 operands");

    // --- Parse tensor operands (use adaptor for converted tensor values) ---
    Value lhs = operands[0];
    Value rhs = operands[1];

    auto lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    auto rhsType = dyn_cast<RankedTensorType>(rhs.getType());
    if (!lhsType || !rhsType)
      return rewriter.notifyMatchFailure(op,
                                         "lhs and rhs must be ranked tensors");

    Type lhsElemType = lhsType.getElementType();
    Type rhsElemType = rhsType.getElementType();
    if ((!isa<BFloat16Type>(lhsElemType) && !lhsElemType.isF16()) ||
        (!isa<BFloat16Type>(rhsElemType) && !rhsElemType.isF16()))
      return rewriter.notifyMatchFailure(
          op, "lhs and rhs element types must be bf16 or f16");

    int64_t lhsRank = lhsType.getRank();
    int64_t rhsRank = rhsType.getRank();
    if (lhsRank < 2 || rhsRank < 2)
      return rewriter.notifyMatchFailure(
          op, "lhs and rhs must be at least 2D tensors");

    // --- Validate bias and scale_result are None (unsupported for now) ---
    if (!isa<Torch::NoneType>(operands[2].getType()))
      return rewriter.notifyMatchFailure(op, "bias must be None");
    if (!isa<Torch::NoneType>(operands[3].getType()))
      return rewriter.notifyMatchFailure(op, "scale_result must be None");

    // --- Extract out_dtype ---
    if (isa<Torch::NoneType>(operands[4].getType()))
      return rewriter.notifyMatchFailure(op, "out_dtype must be set");
    std::string dequantizeTypeStr;
    Type outElemType;
    if (failed(parseScaledDotOutDtype(op, operands[4], rewriter, outElemType,
                                      dequantizeTypeStr)))
      return failure();

    // --- Extract fp8_dtype ---
    int64_t fp8DtypeInt;
    if (!extractConstantInt(operands[5], fp8DtypeInt))
      return rewriter.notifyMatchFailure(
          op, "fp8_dtype must be a constant integer");

    std::string fp8DtypeStr;
    if (fp8DtypeInt ==
        static_cast<int64_t>(torch_upstream::ScalarType::Float8_e5m2)) {
      fp8DtypeStr = "float8_e5m2";
    } else if (fp8DtypeInt == static_cast<int64_t>(
                                  torch_upstream::ScalarType::Float8_e4m3fn)) {
      fp8DtypeStr = "float8_e4m3fn";
    } else {
      return rewriter.notifyMatchFailure(
          op, "fp8_dtype must be Float8_e5m2 (23) or Float8_e4m3fn (24)");
    }

    // --- Validate quantization dimensions have static sizes ---
    // Both lhs and rhs quantize along their last dim (K dimension).
    // lhs: [..., M, K], rhs: [..., N, K] (transposed layout).
    // Quantize-along-last-dim is intentional for the fused op; callers that
    // need a non-innermost quant dim should use torch.aten.quantize_mx
    // directly and feed the result into torch.neuron._scaled_mm.
    int64_t lhsQuantDim = lhsRank - 1;
    int64_t rhsQuantDim = rhsRank - 1;
    int64_t lhsK = lhsType.getDimSize(lhsQuantDim);
    int64_t rhsK = rhsType.getDimSize(rhsQuantDim);
    if (lhsK == ShapedType::kDynamic || rhsK == ShapedType::kDynamic)
      return rewriter.notifyMatchFailure(
          op, "quantization dimensions (K) must have static sizes");

    constexpr int64_t blockSize = 32;

    // --- Common types ---
    // QuantizeMX quantized_data is FP8 (E5M2 or E4M3FN). Any target-specific
    // ui32 (FP8_x4) repacking is done by the downstream Neuron backend.
    Type fp8ElemType = fp8TypeFromStr(fp8DtypeStr, rewriter.getContext());
    auto scaleElemType = Float8E8M0FNUType::get(rewriter.getContext());

    // --- QuantizeMX backend_config (same for both lhs and rhs) ---
    std::string quantConfigStr = "{\"dtype\": \"" + fp8DtypeStr +
                                 "\", \"dim\": -1"
                                 ", \"block_size\": " +
                                 std::to_string(blockSize) +
                                 ", \"scale_method\": \"EMAX\"}";
    auto quantConfig = rewriter.getStringAttr(quantConfigStr);
    auto quantCallTarget = rewriter.getStringAttr("QuantizeMX");

    // --- Create QuantizeMX for lhs ---
    // Input: lhs [..., M, K] → FP8 [..., M, K], scale [..., M, K/32]
    auto lhsQuantType = RankedTensorType::get(lhsType.getShape(), fp8ElemType);

    SmallVector<int64_t> lhsScaleShape(lhsType.getShape());
    lhsScaleShape[lhsQuantDim] = (lhsK + blockSize - 1) / blockSize;
    auto lhsScaleType = RankedTensorType::get(lhsScaleShape, scaleElemType);

    // lhs/rhs are bf16/f16 here (high-precision inputs to QuantizeMX);
    // promoteType is a no-op or widening cast, not an FP8 conversion.
    Value convertedLhs = hlo::promoteType(rewriter, loc, lhs, lhsElemType);
    auto lhsQuantOp = stablehlo::CustomCallOp::create(
        rewriter, loc, TypeRange{lhsQuantType, lhsScaleType},
        ValueRange{convertedLhs}, quantCallTarget, false, quantConfig,
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL, nullptr, nullptr,
        nullptr, nullptr);

    // --- Create QuantizeMX for rhs ---
    // Input: rhs [..., N, K] → FP8 [..., N, K], scale [..., N, K/32]
    auto rhsQuantType = RankedTensorType::get(rhsType.getShape(), fp8ElemType);

    SmallVector<int64_t> rhsScaleShape(rhsType.getShape());
    rhsScaleShape[rhsQuantDim] = (rhsK + blockSize - 1) / blockSize;
    auto rhsScaleType = RankedTensorType::get(rhsScaleShape, scaleElemType);

    Value convertedRhs = hlo::promoteType(rewriter, loc, rhs, rhsElemType);
    auto rhsQuantOp = stablehlo::CustomCallOp::create(
        rewriter, loc, TypeRange{rhsQuantType, rhsScaleType},
        ValueRange{convertedRhs}, quantCallTarget, false, quantConfig,
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL, nullptr, nullptr,
        nullptr, nullptr);

    // --- Create block_scaled_dot ---
    // lhs_fp8 [..., M, K] × rhs_fp8 [..., N, K] → [..., M, N]
    // Both contract on last dim (K).
    // Batch dims: [0 .. rank-3], contracting: [rank-1]
    SmallVector<int64_t> batchDims;
    for (int64_t i = 0; i < lhsRank - 2; ++i)
      batchDims.push_back(i);
    int64_t contractDim = lhsRank - 1;

    // Build result shape: [..., M, N]
    SmallVector<int64_t> mmShape;
    for (int64_t i = 0; i < lhsRank - 2; ++i)
      mmShape.push_back(lhsType.getDimSize(i));
    mmShape.push_back(lhsType.getDimSize(lhsRank - 2)); // M
    mmShape.push_back(rhsType.getDimSize(rhsRank - 2)); // N
    auto mmResultType = RankedTensorType::get(mmShape, outElemType);

    // Build block_scaled_dot backend_config JSON
    auto formatDimList = [](const SmallVector<int64_t> &dims) -> std::string {
      std::string s = "[";
      for (size_t i = 0; i < dims.size(); ++i) {
        if (i > 0)
          s += ", ";
        s += std::to_string(dims[i]);
      }
      s += "]";
      return s;
    };

    SmallVector<int64_t> contractDimVec = {contractDim};
    std::string dotConfigStr =
        "{\"scaled_dot_backend_config\": {"
        "\"lhs_batch_dimensions\": " +
        formatDimList(batchDims) +
        ", \"rhs_batch_dimensions\": " + formatDimList(batchDims) +
        ", \"lhs_contracting_dimensions\": " + formatDimList(contractDimVec) +
        ", \"rhs_contracting_dimensions\": " + formatDimList(contractDimVec) +
        ", \"dequantize_type\": \"" + dequantizeTypeStr +
        "\", \"element_dtype\": \"" + fp8DtypeStr + "\"}}";
    auto dotConfig = rewriter.getStringAttr(dotConfigStr);
    auto dotCallTarget = rewriter.getStringAttr("__op$block_scaled_dot");

    // Inputs: lhs_fp8, rhs_fp8, lhs_scale, rhs_scale
    SmallVector<Value> dotInputs = {
        lhsQuantOp.getResult(0), rhsQuantOp.getResult(0),
        lhsQuantOp.getResult(1), rhsQuantOp.getResult(1)};

    auto dotOp = stablehlo::CustomCallOp::create(
        rewriter, loc, TypeRange{mmResultType}, dotInputs, dotCallTarget, false,
        dotConfig, stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        nullptr, nullptr, nullptr, nullptr);

    rewriter.replaceOp(op, dotOp.getResult(0));
    return success();
  }
};

class ConvertNeuronTopkOp : public OpConversionPattern<Torch::AtenTopkOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenTopkOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = adaptor.getOperands()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType) {
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");
    }

    // Check if args are valid for custom call, only default args are supported
    int64_t kValue;
    if (!matchPattern(op.getK(), Torch::m_TorchConstantInt(&kValue))) {
      return rewriter.notifyMatchFailure(op, "k must be a constant integer");
    }

    bool largest;
    if (!matchPattern(op.getLargest(), Torch::m_TorchConstantBool(&largest))) {
      return rewriter.notifyMatchFailure(op,
                                         "largest must be a constant boolean");
    }

    bool sorted;
    if (!matchPattern(op.getSorted(), Torch::m_TorchConstantBool(&sorted)) ||
        !sorted) {
      return rewriter.notifyMatchFailure(
          op, "only sorted=True is supported for topk");
    }

    int64_t dim = -1;
    if (!matchPattern(op.getDim(), Torch::m_TorchConstantInt(&dim))) {
      if (!isa<Torch::NoneType>(op.getDim().getType())) {
        return rewriter.notifyMatchFailure(
            op, "dim must be None or constant integer");
      }
      dim = -1;
    }

    int64_t inputRank = inputType.getRank();
    if (dim < 0) {
      dim += inputRank;
    }

    // permute dim to last dim for compatibility with custom call
    bool needsPermute = (dim != inputRank - 1);
    SmallVector<int64_t> permutation;
    if (needsPermute) {
      for (int64_t i = 0; i < inputRank; ++i) {
        if (i != dim)
          permutation.push_back(i);
      }
      permutation.push_back(dim);
    }

    // Custom call reads K from the backend config
    std::string backendConfigStr = std::to_string(kValue);
    auto backendConfig = rewriter.getStringAttr(backendConfigStr);

    Value convertedInput =
        hlo::promoteType(rewriter, loc, input, inputType.getElementType());
    auto workingType = cast<RankedTensorType>(convertedInput.getType());

    if (needsPermute) {
      auto permutedType = RankedTensorType::get(
          llvm::to_vector(llvm::map_range(
              permutation,
              [&](int64_t i) { return workingType.getDimSize(i); })),
          workingType.getElementType());
      convertedInput = stablehlo::TransposeOp::create(
          rewriter, loc, permutedType, convertedInput,
          rewriter.getDenseI64ArrayAttr(permutation));
      workingType = permutedType;
    }

    // If largest=False, negate input to simulate smallest-k
    if (!largest) {
      convertedInput = stablehlo::NegOp::create(rewriter, loc, convertedInput);
    }

    SmallVector<Value> convertedOperands = {convertedInput};

    SmallVector<Type> convertedTypes;
    auto valuesShape = workingType.getShape().vec();
    valuesShape[valuesShape.size() - 1] = kValue;
    convertedTypes.push_back(
        RankedTensorType::get(valuesShape, workingType.getElementType()));
    convertedTypes.push_back(
        RankedTensorType::get(valuesShape, rewriter.getI64Type()));

    auto callTargetName = rewriter.getStringAttr("AwsNeuronTopK");

    auto customTopK = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), convertedTypes, convertedOperands,
        callTargetName,
        false,         // has_side_effect
        backendConfig, // backend_config with K value
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        nullptr, // called_computations
        nullptr, // operand_layouts
        nullptr, // result_layouts
        nullptr  // output_operand_aliases
    );

    SmallVector<Value> results(customTopK.getResults().begin(),
                               customTopK.getResults().end());
    if (!largest) {
      results[0] = stablehlo::NegOp::create(rewriter, loc, results[0]);
    }

    // Clamp topk index to [0, n): @AwsNeuronTopK returns -1 on all-NaN slices.
    {
      auto indexType = cast<RankedTensorType>(results[1].getType());
      Value zeroIdx = stablehlo::ConstantOp::create(
          rewriter, loc, rewriter.getZeroAttr(indexType));
      results[1] = stablehlo::MaxOp::create(rewriter, loc, results[1], zeroIdx);
    }

    if (needsPermute) {
      SmallVector<int64_t> inversePermutation(inputRank);
      for (size_t i = 0; i < permutation.size(); ++i) {
        inversePermutation[permutation[i]] = i;
      }
      results[0] = stablehlo::TransposeOp::create(
          rewriter, loc, results[0],
          rewriter.getDenseI64ArrayAttr(inversePermutation));
      results[1] = stablehlo::TransposeOp::create(
          rewriter, loc, results[1],
          rewriter.getDenseI64ArrayAttr(inversePermutation));
    }

    rewriter.replaceOp(op, results);
    return success();
  }
};

class ConvertNeuronSortOp : public OpConversionPattern<Torch::AtenSortOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenSortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = adaptor.getOperands()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType) {
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");
    }

    int64_t dim;
    if (!matchPattern(op.getDim(), Torch::m_TorchConstantInt(&dim))) {
      return rewriter.notifyMatchFailure(op, "dim must be a constant integer");
    }

    int64_t inputRank = inputType.getRank();
    if (dim < 0)
      dim += inputRank;

    bool needsPermute = (dim != inputRank - 1);
    SmallVector<int64_t> permutation;
    if (needsPermute) {
      for (int64_t i = 0; i < inputRank; ++i) {
        if (i != dim)
          permutation.push_back(i);
      }
      permutation.push_back(dim);
    }

    bool descending;
    if (!matchPattern(op.getDescending(),
                      Torch::m_TorchConstantBool(&descending))) {
      return rewriter.notifyMatchFailure(
          op, "descending must be a constant boolean");
    }

    Value convertedInput =
        hlo::promoteType(rewriter, loc, input, inputType.getElementType());
    auto workingType = cast<RankedTensorType>(convertedInput.getType());

    if (needsPermute) {
      auto permutedType = RankedTensorType::get(
          llvm::to_vector(llvm::map_range(
              permutation,
              [&](int64_t i) { return workingType.getDimSize(i); })),
          workingType.getElementType());
      convertedInput = stablehlo::TransposeOp::create(
          rewriter, loc, permutedType, convertedInput,
          rewriter.getDenseI64ArrayAttr(permutation));
      workingType = permutedType;
    }

    int64_t kValue = workingType.getDimSize(workingType.getRank() - 1);
    if (kValue == ShapedType::kDynamic) {
      return rewriter.notifyMatchFailure(op, "sort dim must have static size");
    }

    if (kValue > 16384) {
      return rewriter.notifyMatchFailure(
          op, "sort dimension size " + std::to_string(kValue) +
                  " exceeds maximum of 16384 on dim " + std::to_string(dim));
    }

    std::string backendConfigStr = std::to_string(kValue);
    auto backendConfig = rewriter.getStringAttr(backendConfigStr);

    if (!descending) {
      convertedInput = stablehlo::NegOp::create(rewriter, loc, convertedInput);
    }

    SmallVector<Value> convertedOperands = {convertedInput};

    SmallVector<Type> convertedTypes;
    auto valuesShape = workingType.getShape().vec();
    convertedTypes.push_back(
        RankedTensorType::get(valuesShape, workingType.getElementType()));
    convertedTypes.push_back(
        RankedTensorType::get(valuesShape, rewriter.getI64Type()));

    auto callTargetName = rewriter.getStringAttr("AwsNeuronTopK");

    auto customTopK = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), convertedTypes, convertedOperands,
        callTargetName, false, backendConfig,
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL, nullptr, nullptr,
        nullptr, nullptr);

    SmallVector<Value> results(customTopK.getResults().begin(),
                               customTopK.getResults().end());
    if (!descending) {
      results[0] = stablehlo::NegOp::create(rewriter, loc, results[0]);
    }

    if (needsPermute) {
      SmallVector<int64_t> inversePermutation(inputRank);
      for (size_t i = 0; i < permutation.size(); ++i) {
        inversePermutation[permutation[i]] = i;
      }
      results[0] = stablehlo::TransposeOp::create(
          rewriter, loc, results[0],
          rewriter.getDenseI64ArrayAttr(inversePermutation));
      results[1] = stablehlo::TransposeOp::create(
          rewriter, loc, results[1],
          rewriter.getDenseI64ArrayAttr(inversePermutation));
    }

    rewriter.replaceOp(op, results);
    return success();
  }
};

class ConvertNeuronSiluOp : public OpConversionPattern<Torch::AtenSiluOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenSiluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    Value input = adaptor.getOperands()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType) {
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");
    }

    Value convertedInput =
        hlo::promoteType(rewriter, loc, input, inputType.getElementType());
    SmallVector<Value> convertedOperands = {convertedInput};

    Type convertedType = getTypeConverter()->convertType(op.getType());
    if (!convertedType) {
      return rewriter.notifyMatchFailure(op, "failed to convert result type");
    }

    auto callTargetName = rewriter.getStringAttr("AwsNeuronSilu");

    auto customSilu = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), convertedType, convertedOperands, callTargetName,
        false,   // has_side_effect
        nullptr, // backend_config
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        nullptr, // called_computations
        nullptr, // operand_layouts
        nullptr, // result_layouts
        nullptr  // output_operand_aliases
    );

    rewriter.replaceOp(op, customSilu.getResult(0));
    return success();
  }
};

class ConvertNeuronGeluOp : public OpConversionPattern<Torch::AtenGeluOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenGeluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType) {
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");
    }
    if (!isa<mlir::FloatType>(inputType.getElementType())) {
      return rewriter.notifyMatchFailure(op, "input must be float");
    }

    std::string approximate = "none";
    if (auto constOp =
            op.getApproximate().getDefiningOp<Torch::ConstantStrOp>()) {
      approximate = constOp.getValue().str();
    }
    std::string target;
    if (approximate == "none") {
      target = "AwsNeuronGelu";
    } else if (approximate == "tanh") {
      target = "AwsNeuronGeluApprxTanh";
    } else {
      return rewriter.notifyMatchFailure(op, "unknown gelu approximate mode");
    }

    Type convertedType = getTypeConverter()->convertType(op.getType());
    if (!convertedType) {
      return rewriter.notifyMatchFailure(op, "failed to convert result type");
    }

    auto callTargetName = rewriter.getStringAttr(target);
    auto customGelu = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), convertedType, ValueRange{input}, callTargetName,
        false,   // has_side_effect
        nullptr, // backend_config
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        nullptr, // called_computations
        nullptr, // operand_layouts
        nullptr, // result_layouts
        nullptr  // output_operand_aliases
    );

    rewriter.replaceOp(op, customGelu.getResult(0));
    return success();
  }
};

// The custom call returns gelu'(self). The tanh mode uses the decomposition.
class ConvertNeuronGeluBackwardOp
    : public OpConversionPattern<Torch::AtenGeluBackwardOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenGeluBackwardOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    auto approxOp = op.getApproximate().getDefiningOp<Torch::ConstantStrOp>();
    if (!approxOp) {
      return rewriter.notifyMatchFailure(op,
                                         "approximate must be a constant str");
    }
    if (approxOp.getValue() != "none") {
      return rewriter.notifyMatchFailure(
          op, "only exact gelu_backward is a custom call");
    }

    Value gradOutput = adaptor.getOperands()[0];
    Value self = adaptor.getOperands()[1];
    auto selfType = dyn_cast<RankedTensorType>(self.getType());
    if (!selfType) {
      return rewriter.notifyMatchFailure(op, "self must be a ranked tensor");
    }
    if (!isa<mlir::FloatType>(selfType.getElementType())) {
      return rewriter.notifyMatchFailure(
          op, "gelu_backward input must be floating-point");
    }

    Value convertedSelf =
        hlo::promoteType(rewriter, loc, self, selfType.getElementType());
    Value convertedGrad =
        hlo::promoteType(rewriter, loc, gradOutput, selfType.getElementType());

    Type convertedType = getTypeConverter()->convertType(op.getType());
    if (!convertedType) {
      return rewriter.notifyMatchFailure(op, "failed to convert result type");
    }

    auto callTargetName = rewriter.getStringAttr("AwsNeuronGeluBackward");
    auto dInput = stablehlo::CustomCallOp::create(
        rewriter, loc, convertedType, ValueRange{convertedSelf}, callTargetName,
        false, nullptr, stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        nullptr, nullptr, nullptr, nullptr);

    Value gradInput = stablehlo::MulOp::create(rewriter, loc, convertedGrad,
                                               dInput.getResult(0));

    rewriter.replaceOp(op, gradInput);
    return success();
  }
};

// @AwsNeuronErf -> __builtin_erf: one ACT-engine instruction. Without this,
// aten.erf reaches StableHLO as chlo.erf and ChloLegalizeToStablehlo expands it
// into a ~25-op clamped rational approximation that nothing fuses back.
class ConvertNeuronErfOp : public OpConversionPattern<Torch::AtenErfOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenErfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value input = adaptor.getSelf();
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType) {
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");
    }
    if (!isa<mlir::FloatType>(inputType.getElementType())) {
      return rewriter.notifyMatchFailure(op, "input must be float");
    }

    Type convertedType = getTypeConverter()->convertType(op.getType());
    if (!convertedType) {
      return rewriter.notifyMatchFailure(op, "failed to convert result type");
    }

    auto callTargetName = rewriter.getStringAttr("AwsNeuronErf");

    auto customErf = stablehlo::CustomCallOp::create(
        rewriter, op.getLoc(), convertedType, ValueRange{input}, callTargetName,
        false,   // has_side_effect
        nullptr, // backend_config
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        nullptr, // called_computations
        nullptr, // operand_layouts
        nullptr, // result_layouts
        nullptr  // output_operand_aliases
    );

    rewriter.replaceOp(op, customErf.getResult(0));
    return success();
  }
};

// Doubles as the conversion-legality predicate, so it must decline exactly what
// matchAndRewrite below cannot build: an op it turns down stays legal and keeps
// its max.dim lowering.
static bool argmaxUsesCustomCall(Torch::AtenArgmaxOp op) {
  auto selfTy = dyn_cast<Torch::BaseTensorType>(op.getSelf().getType());
  if (!selfTy || !selfTy.areAllSizesKnown() || !selfTy.hasDtype())
    return false;

  Type elemTy = selfTy.getDtype();
  if (!isa<Float32Type, Float16Type, BFloat16Type>(elemTy)) {
    auto intTy = dyn_cast<IntegerType>(elemTy);
    if (!intTy || (intTy.getWidth() != 32 && intTy.getWidth() != 64))
      return false;
  }

  bool keepDim;
  if (!matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keepDim)))
    return false;

  // dim=None reduces over the flattened tensor, and a rank-0 input has a single
  // element so it reduces the same way.
  int64_t rank = selfTy.getSizes().size();
  if (rank == 0 || isa<Torch::NoneType>(op.getDim().getType()))
    return true;

  int64_t dim;
  return matchPattern(op.getDim(), Torch::m_TorchConstantInt(&dim)) &&
         dim >= -rank && dim < rank;
}

// aten::argmax(Tensor self, int? dim, bool keepdim) -> Tensor
//   %f = stablehlo.reshape(self)                    // dim=None/rank 0: flatten
//   %r = stablehlo.custom_call @AwsNeuronArgMax(%f) // config = reduced dim
//   %r = stablehlo.reshape(%r)                      // keepdim: dim back as 1
class ConvertNeuronArgmaxOp : public OpConversionPattern<Torch::AtenArgmaxOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenArgmaxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!argmaxUsesCustomCall(op)) {
      return rewriter.notifyMatchFailure(op, "left to the max.dim lowering");
    }
    Location loc = op.getLoc();

    Value input = adaptor.getOperands()[0];
    auto inputType = cast<RankedTensorType>(input.getType());
    bool keepDim;
    matchPattern(op.getKeepdim(), Torch::m_TorchConstantBool(&keepDim));

    // Flatten for the dim=None and rank-0 cases; a rank-1 input is already flat.
    int64_t dim = 0;
    if (inputType.getRank() == 0 ||
        isa<Torch::NoneType>(op.getDim().getType())) {
      if (inputType.getRank() != 1)
        input = stablehlo::ReshapeOp::create(
            rewriter, loc,
            RankedTensorType::get({inputType.getNumElements()},
                                  inputType.getElementType()),
            input);
    } else {
      matchPattern(op.getDim(), Torch::m_TorchConstantInt(&dim));
      if (dim < 0)
        dim += inputType.getRank();
    }

    // The call returns the rank-reduced index tensor and takes the reduced
    // dimension in its backend config, so unlike AwsNeuronTopK it needs no
    // transpose to the last dimension.
    auto workingType = cast<RankedTensorType>(input.getType());
    SmallVector<int64_t> reducedShape(workingType.getShape());
    reducedShape.erase(reducedShape.begin() + dim);

    auto customArgmax = stablehlo::CustomCallOp::create(
        rewriter, loc,
        TypeRange{RankedTensorType::get(reducedShape, rewriter.getI64Type())},
        ValueRange{input}, rewriter.getStringAttr("AwsNeuronArgMax"),
        false,                                       // has_side_effect
        rewriter.getStringAttr(std::to_string(dim)), // reduced dimension
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        nullptr, // called_computations
        nullptr, // operand_layouts
        nullptr, // result_layouts
        nullptr  // output_operand_aliases
    );

    Type resultType = getTypeConverter()->convertType(op.getType());
    if (!resultType) {
      return rewriter.notifyMatchFailure(op, "failed to convert result type");
    }

    Value result = customArgmax.getResult(0);
    if (keepDim)
      result = stablehlo::ReshapeOp::create(rewriter, loc, resultType, result);

    rewriter.replaceOp(op, result);
    return success();
  }
};

class ConvertNeuronQuantizeMxOp
    : public OpConversionPattern<Torch::AtenQuantizeMxOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(Torch::AtenQuantizeMxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // 1. Extract and validate input tensor
    Value input = adaptor.getOperands()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType) {
      return rewriter.notifyMatchFailure(op, "input must be ranked tensor");
    }

    Type inputElemType = inputType.getElementType();
    if (!isa<BFloat16Type>(inputElemType) && !inputElemType.isF16()) {
      return rewriter.notifyMatchFailure(
          op, "input element type must be bf16 or f16");
    }

    int64_t inputRank = inputType.getRank();

    // 2. Extract and validate dim
    int64_t origDim;
    if (!matchPattern(op.getDim(), Torch::m_TorchConstantInt(&origDim))) {
      return rewriter.notifyMatchFailure(op, "dim must be a constant integer");
    }
    // Normalize for validation and shape computation
    int64_t dim = origDim;
    if (dim < 0)
      dim += inputRank;
    if (dim != inputRank - 1 && dim != inputRank - 2) {
      return rewriter.notifyMatchFailure(
          op, "dim must be last (-1) or second-to-last (-2) dimension");
    }

    // 3. Extract and validate block_size
    int64_t blockSize;
    if (!matchPattern(op.getBlockSize(),
                      Torch::m_TorchConstantInt(&blockSize))) {
      return rewriter.notifyMatchFailure(
          op, "block_size must be a constant integer");
    }
    if (blockSize != 32) {
      return rewriter.notifyMatchFailure(
          op, "block_size must be 32 (MX specification requirement)");
    }

    // 4. Extract and validate dtype (ScalarType int -> MLIR type + string)
    int64_t dtypeInt;
    if (!matchPattern(op.getDtype(), Torch::m_TorchConstantInt(&dtypeInt))) {
      return rewriter.notifyMatchFailure(op,
                                         "dtype must be a constant integer");
    }

    std::string dtypeStr;
    if (dtypeInt ==
        static_cast<int64_t>(torch_upstream::ScalarType::Float8_e5m2)) {
      dtypeStr = "float8_e5m2";
    } else if (dtypeInt == static_cast<int64_t>(
                               torch_upstream::ScalarType::Float8_e4m3fn)) {
      dtypeStr = "float8_e4m3fn";
    } else {
      return rewriter.notifyMatchFailure(
          op, "dtype must be Float8_e5m2 (23) or Float8_e4m3fn (24)");
    }

    // 5. Extract and validate scale_calculation_mode
    int64_t scaleCalcMode;
    if (!matchPattern(op.getScaleCalculationMode(),
                      Torch::m_TorchConstantInt(&scaleCalcMode))) {
      return rewriter.notifyMatchFailure(
          op, "scale_calculation_mode must be a constant integer");
    }
    if (scaleCalcMode != 0) {
      return rewriter.notifyMatchFailure(
          op, "only scale_calculation_mode=0 (EMAX) is supported by Neuron");
    }

    // 6. Validate quantization dimension has static size
    int64_t dimSize = inputType.getDimSize(dim);
    if (dimSize == ShapedType::kDynamic) {
      return rewriter.notifyMatchFailure(
          op, "quantization dimension must have static size");
    }

    // 7. Build output types
    // Output #0: quantized data - FP8 (E5M2 or E4M3FN), same shape as input.
    // Any target-specific ui32 (FP8_x4) repacking at the hardware boundary
    // is performed by the downstream Neuron backend.
    Type fp8ElemType = fp8TypeFromStr(dtypeStr, rewriter.getContext());
    auto outputType = RankedTensorType::get(inputType.getShape(), fp8ElemType);

    // Output #1: scale tensor - f8E8M0FNU, dim replaced by ceil(dimSize/32)
    auto scaleElemType = Float8E8M0FNUType::get(rewriter.getContext());
    SmallVector<int64_t> scaleShape(inputType.getShape());
    scaleShape[dim] = (dimSize + blockSize - 1) / blockSize;
    auto scaleType = RankedTensorType::get(scaleShape, scaleElemType);

    // 8. Build JSON backend_config (use original dim, backend handles
    // negatives)
    std::string backendConfigStr =
        "{\"dtype\": \"" + dtypeStr +
        "\", \"dim\": " + std::to_string(origDim) +
        ", \"block_size\": " + std::to_string(blockSize) +
        ", \"scale_method\": \"EMAX\"}";
    auto backendConfig = rewriter.getStringAttr(backendConfigStr);

    // 9. Promote input type if needed
    Value convertedInput =
        hlo::promoteType(rewriter, loc, input, inputType.getElementType());

    // 10. Create the custom call
    SmallVector<Value> operands = {convertedInput};
    SmallVector<Type> resultTypes = {outputType, scaleType};

    auto callTargetName = rewriter.getStringAttr("QuantizeMX");
    auto customCall = stablehlo::CustomCallOp::create(
        rewriter, loc, resultTypes, operands, callTargetName,
        false,         // has_side_effect
        backendConfig, // JSON backend_config
        stablehlo::CustomCallApiVersion::API_VERSION_ORIGINAL,
        nullptr, // called_computations
        nullptr, // operand_layouts
        nullptr, // result_layouts
        nullptr  // output_operand_aliases
    );

    // 11. Handle scale type: the custom call always returns f8E8M0FNU.
    // PyTorch currently returns scale as uint8 (will change to f8E8M0FNU).
    // f8E8M0FNU and ui8 are both 8-bit types, so bitcast is lossless.
    // If the original torch op expects ui8, insert a bitcast_convert.
    Value quantizedResult = customCall.getResult(0);
    Value scaleResult = customCall.getResult(1);

    auto origScaleType = cast<Torch::ValueTensorType>(op.getScale().getType());
    Type origScaleDtype = origScaleType.getDtype();
    // Check if the original scale dtype is unsigned int8 (ui8)
    if (origScaleDtype.isUnsignedInteger(8)) {
      auto ui8Type =
          IntegerType::get(rewriter.getContext(), 8, IntegerType::Unsigned);
      auto bitcastScaleType = RankedTensorType::get(scaleShape, ui8Type);
      scaleResult = stablehlo::BitcastConvertOp::create(
          rewriter, loc, bitcastScaleType, scaleResult);
    }

    rewriter.replaceOp(op, {quantizedResult, scaleResult});
    return success();
  }
};

} // namespace

// Signed floor division (rounds toward negative infinity), matching PyTorch's
// div_rtn. C++ '/' truncates toward zero, which differs for negative
// numerators, e.g. when the kernel is larger than the padded input.
static int64_t signedFloorDivision(int64_t a, int64_t b) {
  return a / b - (a % b != 0 && (a ^ b) < 0);
}

// Compute the output size and extra asymmetric padding for one spatial
// dimension. When ceilMode is true, ceiling division produces a larger
// output, and the last window may extend past the symmetrically padded
// input, requiring extra padding on the right/bottom.
struct MaxPool2dWithIndicesOutputDim {
  int64_t outputSize;
  int64_t extraPadding;
};

static MaxPool2dWithIndicesOutputDim computeMaxPool2dWithIndicesOutputDimension(
    int64_t inputSize, int64_t kernelSize, int64_t stride,
    int64_t padding, int64_t dilation, bool ceilMode) {
  int64_t kernelSpan = dilation * (kernelSize - 1) + 1;
  int64_t strideBudgetWithoutKernel = inputSize + 2 * padding - kernelSpan;
  int64_t outputSize;
  int64_t extraPadding = 0;
  if (!ceilMode) {
    outputSize = signedFloorDivision(strideBudgetWithoutKernel, stride) + 1;
  } else {
    // Ceiling division via floor: ceil(a/b) = floor(a + b - 1, b).
    outputSize = signedFloorDivision(
        strideBudgetWithoutKernel + stride - 1, stride) + 1;
    int64_t lastWindowStart = (outputSize - 1) * stride;
    // Exclude the last output position if its window starts at or beyond
    // inputSize + padding, meaning it has no overlap with the real
    // (non-padded) input and would be a degenerate all-padding window.
    if (lastWindowStart >= inputSize + padding) {
      outputSize--;
      lastWindowStart -= stride;
    }
    // extraPadding = max(0, (lastWindowEnd - paddedInput)).
    // The max expression above is the same as adding kernelSpan to both terms below.
    extraPadding = std::max(int64_t(0), lastWindowStart - strideBudgetWithoutKernel);
  }
  return {outputSize, extraPadding};
}

// Custom decomposition for AtenMaxPool2dWithIndicesOp using aten.im2col
namespace {
class DecomposeAtenMaxPool2dWithIndicesOp
    : public OpRewritePattern<AtenMaxPool2dWithIndicesOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(AtenMaxPool2dWithIndicesOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value input = op.getSelf();
    auto inputTy = cast<BaseTensorType>(input.getType());
    auto inputShape = inputTy.getSizes();
    auto inputRank = inputShape.size();

    if (inputRank != 3 && inputRank != 4)
      return rewriter.notifyMatchFailure(op, "expected 3D or 4D input tensor");

    // Extract dimensions. Rank-3 [C, H, W] is treated as [1, C, H, W].
    const bool needsUnsqueeze = (inputRank == 3);
    int64_t N = needsUnsqueeze ? 1 : inputShape[0];
    int64_t C = inputShape[inputRank - 3];
    int64_t H = inputShape[inputRank - 2], W = inputShape[inputRank - 1];

    if (H == Torch::kUnknownSize || W == Torch::kUnknownSize)
      return rewriter.notifyMatchFailure(
          op, "dynamic spatial dimensions not supported in im2col decomposition");

    if (!inputTy.hasDtype()) {
      op->emitError("max_pool2d: input tensor has no dtype.");
      return failure();
    }

    SmallVector<int64_t> kernelSize, stride, padding, dilation;
    bool ceilMode;

    if (!matchPattern(op.getKernelSize(),
                      m_TorchListOfConstantInts(kernelSize)))
      return rewriter.notifyMatchFailure(op, "non-const kernel_size");

    if (!matchPattern(op.getStride(), m_TorchListOfConstantInts(stride))) {
      if (isa<Torch::NoneType>(op.getStride().getType()))
        stride = kernelSize;
      else
        return rewriter.notifyMatchFailure(op, "non-const stride");
    }
    if (stride.empty())
      stride = kernelSize;

    if (!matchPattern(op.getPadding(), m_TorchListOfConstantInts(padding)))
      return rewriter.notifyMatchFailure(op, "non-const padding");
    if (!matchPattern(op.getDilation(), m_TorchListOfConstantInts(dilation)))
      return rewriter.notifyMatchFailure(op, "non-const dilation");
    if (!matchPattern(op.getCeilMode(), m_TorchConstantBool(&ceilMode)))
      return rewriter.notifyMatchFailure(op, "non-const ceil_mode");

    // Validate arithmetic inputs to prevent crashes (division by zero)
    // or silent wrong results. Upstream PyTorch validates these for
    // torch.compile graphs, but hand-written MLIR may not.
    // TODO: A 1-element list is valid in PyTorch (broadcast to both spatial
    // dims) but is rejected by the check below. Broadcast size-1 lists to 2
    // first, reusing the broadcastToDim approach from avg_pool2d in
    // Pooling.cpp. The normal compile path pre-normalizes scalars to 2
    // elements, so this only affects explicit 1-element lists.
    if (kernelSize.size() != 2 || stride.size() != 2 ||
        padding.size() != 2 || dilation.size() != 2) {
      op->emitError("max_pool2d: kernel_size, stride, padding, and dilation "
                    "must each have exactly 2 elements.");
      return failure();
    }
    for (int i = 0; i < 2; ++i) {
      if (kernelSize[i] < 1) {
        op->emitError("max_pool2d: kernel_size must be >= 1.");
        return failure();
      }
      if (stride[i] < 1) {
        op->emitError("max_pool2d: stride must be >= 1.");
        return failure();
      }
      if (dilation[i] < 1) {
        op->emitError("max_pool2d: dilation must be >= 1.");
        return failure();
      }
      if (padding[i] < 0) {
        op->emitError("max_pool2d: padding must be >= 0.");
        return failure();
      }
      // Reject padding that equals or exceeds the effective kernel size.
      // With padding >= kernelSpan, the corner window is entirely padding
      // with no real input overlap, producing wrong indices. PyTorch
      // enforces a stricter limit (padding <= kernelSpan / 2) at trace
      // time, but hand-written MLIR bypasses that check. This guard uses
      // the correctness limit: padding < kernelSpan guarantees every window
      // overlaps at least one real input element. Beyond this, corner windows
      // contain only padding (-inf), producing garbage output values and
      // wrong indices.
      int64_t kernelSpanI = dilation[i] * (kernelSize[i] - 1) + 1;
      if (padding[i] >= kernelSpanI) {
        op->emitError("max_pool2d: padding must be less than the effective "
                      "kernel size (dilation * (kernel_size - 1) + 1).");
        return failure();
      }
    }

    // Reject integer types with >= 32 bits when padding is needed.
    Type origDtype = inputTy.getDtype();
    bool isIntType = isa<mlir::IntegerType>(origDtype);
    unsigned origBitCount = isIntType
        ? cast<mlir::IntegerType>(origDtype).getWidth() : 0;
    // The Neuron compiler's ISA validator rejects int64 in Pool instructions
    // (dtype_int64_illegal_check).
    if (isIntType && origBitCount >= 64) {
      op->emitError("max_pool2d: int64 (or wider) integer input is not "
                    "supported on Neuron.");
      return failure();
    }

    // Compute output dimensions using the shared helper.
    auto dimH = computeMaxPool2dWithIndicesOutputDimension(
        H, kernelSize[0], stride[0], padding[0], dilation[0], ceilMode);
    auto dimW = computeMaxPool2dWithIndicesOutputDimension(
        W, kernelSize[1], stride[1], padding[1], dilation[1], ceilMode);
    int64_t outH = dimH.outputSize, outW = dimW.outputSize;
    int64_t extraPadH = dimH.extraPadding, extraPadW = dimW.extraPadding;

    if (outH < 1 || outW < 1) {
      op->emitError("max_pool2d: output size is too small. The kernel is "
                    "larger than the padded input.");
      return failure();
    }

    // Determine whether pre-padding is needed. This accounts for both
    // user-specified padding and any extra asymmetric padding from ceil_mode.
    bool needsPadding = padding[0] > 0 || padding[1] > 0 ||
                        extraPadH > 0 || extraPadW > 0;
    // TODO: Remove this check once the backend compiler fix is merged.
    // Promotion to int64 triggers a Neuron compiler bug with int64 scalar
    // immediates.
    if (needsPadding && isIntType && origBitCount >= 32) {
      op->emitError("max_pool2d: int32 up to int64 integer input with "
                    "padding > 0 or ceil_mode enabled (introducing extra "
                    "padding) is not currently supported on Neuron.");
      return failure();
    }

    // Unsqueeze rank-3 [C, H, W] to rank-4 [1, C, H, W] so the rest of the
    // decomposition only handles rank-4. Done after all validation so no IR
    // is created before an error exit.
    Value zero;
    if (needsUnsqueeze) {
      zero =
          ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0));
      input = AtenUnsqueezeOp::create(
          rewriter, loc,
          inputTy.getWithSizesAndDtype(llvm::ArrayRef<int64_t>{N, C, H, W},
                                       inputTy.getDtype()),
          input, zero);
      inputTy = cast<BaseTensorType>(input.getType());
      inputShape = inputTy.getSizes();
    }

    // Create list values for im2col
    Value kernelSizeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getType<Torch::IntType>()),
        ValueRange{
            ConstantIntOp::create(rewriter, loc,
                                  rewriter.getI64IntegerAttr(kernelSize[0])),
            ConstantIntOp::create(rewriter, loc,
                                  rewriter.getI64IntegerAttr(kernelSize[1]))});
    Value dilationList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getType<Torch::IntType>()),
        ValueRange{
            ConstantIntOp::create(rewriter, loc,
                                  rewriter.getI64IntegerAttr(dilation[0])),
            ConstantIntOp::create(rewriter, loc,
                                  rewriter.getI64IntegerAttr(dilation[1]))});
    // Padding is handled explicitly via AtenConstantPadNdOp below,
    // so pass padding=0 to im2col.
    Value im2colPaddingList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getType<Torch::IntType>()),
        ValueRange{ConstantIntOp::create(
                       rewriter, loc, rewriter.getI64IntegerAttr(0)),
                   ConstantIntOp::create(
                       rewriter, loc, rewriter.getI64IntegerAttr(0))});
    Value strideList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getType<Torch::IntType>()),
        ValueRange{ConstantIntOp::create(rewriter, loc,
                                         rewriter.getI64IntegerAttr(stride[0])),
                   ConstantIntOp::create(
                       rewriter, loc, rewriter.getI64IntegerAttr(stride[1]))});

    // Pre-pad input with a fill value so padding cells never win the
    // argmax for finite inputs. im2col's built-in padding fills with 0.0,
    // which is wrong for maxpool to avoid tying (or having the padding
    // value win).
    const Value falseVal = ConstantBoolOp::create(rewriter, loc, false);
    const Value none = ConstantNoneOp::create(rewriter, loc);
    Value expandedInput = input;
    auto expandedInputTy = inputTy;
    if (needsPadding) {
      Value fillVal;
      Value promotedInput = input;
      auto promotedTy = inputTy;

      if (isa<mlir::FloatType>(origDtype)) {
        // Float types: -inf, no dtype promotion needed.
        // Known limitation: if the input data itself contains -inf, the
        // padding cell can tie with a real value, producing an incorrect
        // argmax index. This is consistent with upstream PyTorch
        // (_max_pool_nd_with_indices in torch/_decomp/decompositions.py).
        fillVal = ConstantFloatOp::create(
            rewriter, loc,
            rewriter.getF64FloatAttr(
                -std::numeric_limits<double>::infinity()));
      } else {
        // Integer types (int8/int16/int32/uint8): promote to wider int
        // to allow a fill value of (original_min - 1), guaranteed below all input data.
        unsigned promotedBitCount = origBitCount < 32 ? 32 : 64;
        Type promotedDtype =
            rewriter.getIntegerType(promotedBitCount, IntegerType::Signed);
        promotedTy = cast<BaseTensorType>(inputTy.getWithSizesAndDtype(
            inputShape, promotedDtype));
        promotedInput = AtenToDtypeOp::create(
            rewriter, loc, promotedTy, input,
            getDtypeIntValueForType(rewriter, loc, promotedDtype),
            /*non_blocking=*/falseVal, /*copy=*/falseVal,
            /*memory_format=*/none);

        int64_t rawFillVal;
        if (origDtype.isUnsignedInteger()) {
          rawFillVal = -1;  // uint min is 0, minus 1
        } else {
          rawFillVal = -(1LL << (origBitCount - 1)) - 1;  // signed min - 1
        }
        fillVal = ConstantIntOp::create(
            rewriter, loc, rewriter.getI64IntegerAttr(rawFillVal));
      }

      int64_t paddedH = H + 2 * padding[0] + extraPadH;
      int64_t paddedW = W + 2 * padding[1] + extraPadW;
      // AtenConstantPadNdOp pad order: [W_left, W_right, H_top, H_bottom]
      SmallVector<Value> padAmounts{
          ConstantIntOp::create(rewriter, loc,
                                rewriter.getI64IntegerAttr(padding[1])),
          ConstantIntOp::create(rewriter, loc,
                                rewriter.getI64IntegerAttr(padding[1] + extraPadW)),
          ConstantIntOp::create(rewriter, loc,
                                rewriter.getI64IntegerAttr(padding[0])),
          ConstantIntOp::create(rewriter, loc,
                                rewriter.getI64IntegerAttr(padding[0] + extraPadH))};
      Value padList = PrimListConstructOp::create(
          rewriter, loc,
          Torch::ListType::get(rewriter.getType<Torch::IntType>()),
          padAmounts);
      expandedInputTy = cast<BaseTensorType>(promotedTy.getWithSizesAndDtype(
          llvm::ArrayRef<int64_t>{N, C, paddedH, paddedW},
          promotedTy.getDtype()));
      expandedInput = AtenConstantPadNdOp::create(
          rewriter, loc, expandedInputTy, promotedInput, padList, fillVal);
    }

    // Use im2col to extract pooling windows: [N, C*kH*kW, outH*outW]
    // im2col padding is set to 0 since we pre-padded above.
    int64_t colSize = C * kernelSize[0] * kernelSize[1];
    auto im2colTy = expandedInputTy.getWithSizesAndDtype(
        llvm::ArrayRef<int64_t>{N, colSize, outH * outW},
        expandedInputTy.getDtype());
    Value columns =
        AtenIm2colOp::create(rewriter, loc, im2colTy, expandedInput,
                             kernelSizeList, dilationList, im2colPaddingList,
                             strideList);

    // Reshape to [N, C, kH*kW, outH*outW]
    SmallVector<Value> reshapeSize{
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(N)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(C)),
        ConstantIntOp::create(
            rewriter, loc,
            rewriter.getI64IntegerAttr(kernelSize[0] * kernelSize[1])),
        ConstantIntOp::create(rewriter, loc,
                              rewriter.getI64IntegerAttr(outH * outW))};
    Value reshapeSizeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getType<Torch::IntType>()),
        reshapeSize);
    auto reshapeTy = expandedInputTy.getWithSizesAndDtype(
        llvm::ArrayRef<int64_t>{N, C, kernelSize[0] * kernelSize[1],
                                outH * outW},
        expandedInputTy.getDtype());
    Value reshaped = AtenReshapeOp::create(rewriter, loc, reshapeTy, columns,
                                           reshapeSizeList);

    // Compute max and argmax along dim=2 (kernel dimension)
    Value dim =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(2));
    Value keepDim = ConstantBoolOp::create(rewriter, loc, false);

    auto maxTy = expandedInputTy.getWithSizesAndDtype(
        llvm::ArrayRef<int64_t>{N, C, outH * outW}, expandedInputTy.getDtype());
    auto idxTy = expandedInputTy.getWithSizesAndDtype(
        llvm::ArrayRef<int64_t>{N, C, outH * outW},
        rewriter.getIntegerType(64, IntegerType::Signed));

    // TODO: AtenMaxDimOp is created twice. Create once and extract both results.
    Value maxResult = AtenMaxDimOp::create(rewriter, loc, maxTy, idxTy,
                                           reshaped, dim, keepDim)
                          .getValues();
    Value windowIndices = AtenMaxDimOp::create(rewriter, loc, maxTy, idxTy,
                                               reshaped, dim, keepDim)
                              .getIndices();

    // Convert window indices to flattened image indices.
    // windowIdx = kh * kW + kw; we compute:
    // h = oh * stride[0] + kh * dilation[0] - padding[0]
    // w = ow * stride[1] + kw * dilation[1] - padding[1]
    // indices = h * W + w
    Value kW = ConstantIntOp::create(rewriter, loc,
                                     rewriter.getI64IntegerAttr(kernelSize[1]));
    Value strideH = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(stride[0]));
    Value strideW = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(stride[1]));
    Value dilationH = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(dilation[0]));
    Value dilationW = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(dilation[1]));
    Value paddingH = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(padding[0]));
    Value paddingW = ConstantIntOp::create(
        rewriter, loc, rewriter.getI64IntegerAttr(padding[1]));
    Value width =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(W));

    // kh = windowIdx // kW, kw = windowIdx % kW
    Value kh = AtenFloorDivideScalarOp::create(rewriter, loc, idxTy,
                                               windowIndices, kW);
    Value kw =
        AtenRemainderScalarOp::create(rewriter, loc, idxTy, windowIndices, kW);

    // Reshape to [N, C, outH, outW] to get output positions
    SmallVector<Value> outSize{
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(N)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(C)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(outH)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(outW))};
    Value outSizeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getType<Torch::IntType>()),
        outSize);
    auto finalIdxTy = expandedInputTy.getWithSizesAndDtype(
        llvm::ArrayRef<int64_t>{N, C, outH, outW},
        rewriter.getIntegerType(64, IntegerType::Signed));

    kh = AtenReshapeOp::create(rewriter, loc, finalIdxTy, kh, outSizeList);
    kw = AtenReshapeOp::create(rewriter, loc, finalIdxTy, kw, outSizeList);

    // Create iota for oh, ow
    Value ohIota = AtenArangeStartStepOp::create(
        rewriter, loc,
        expandedInputTy.getWithSizesAndDtype(
            llvm::ArrayRef<int64_t>{outH},
            rewriter.getIntegerType(64, IntegerType::Signed)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(outH)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)),
        /*dtype=*/ConstantNoneOp::create(rewriter, loc),
        /*layout=*/ConstantNoneOp::create(rewriter, loc),
        /*device=*/ConstantNoneOp::create(rewriter, loc),
        /*pin_memory=*/ConstantNoneOp::create(rewriter, loc));
    Value owIota = AtenArangeStartStepOp::create(
        rewriter, loc,
        expandedInputTy.getWithSizesAndDtype(
            llvm::ArrayRef<int64_t>{outW},
            rewriter.getIntegerType(64, IntegerType::Signed)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(0)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(outW)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)),
        /*dtype=*/ConstantNoneOp::create(rewriter, loc),
        /*layout=*/ConstantNoneOp::create(rewriter, loc),
        /*device=*/ConstantNoneOp::create(rewriter, loc),
        /*pin_memory=*/ConstantNoneOp::create(rewriter, loc));

    // Reshape and broadcast oh, ow to [N, C, outH, outW]
    SmallVector<Value> ohShape{
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(outH)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1))};
    Value ohShapeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getType<Torch::IntType>()),
        ohShape);
    ohIota = AtenReshapeOp::create(
        rewriter, loc,
        expandedInputTy.getWithSizesAndDtype(
            llvm::ArrayRef<int64_t>{1, 1, outH, 1},
            rewriter.getIntegerType(64, IntegerType::Signed)),
        ohIota, ohShapeList);
    ohIota = AtenBroadcastToOp::create(rewriter, loc, finalIdxTy, ohIota,
                                       outSizeList);

    SmallVector<Value> owShape{
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)),
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(outW))};
    Value owShapeList = PrimListConstructOp::create(
        rewriter, loc, Torch::ListType::get(rewriter.getType<Torch::IntType>()),
        owShape);
    owIota = AtenReshapeOp::create(
        rewriter, loc,
        expandedInputTy.getWithSizesAndDtype(
            llvm::ArrayRef<int64_t>{1, 1, 1, outW},
            rewriter.getIntegerType(64, IntegerType::Signed)),
        owIota, owShapeList);
    owIota = AtenBroadcastToOp::create(rewriter, loc, finalIdxTy, owIota,
                                       outSizeList);

    // h = oh * stride[0] + kh * dilation[0] - padding[0]
    // w = ow * stride[1] + kw * dilation[1] - padding[1]
    const Value one =
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    Value khDilated =
        AtenMulScalarOp::create(rewriter, loc, finalIdxTy, kh, dilationH);
    Value kwDilated =
        AtenMulScalarOp::create(rewriter, loc, finalIdxTy, kw, dilationW);

    Value h =
        AtenMulScalarOp::create(rewriter, loc, finalIdxTy, ohIota, strideH);
    h = AtenAddTensorOp::create(rewriter, loc, finalIdxTy, h, khDilated, one);
    h = AtenSubScalarOp::create(rewriter, loc, finalIdxTy, h, paddingH, one);

    Value w =
        AtenMulScalarOp::create(rewriter, loc, finalIdxTy, owIota, strideW);
    w = AtenAddTensorOp::create(rewriter, loc, finalIdxTy, w, kwDilated, one);
    w = AtenSubScalarOp::create(rewriter, loc, finalIdxTy, w, paddingW, one);

    // indices = h * W + w
    Value indices =
        AtenMulScalarOp::create(rewriter, loc, finalIdxTy, h, width);
    indices = AtenAddTensorOp::create(
        rewriter, loc, finalIdxTy, indices, w,
        ConstantIntOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1)));

    // Reshape max output to [N, C, outH, outW]
    auto finalMaxTy = expandedInputTy.getWithSizesAndDtype(
        llvm::ArrayRef<int64_t>{N, C, outH, outW}, expandedInputTy.getDtype());
    Value finalMax = AtenReshapeOp::create(rewriter, loc, finalMaxTy, maxResult,
                                           outSizeList);

    // If we promoted the dtype for padding (e.g. int8 -> int32), cast back
    // to the original dtype for the output.
    if (needsPadding && isIntType) {
      auto origMaxTy = inputTy.getWithSizesAndDtype(
          llvm::ArrayRef<int64_t>{N, C, outH, outW}, origDtype);
      finalMax = AtenToDtypeOp::create(
          rewriter, loc, origMaxTy, finalMax,
          getDtypeIntValueForType(rewriter, loc, origDtype),
          /*non_blocking=*/falseVal, /*copy=*/falseVal,
          /*memory_format=*/none);
    }

    // Squeeze dim 0 back out for rank-3 input: [1, C, outH, outW] ->
    // [C, outH, outW]. squeeze.dim (not squeeze) so a C=1 dim is kept.
    if (needsUnsqueeze) {
      finalMax = AtenSqueezeDimOp::create(
          rewriter, loc,
          expandedInputTy.getWithSizesAndDtype(
              llvm::ArrayRef<int64_t>{C, outH, outW}, origDtype),
          finalMax, zero);
      indices = AtenSqueezeDimOp::create(
          rewriter, loc,
          expandedInputTy.getWithSizesAndDtype(
              llvm::ArrayRef<int64_t>{C, outH, outW},
              rewriter.getIntegerType(64, IntegerType::Signed)),
          indices, zero);
    }

    rewriter.replaceOp(op, {finalMax, indices});
    return success();
  }
};
} // namespace

namespace {
class ConvertTorchToNeuron
    : public impl::ConvertTorchToNeuronBase<ConvertTorchToNeuron> {
public:
  using impl::ConvertTorchToNeuronBase<
      ConvertTorchToNeuron>::ConvertTorchToNeuronBase;
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<stablehlo::StablehloDialect>();
    registry.insert<Torch::TorchDialect>();
    registry.insert<func::FuncDialect>();
    registry.insert<TorchConversion::TorchConversionDialect>();
    TorchConversion::getBackendTypeConversionDependentDialects(registry);
  }

  void runOnOperation() override {
    llvm::CrashRecoveryContext::Enable();
    llvm::CrashRecoveryContext CRC;
    LogicalResult result = failure();

    bool crashed = !CRC.RunSafely([&]() {
      MLIRContext *context = &getContext();
      ConversionTarget target(*context);
      target.addLegalDialect<stablehlo::StablehloDialect, Torch::TorchDialect,
                             func::FuncDialect,
                             TorchConversion::TorchConversionDialect>();

      TypeConverter typeConverter;
      typeConverter.addConversion([](Type type) { return type; });
      TorchConversion::setupBackendTypeConversionForStablehlo(target,
                                                              typeConverter);

      RewritePatternSet patterns(context);
      target.addIllegalOp<Torch::OperatorOp>();
      patterns.add<ConvertNeuronOperatorOp>(typeConverter, context);

      // Custom call kernel lowerings
      target.addIllegalOp<Torch::AtenTopkOp>();
      patterns.add<ConvertNeuronTopkOp>(typeConverter, context);

      target.addIllegalOp<Torch::AtenSortOp>();
      patterns.add<ConvertNeuronSortOp>(typeConverter, context);

      target.addIllegalOp<Torch::AtenSiluOp>();
      patterns.add<ConvertNeuronSiluOp>(typeConverter, context);

      target.addIllegalOp<Torch::AtenErfOp>();
      patterns.add<ConvertNeuronErfOp>(typeConverter, context);

      target.addIllegalOp<Torch::AtenGeluOp>();
      patterns.add<ConvertNeuronGeluOp>(typeConverter, context);
      // Only the exact backward has a custom call.
      target.addDynamicallyLegalOp<Torch::AtenGeluBackwardOp>(
          [](Torch::AtenGeluBackwardOp op) {
            auto approx =
                op.getApproximate().getDefiningOp<Torch::ConstantStrOp>();
            return !approx || approx.getValue() != "none";
          });
      patterns.add<ConvertNeuronGeluBackwardOp>(typeConverter, context);

      // Dynamically legal, unlike its neighbours: see argmaxUsesCustomCall.
      target.addDynamicallyLegalOp<Torch::AtenArgmaxOp>(
          [](Torch::AtenArgmaxOp op) { return !argmaxUsesCustomCall(op); });
      patterns.add<ConvertNeuronArgmaxOp>(typeConverter, context);

      target.addIllegalOp<Torch::AtenQuantizeMxOp>();
      patterns.add<ConvertNeuronQuantizeMxOp>(typeConverter, context);

      // Decomposition patterns:
      // - Static rank-3 and rank-4 shapes are decomposed here via the im2col
      //   lowering (rank-3 is unsqueezed to rank-4 first)
      // - Dynamic spatial dimensions are left legal so they
      //   fall through to the default Torch->Stablehlo decomposition
      target.addDynamicallyLegalOp<Torch::AtenMaxPool2dWithIndicesOp>(
          [](Torch::AtenMaxPool2dWithIndicesOp op) {
            auto inputTy = cast<BaseTensorType>(op.getSelf().getType());
            if (!inputTy.hasSizes())
              return true;
            auto inputShape = inputTy.getSizes();
            auto rank = inputShape.size();
            if (rank != 3 && rank != 4)
              return true;
            return inputShape[rank - 2] == Torch::kUnknownSize ||
                   inputShape[rank - 1] == Torch::kUnknownSize;
          });
      patterns.add<DecomposeAtenMaxPool2dWithIndicesOp>(context);

      result =
          applyPartialConversion(getOperation(), target, std::move(patterns));
    });

    if (crashed || failed(result)) {
      if (crashed)
        getOperation()->emitError()
            << "ConvertTorchToNeuron pass crashed unexpectedly";
      signalPassFailure();
    }
  }
};
} // namespace

// Default pass creation function (required by tablegen)
std::unique_ptr<OperationPass<func::FuncOp>> createConvertTorchToNeuronPass() {
  return std::make_unique<ConvertTorchToNeuron>();
}

} // namespace mlir::torch
