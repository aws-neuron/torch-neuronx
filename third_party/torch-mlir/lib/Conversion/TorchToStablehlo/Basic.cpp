//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "torch-mlir/Conversion/TorchToStablehlo/TorchToStablehlo.h"

#include "PopulatePatterns.h"
#include "Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Shape/IR/Shape.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "torch-mlir/Conversion/TorchToStablehlo/StablehloLegalizeUtils.h"
#include "torch-mlir/Conversion/Utils/Utils.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include "torch-mlir/Dialect/Torch/Utils/TorchUpstream.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"
#include "torch-mlir/Dialect/TorchConversion/IR/TorchConversionOps.h"
#include <cmath>
#include <numeric>
#include <type_traits>

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;
using namespace mlir::torch::torch_to_stablehlo;

LogicalResult broadcastRanks(PatternRewriter &rewriter, Operation *op,
                             mlir::Value &self, mlir::Value &other) {
  auto selfTy = dyn_cast<RankedTensorType>(self.getType());
  auto otherTy = dyn_cast<RankedTensorType>(other.getType());
  auto selfRank = selfTy.getRank();
  auto otherRank = otherTy.getRank();
  if (selfRank == 0 || otherRank == 0)
    return success();
  if (selfRank > otherRank) {
    auto unsqueezeDims =
        llvm::to_vector<4>(llvm::seq<int64_t>(0, selfRank - otherRank));
    auto unsqueezeInfo =
        hlo::unsqueezeTensor(rewriter, op, other, unsqueezeDims);
    if (failed(unsqueezeInfo))
      return failure();
    other = *unsqueezeInfo;
  } else if (otherRank > selfRank) {
    auto unsqueezeDims =
        llvm::to_vector<4>(llvm::seq<int64_t>(0, otherRank - selfRank));
    auto unsqueezeInfo =
        hlo::unsqueezeTensor(rewriter, op, self, unsqueezeDims);
    if (failed(unsqueezeInfo))
      return failure();
    self = *unsqueezeInfo;
  }
  return success();
}

bool skipMultiplyAlpha(Value alphaValue) {
  double doubleValue;
  auto isFloat = matchPattern(alphaValue, m_TorchConstantFloat(&doubleValue));

  int64_t intValue;
  auto isInt = matchPattern(alphaValue, m_TorchConstantInt(&intValue));

  return ((isFloat && doubleValue == 1.0) || (isInt && intValue == 1.0));
}

static FailureOr<Value> getMaxValueOfDtype(Operation *op, Type elementType,
                                           PatternRewriter &rewriter) {
  auto constType = RankedTensorType::get({}, elementType);
  if (isa<mlir::FloatType>(elementType)) {
    auto constAttr = SplatElementsAttr::get(
        constType,
        APFloat::getInf(cast<mlir::FloatType>(elementType).getFloatSemantics(),
                        /*negative=*/false));
    return stablehlo::ConstantOp::create(rewriter, op->getLoc(), constType,
                                         constAttr)
        .getResult();
  }
  if (isa<mlir::IntegerType>(elementType)) {
    auto integerType = cast<mlir::IntegerType>(elementType);
    DenseElementsAttr constAttr;
    if (integerType.isUnsigned()) {
      constAttr = SplatElementsAttr::get(
          constType, APInt::getMaxValue(integerType.getWidth()));
    } else {
      constAttr = SplatElementsAttr::get(
          constType, APInt::getSignedMaxValue(integerType.getWidth()));
    }
    return stablehlo::ConstantOp::create(rewriter, op->getLoc(), constType,
                                         constAttr)
        .getResult();
  }
  return failure();
}

static FailureOr<Value> getMinValueOfDtype(Operation *op, Type elementType,
                                           PatternRewriter &rewriter) {
  auto constType = RankedTensorType::get({}, elementType);
  if (isa<mlir::FloatType>(elementType)) {
    auto constAttr = SplatElementsAttr::get(
        constType,
        APFloat::getInf(cast<mlir::FloatType>(elementType).getFloatSemantics(),
                        /*negative=*/true));
    return stablehlo::ConstantOp::create(rewriter, op->getLoc(), constType,
                                         constAttr)
        .getResult();
  }
  if (isa<mlir::IntegerType>(elementType)) {
    auto integerType = cast<mlir::IntegerType>(elementType);
    DenseElementsAttr constAttr;
    if (integerType.isUnsigned()) {
      constAttr = SplatElementsAttr::get(
          constType, APInt::getMinValue(integerType.getWidth()));
    } else {
      constAttr = SplatElementsAttr::get(
          constType, APInt::getSignedMinValue(integerType.getWidth()));
    }
    return stablehlo::ConstantOp::create(rewriter, op->getLoc(), constType,
                                         constAttr)
        .getResult();
  }
  return failure();
}

// These legalizations are for unary ops.
namespace {
template <typename AtenOpT, typename StablehloOpT>
class ConvertAtenUnaryOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = adaptor.getSelf();
    auto selfType = cast<TensorType>(self.getType());
    if (!selfType) {
      return op.emitError("only Tensor types supported in StableHLO");
    }
    auto outType = cast<TensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));
    // A complex-to-real unary op (e.g. abs) must keep its complex operand.
    // Promoting the complex input to the real output element type discards the
    // imaginary part. Skip the promote so the StableHLO op receives the complex
    // operand and the complex-lowering pattern produces sqrt(re^2 + im^2).
    if (!(isa<mlir::ComplexType>(selfType.getElementType()) &&
          !isa<mlir::ComplexType>(outType.getElementType()))) {
      self = hlo::promoteType(rewriter, op.getLoc(), self,
                              outType.getElementType());
    }
    rewriter.replaceOpWithNewOp<StablehloOpT>(op, outType, self);
    return success();
  }
};
} // namespace

// These legalizations are for unary ops with only for floating point datatypes.
// There is no supported quantized integer mode for these.
namespace {
template <typename AtenOpT, typename StablehloOpT>
class ConvertAtenUnaryFPOnlyOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = adaptor.getSelf();
    auto selfTy = cast<TensorType>(self.getType());

    if (!selfTy)
      return op.emitError("only Tensor types supported in StableHLO");

    if (isa<mlir::FloatType>(selfTy.getElementType())) {
      rewriter.replaceOpWithNewOp<StablehloOpT>(
          op,
          OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
              op.getType()),
          self);
      return success();
    } else {
      return op.emitError(
          "only floating-point datatype legalization supported");
    }
  }
};
} // namespace

// This legalization is for floor, ceil, and round on floating-point data.
// stablehlo floor, ceil, and round_nearest_even lower through an int32
// conversion in neuronx-cc. That conversion clamps a float32 value outside the
// int32 range to +/-2^31. It also returns 2^31 for nan. For |x| >= 2^23 a
// float32 has no fractional bits. The value is already an integer, so floor,
// ceil, and round are the identity. Return the input for those values and for
// nan to avoid the clamp.
namespace {
template <typename AtenOpT, typename StablehloOpT>
class ConvertAtenRoundLikeFPOnlyOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = adaptor.getSelf();
    auto selfTy = dyn_cast<TensorType>(self.getType());
    if (!selfTy)
      return op.emitError("only Tensor types supported in StableHLO");
    if (!isa<mlir::FloatType>(selfTy.getElementType()))
      return op.emitError(
          "only floating-point datatype legalization supported");

    auto loc = op.getLoc();
    auto outTy = cast<TensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));

    Value result = StablehloOpT::create(rewriter, loc, outTy, self);

    // large = |self| >= 2^23
    Value threshold = hlo::getConstantLike(rewriter, loc, 8388608.0, self);
    Value absSelf = stablehlo::AbsOp::create(rewriter, loc, self);
    Value large = stablehlo::CompareOp::create(
        rewriter, loc, absSelf, threshold, stablehlo::ComparisonDirection::GE);
    result = stablehlo::SelectOp::create(rewriter, loc, large, self, result);

    // isNan = self != self. Restore nan, which the clamp turns into 2^31.
    Value isNan = stablehlo::CompareOp::create(
        rewriter, loc, self, self, stablehlo::ComparisonDirection::NE);
    result = stablehlo::SelectOp::create(rewriter, loc, isNan, self, result);

    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

// These legalizations are for unary ops with promoting to floating point
// datatypes.
namespace {
template <typename AtenOpT, typename StablehloOpT>
class ConvertAtenUnaryPromoteToFPOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = adaptor.getSelf();
    auto selfTy = cast<TensorType>(self.getType());
    if (!selfTy)
      return op.emitError("only Tensor types supported in StableHLO");
    auto resultTy = cast<TensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));

    if (isa<mlir::FloatType>(resultTy.getElementType())) {
      Value src = hlo::promoteType(rewriter, op.getLoc(), self,
                                   resultTy.getElementType());
      rewriter.replaceOpWithNewOp<StablehloOpT>(op, resultTy, src);
      return success();
    } else {
      return op.emitError(
          "only result to be floating-point datatype legalization supported");
    }
  }
};
} // namespace

// aten.ones & aten.zeros
// Ref: Error checking based on the Torch to TOSA lowering
namespace {
template <typename AtenOpT, int fillVal>
class ConvertAtenConstPatternOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    auto outType = dyn_cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));

    if (!outType)
      return op.emitError("only Tensor types supported in StableHLO");

    Type outElemTy = outType.getElementType();
    if (!outElemTy.isIntOrFloat())
      return op.emitError(
          "only floating-point or integer datatype legalization supported");

    SmallVector<int64_t> shape;
    if (matchPattern(op.getSize(), m_TorchListOfConstantInts(shape))) {
      // Static path: all shape dims are constant.
      int64_t size = 1;
      for (auto s : shape)
        size *= s;

      SmallVector<int32_t> values(size, fillVal);
      auto constOp =
          hlo::getConstTensor<int32_t>(rewriter, op, values, shape).value();

      rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, outType, constOp);
      return success();
    }

    // Dynamic path: build shape tensor from list elements and broadcast
    // a scalar constant.
    Location loc = op.getLoc();
    SmallVector<Value> shapeListValues;
    if (!getListConstructElements(op.getSize(), shapeListValues))
      return op.emitError("shape must be a list of Scalar values");

    auto i64Type = rewriter.getI64Type();
    auto i64x1Type = RankedTensorType::get({1}, i64Type);

    SmallVector<Value> dimSlices;
    for (Value v : shapeListValues) {
      Value i64Val = torch::TorchConversion::ToI64Op::create(rewriter, loc, v);
      dimSlices.push_back(
          tensor::FromElementsOp::create(rewriter, loc, i64x1Type, i64Val));
    }

    int64_t rank = dimSlices.size();
    Value shapeTensor;
    if (rank == 1) {
      shapeTensor = dimSlices[0];
    } else {
      auto shapeType = RankedTensorType::get({rank}, i64Type);
      shapeTensor = stablehlo::ConcatenateOp::create(
          rewriter, loc, shapeType, dimSlices,
          rewriter.getI64IntegerAttr(0));
    }

    // Create scalar constant with fill value.
    constexpr int64_t fillValue = fillVal;
    auto scalarType = RankedTensorType::get({}, outElemTy);
    Value scalarConst;
    if (auto floatTy = dyn_cast<mlir::FloatType>(outElemTy)) {
      scalarConst = stablehlo::ConstantOp::create(
          rewriter, loc, scalarType,
          DenseElementsAttr::get(
              scalarType,
              APFloat(floatTy.getFloatSemantics(), fillValue)));
    } else {
      scalarConst = stablehlo::ConstantOp::create(
          rewriter, loc, scalarType,
          DenseElementsAttr::get(
              scalarType,
              APInt(cast<IntegerType>(outElemTy).getWidth(), fillValue)));
    }

    Value result = stablehlo::DynamicBroadcastInDimOp::create(
        rewriter, loc, outType, scalarConst, shapeTensor,
        rewriter.getDenseI64ArrayAttr({}));
    rewriter.replaceOp(op, result);
    return success();
  }
};

} // namespace

namespace {
// Casts a tensor of exactly one element to an elemental type.
// Many codes borrowed from
// `lib/Conversion/TorchToLinalg/TensorScalarInterop.cpp`
template <typename AtenOpT>
class ConvertAtenTensorToScalarLikeOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getA().getType());
    if (!inputType)
      op.emitError("only Tensor types supported in StableHLO");

    Location loc = op.getLoc();
    Value input = adaptor.getA();
    SmallVector<Value> inputSizes = getTensorSizes(rewriter, loc, input);
    int64_t inputRank = inputSizes.size();
    Type inputDtype = cast<BaseTensorType>(op.getA().getType()).getDtype();

    Value constantOne =
        arith::ConstantOp::create(rewriter, loc, rewriter.getI64IntegerAttr(1));
    for (int64_t i = 0; i < inputRank; i++)
      checkDimEqualHelper(rewriter, loc, inputSizes[i], constantOne);

    // handle unsigned interger
    if (inputType.getElementType().isUnsignedInteger()) {
      input = stablehlo::ConvertOp::create(
          rewriter, loc, input,
          rewriter.getIntegerType(
              inputType.getElementType().getIntOrFloatBitWidth()));
    }

    Value constantZero =
        arith::ConstantOp::create(rewriter, loc, rewriter.getIndexAttr(0));
    SmallVector<Value> indices(inputRank, constantZero);
    Value result = tensor::ExtractOp::create(rewriter, loc, input, indices);
    Type resultType =
        this->getTypeConverter()->convertType(op->getResult(0).getType());
    rewriter.replaceOp(
        op,
        convertScalarToDtype(rewriter, loc, result, resultType, inputDtype,
                             /*srcOriginalDtype=*/inputType.getElementType()));
    return success();
  }
};
} // namespace

// The binary broadcast patterns
namespace {
template <typename AtenOpT, typename ChloOpT>
class ConvertAtenBinaryBroadcastOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getSelf();
    auto lhsTy = cast<TensorType>(lhs.getType());
    Value rhs = adaptor.getOther();
    auto rhsTy = cast<TensorType>(rhs.getType());

    if (!lhsTy || !rhsTy)
      return op.emitError("only Tensor types supported");

    auto outTy = cast<TensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));

    lhs = hlo::promoteType(rewriter, op.getLoc(), lhs, outTy.getElementType());
    rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, outTy.getElementType());

    rewriter.replaceOpWithNewOp<ChloOpT>(op, outTy, lhs, rhs,
                                         /*broadcast_attr*/ nullptr);
    return success();
  }
};
} // namespace

// These binary op legalizations are specific to add/sub which have an
// alpha multiplier.
namespace {
template <typename AtenOpT, typename ChloOpT>
class ConvertAtenAddSubOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getSelf();
    RankedTensorType lhsType = dyn_cast<RankedTensorType>(lhs.getType());
    Value rhs = adaptor.getOther();
    RankedTensorType rhsType = dyn_cast<RankedTensorType>(rhs.getType());

    if (!lhsType)
      return op.emitError("only Tensor types supported in StableHLO");

    TensorType outType = cast<TensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));

    Type outElemTy = outType.getElementType();
    if (!outElemTy.isIntOrFloat()) {
      return op.emitError(
          "only floating-point or integer datatype legalization supported");
    }

    if (!rhsType) {
      rhs = hlo::scalarToStablehloTensor(rewriter, op, adaptor.getOther(),
                                         outElemTy);
      if (isa<AtenRsubScalarOp>(op)) {
        std::swap(lhs, rhs);
      }
    }

    lhs = hlo::promoteType(rewriter, op.getLoc(), lhs, outElemTy);
    rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, outElemTy);

    if (!skipMultiplyAlpha(op.getAlpha())) {
      Value alpha = hlo::scalarToStablehloTensor(rewriter, op,
                                                 adaptor.getAlpha(), outElemTy);
      DenseI64ArrayAttr bcastDimensions;
      rhs = chlo::BroadcastMulOp::create(rewriter, op->getLoc(), rhs, alpha,
                                         bcastDimensions);
    }

    DenseI64ArrayAttr bcastDimensions;
    rewriter.replaceOpWithNewOp<ChloOpT>(op, outType, lhs, rhs,
                                         bcastDimensions);
    return success();
  }
};
} // namespace

// Exact float floor(lhs/rhs), matching CPU's div(floor): floor = (x - fmod(x,y))/y, minus 1
// when the remainder and divisor have opposite signs. x - fmod(x,y) is an exact multiple of
// y, so the divide is exact -- recovering the boundary integer a naive floor(x/y) misses.
// fp16/bf16 compute in fp32 and downcast the (integer) floor once. Float-only.
static Value emitExactFloatFloor(ConversionPatternRewriter &rewriter, Location loc,
                                 Value lhs, Value rhs, TensorType outType) {
  DenseI64ArrayAttr bcast;
  bool upcast = outType.getElementType().getIntOrFloatBitWidth() < 32;
  Type elemTy = upcast ? rewriter.getF32Type() : outType.getElementType();
  auto ty = cast<TensorType>(outType.clone(elemTy));
  if (upcast) {
    lhs = stablehlo::ConvertOp::create(
        rewriter, loc, cast<TensorType>(lhs.getType()).clone(elemTy), lhs);
    rhs = stablehlo::ConvertOp::create(
        rewriter, loc, cast<TensorType>(rhs.getType()).clone(elemTy), rhs);
  }
  auto i1Ty = ty.clone(rewriter.getI1Type());
  chlo::ComparisonTypeAttr cmpTy;
  auto lt = chlo::ComparisonDirectionAttr::get(rewriter.getContext(),
                                               chlo::ComparisonDirection::LT);
  auto ge = chlo::ComparisonDirectionAttr::get(rewriter.getContext(),
                                               chlo::ComparisonDirection::GE);
  auto ne = chlo::ComparisonDirectionAttr::get(rewriter.getContext(),
                                               chlo::ComparisonDirection::NE);
  Value mod = chlo::BroadcastRemOp::create(rewriter, loc, ty, lhs, rhs, bcast);
  Value numer = chlo::BroadcastSubOp::create(rewriter, loc, ty, lhs, mod, bcast);
  // (x - fmod(x,y))/y is the exact trunc(x/y). The exact-boundary correction is valid only
  // for finite, in-range operands: |x|,|y|,|quotient| < 2**24 keeps the fmod remainder and
  // that quotient exact, and excludes inf/nan (whose abs compares false). Everywhere else
  // fall back to the naive floor(x/y), which is what upstream/IEEE gives for inf/nan, a zero
  // or infinite divisor, and large magnitudes.
  Value divRaw = chlo::BroadcastDivOp::create(rewriter, loc, ty, numer, rhs, bcast);
  Value zero = hlo::getConstantLike(rewriter, loc, 0.0, divRaw);
  Value one = hlo::getConstantLike(rewriter, loc, 1.0, divRaw);
  Value c = hlo::getConstantLike(rewriter, loc, 16777216.0, divRaw);
  Value inRangeX = chlo::BroadcastCompareOp::create(
      rewriter, loc, i1Ty, stablehlo::AbsOp::create(rewriter, loc, lhs), c, bcast, lt, cmpTy);
  Value inRangeY = chlo::BroadcastCompareOp::create(
      rewriter, loc, i1Ty, stablehlo::AbsOp::create(rewriter, loc, rhs), c, bcast, lt, cmpTy);
  Value inRangeQ = chlo::BroadcastCompareOp::create(
      rewriter, loc, i1Ty, stablehlo::AbsOp::create(rewriter, loc, divRaw), c, bcast, lt, cmpTy);
  Value safe = stablehlo::AndOp::create(
      rewriter, loc, stablehlo::AndOp::create(rewriter, loc, inRangeX, inRangeY), inRangeQ);

  // A bare stablehlo.round/floor lets neuronx-cc fold it into a saturating float->int cast that
  // clamps |x| >= 2**31 to 2**31 (NCC-9323). Guard both exactly as aten::round/floor decompose:
  // for |x| >= 2**23 (already integral) or nan, return the input unchanged so that cast never
  // forms. Applied to the exact-path round and to the naive floor below.
  Value integral = hlo::getConstantLike(rewriter, loc, 8388608.0, divRaw); // 2**23
  auto guardIntegral = [&](Value in, Value rounded) -> Value {
    Value big = chlo::BroadcastCompareOp::create(
        rewriter, loc, i1Ty, stablehlo::AbsOp::create(rewriter, loc, in), integral, bcast, ge,
        cmpTy);
    rounded = stablehlo::SelectOp::create(rewriter, loc, big, in, rounded);
    Value isNan = chlo::BroadcastCompareOp::create(rewriter, loc, i1Ty, in, in, bcast, ne, cmpTy);
    return stablehlo::SelectOp::create(rewriter, loc, isNan, in, rounded);
  };

  // Snap the (in-range) quotient to its exact integer. Clamp out-of-range operands to 0 first so
  // the round only ever sees finite, in-range values.
  Value divSafe = stablehlo::SelectOp::create(rewriter, loc, safe, divRaw, zero);
  Value q = guardIntegral(divSafe, stablehlo::RoundNearestEvenOp::create(rewriter, loc, divSafe));
  // floor and trunc differ by 1 exactly when the remainder and divisor have opposite signs,
  // i.e. mod*y < 0 (which also implies mod != 0).
  Value prod = chlo::BroadcastMulOp::create(rewriter, loc, ty, mod, rhs, bcast);
  Value adjust = chlo::BroadcastCompareOp::create(rewriter, loc, i1Ty, prod, zero, bcast, lt, cmpTy);
  Value exact = stablehlo::SelectOp::create(
      rewriter, loc, adjust, stablehlo::SubtractOp::create(rewriter, loc, q, one), q);
  // naive floor(x/y) for out-of-range/inf/nan operands -- what upstream/IEEE gives there.
  Value naiveQ = chlo::BroadcastDivOp::create(rewriter, loc, ty, lhs, rhs, bcast);
  Value naive = guardIntegral(naiveQ, stablehlo::FloorOp::create(rewriter, loc, naiveQ));
  Value floordiv = stablehlo::SelectOp::create(rewriter, loc, safe, exact, naive);
  return upcast ? stablehlo::ConvertOp::create(rewriter, loc, outType, floordiv).getResult()
                : floordiv;
}

// Binary op legalizations for Mul/Div variants.
namespace {
template <typename AtenOpT, typename ChloOpT>
class ConvertAtenMulDivOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getSelf();
    auto lhsType = dyn_cast<TensorType>(lhs.getType());
    Value rhs = adaptor.getOther();
    TensorType rhsType = dyn_cast<TensorType>(rhs.getType());

    if (!lhsType)
      return op.emitError("only Tensor types supported in StableHLO");

    auto outType = cast<TensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));

    Type outElemTy = outType.getElementType();
    if (!outElemTy.isIntOrFloat() && !isa<ComplexType>(outElemTy)) {
      return op.emitError("only floating-point, integer, or complex datatype "
                          "legalization supported");
    }

    if constexpr (std::is_same<AtenOpT, AtenSquareOp>()) {
      rhs = lhs;
    } else {
      if (!rhsType) {
        rhs = hlo::scalarToStablehloTensor(rewriter, op, adaptor.getOther(),
                                           outElemTy);
      }
    }
    DenseI64ArrayAttr bcastDimensions;
    lhs = hlo::promoteType(rewriter, op.getLoc(), lhs, outElemTy);
    rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, outElemTy);
    auto loc = op.getLoc();
    Value result =
        ChloOpT::create(rewriter, loc, outType, lhs, rhs, bcastDimensions);

    if constexpr (!std::is_same<AtenDivTensorModeOp, AtenOpT>() &&
                  !std::is_same<AtenDivScalarModeOp, AtenOpT>()) {
      rewriter.replaceOp(op, result);
      return success();
    }

    auto tensorOp = dyn_cast<AtenDivTensorModeOp>(op.getOperation());
    auto opRoundingMode =
        tensorOp
            ? tensorOp.getRoundingMode()
            : cast<AtenDivScalarModeOp>(op.getOperation()).getRoundingMode();

    // rounding_mode=None means plain division with no rounding applied.
    if (isa<Torch::NoneType>(opRoundingMode.getType())) {
      rewriter.replaceOp(op, result);
      return success();
    }

    std::string roundingMode;
    if (!matchPattern(opRoundingMode, m_TorchConstantStr(roundingMode))) {
      return rewriter.notifyMatchFailure(
          op, "only support constant str rounding mode");
    }

    // if trunc and int, do nothing
    if (roundingMode == "trunc" && isa<mlir::FloatType>(outElemTy)) {
      // "trunc" - rounds the results of the division towards zero. Equivalent
      // to C-style integer division.
      auto sign = stablehlo::SignOp::create(rewriter, loc, result);
      auto abs = stablehlo::AbsOp::create(rewriter, loc, result);
      auto floor = stablehlo::FloorOp::create(rewriter, loc, abs);
      result = stablehlo::MulOp::create(rewriter, loc, sign, floor).getResult();
    }
    if (roundingMode == "floor") {
      // "floor" - rounds the results of the division down. Equivalent to
      // floor division in Python (the // operator)
      if (isa<mlir::FloatType>(outElemTy)) {
        // fp16/bf16/fp32 get the exact-boundary correction; fp64 keeps the naive floor
        // (already precise, and the correction's ops are unsupported for fp64 on Neuron).
        if (outElemTy.getIntOrFloatBitWidth() <= 32)
          result = emitExactFloatFloor(rewriter, loc, lhs, rhs, outType);
        else
          result = stablehlo::FloorOp::create(rewriter, loc, result);
      } else if (!outElemTy.isUnsignedInteger()) {
        // Signed-integer floor division, computed in the integer domain.
        //
        // Promoting the operands to float first (the previous behaviour) is
        // lossy for int64: f64 autocasts to f32 on Neuron, so the i64 -> f32
        // convert drops the high word and the 24-bit mantissa cannot hold the
        // value. floor_divide then returned 0 for any |operand| >= 2**32, e.g.
        // floor_divide(INT_MIN, -1) == 0.
        //
        // `result` already holds the truncating integer quotient. Turn trunc
        // into floor: subtract 1 when the remainder is non-zero and its sign
        // differs from the divisor's (i.e. the true quotient was negative and
        // got truncated towards zero).
        DenseI64ArrayAttr bcast;
        chlo::ComparisonTypeAttr cmpTy;
        auto ne = chlo::ComparisonDirectionAttr::get(
            rewriter.getContext(), chlo::ComparisonDirection::NE);
        auto lt = chlo::ComparisonDirectionAttr::get(
            rewriter.getContext(), chlo::ComparisonDirection::LT);
        auto i1Ty = cast<TensorType>(outType.clone(rewriter.getI1Type()));

        Value rem =
            chlo::BroadcastRemOp::create(rewriter, loc, outType, lhs, rhs, bcast);
        Value zero = stablehlo::ConstantOp::create(
            rewriter, loc,
            DenseElementsAttr::get(
                cast<ShapedType>(outType),
                APInt(cast<IntegerType>(outElemTy).getWidth(), 0)));
        Value one = stablehlo::ConstantOp::create(
            rewriter, loc,
            DenseElementsAttr::get(
                cast<ShapedType>(outType),
                APInt(cast<IntegerType>(outElemTy).getWidth(), 1)));
        Value remNonZero = chlo::BroadcastCompareOp::create(
            rewriter, loc, i1Ty, rem, zero, bcast, ne, cmpTy);
        Value remNeg = chlo::BroadcastCompareOp::create(rewriter, loc, i1Ty, rem,
                                                        zero, bcast, lt, cmpTy);
        Value rhsNeg = chlo::BroadcastCompareOp::create(rewriter, loc, i1Ty, rhs,
                                                        zero, bcast, lt, cmpTy);
        Value signsDiffer =
            stablehlo::XorOp::create(rewriter, loc, remNeg, rhsNeg);
        Value needAdjust =
            stablehlo::AndOp::create(rewriter, loc, remNonZero, signsDiffer);
        Value quotMinusOne =
            stablehlo::SubtractOp::create(rewriter, loc, result, one);
        result = stablehlo::SelectOp::create(rewriter, loc, needAdjust,
                                            quotMinusOne, result)
                     .getResult();

        // INT_MIN / -1 is the one signed-division overflow. The true quotient
        // 2**(w-1) is not representable; PyTorch (like C) wraps to INT_MIN,
        // while the device divide saturates to INT_MAX. Select INT_MIN back.
        unsigned width = cast<IntegerType>(outElemTy).getWidth();
        auto eq = chlo::ComparisonDirectionAttr::get(
            rewriter.getContext(), chlo::ComparisonDirection::EQ);
        Value intMin = stablehlo::ConstantOp::create(
            rewriter, loc,
            DenseElementsAttr::get(cast<ShapedType>(outType),
                                   APInt::getSignedMinValue(width)));
        Value negOne = stablehlo::ConstantOp::create(
            rewriter, loc,
            DenseElementsAttr::get(cast<ShapedType>(outType),
                                   APInt::getAllOnes(width)));
        Value lhsIsIntMin = chlo::BroadcastCompareOp::create(
            rewriter, loc, i1Ty, lhs, intMin, bcast, eq, cmpTy);
        Value rhsIsNegOne = chlo::BroadcastCompareOp::create(
            rewriter, loc, i1Ty, rhs, negOne, bcast, eq, cmpTy);
        Value overflow =
            stablehlo::AndOp::create(rewriter, loc, lhsIsIntMin, rhsIsNegOne);
        result =
            stablehlo::SelectOp::create(rewriter, loc, overflow, intMin, result)
                .getResult();
      }
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};
} // namespace

// Binary op legalizations for comparator ops.
namespace {
template <typename AtenOpT>
class ConvertAtenCompareOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getSelf();
    Value rhs = adaptor.getOther();
    RankedTensorType lhsTy = dyn_cast<RankedTensorType>(lhs.getType());
    RankedTensorType rhsTy = dyn_cast<RankedTensorType>(rhs.getType());

    if (!lhsTy) {
      return op.emitError("only Tensor types supported in StableHLO");
    }
    bool isRhsScalar = false;
    if (!rhsTy) {
      rhs = hlo::scalarToStablehloTensor(rewriter, op, adaptor.getOther(),
                                         rhs.getType());
      rhsTy = dyn_cast<RankedTensorType>(rhs.getType());
      isRhsScalar = true;
    }

    auto outType = cast<RankedTensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));

    Type lhsElemTy = lhsTy.getElementType();
    Type rhsElemTy = rhsTy.getElementType();
    if (!lhsElemTy.isIntOrFloat() || !rhsElemTy.isIntOrFloat()) {
      return op.emitError(
          "only floating-point or integer datatype legalization supported");
    }

    if (isa<mlir::IntegerType>(lhsElemTy) && isa<mlir::FloatType>(rhsElemTy)) {
      // torch.lt(x_int, 1.1) use fp32 as compute type
      // torch.lt(x_int, y_float) use y's float type as compute type
      Type promoteTo = isRhsScalar ? rewriter.getF32Type() : rhsElemTy;
      lhs = hlo::promoteType(rewriter, op.getLoc(), lhs, promoteTo);
      rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, promoteTo);
    } else if (isa<mlir::FloatType>(lhsElemTy) &&
               isa<mlir::IntegerType>(rhsElemTy)) {
      // always use lhs's float type as compute type
      rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, lhsElemTy);
    } else {
      if (isRhsScalar) {
        // torch.lt(x_float, 1.1) use x's float type as compute type
        // torch.lt(x_int, 1) use x's int type as compute type
        rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, lhsElemTy);
      } else {
        // torch.lt(x_float, y_float) use higher bitwidth as compute type
        Type promoteTo = lhsElemTy.getIntOrFloatBitWidth() >
                                 rhsElemTy.getIntOrFloatBitWidth()
                             ? lhsElemTy
                             : rhsElemTy;
        lhs = hlo::promoteType(rewriter, op.getLoc(), lhs, promoteTo);
        rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, promoteTo);
      }
    }
    lhsElemTy = dyn_cast<RankedTensorType>(lhs.getType()).getElementType();

    chlo::ComparisonTypeAttr compareTypeAttr;
    chlo::ComparisonDirectionAttr compareDirectionAttr;

    if (isa<mlir::FloatType>(lhsElemTy)) {
      compareTypeAttr = chlo::ComparisonTypeAttr::get(
          op->getContext(), chlo::ComparisonType::FLOAT);
    } else if (isa<mlir::IntegerType>(lhsElemTy)) {
      auto intType = cast<mlir::IntegerType>(lhsElemTy);
      if (intType.getWidth() == 1 || intType.isUnsigned()) {
        compareTypeAttr = chlo::ComparisonTypeAttr::get(
            op->getContext(), chlo::ComparisonType::UNSIGNED);
      } else {
        compareTypeAttr = chlo::ComparisonTypeAttr::get(
            op->getContext(), chlo::ComparisonType::SIGNED);
      }
    }

    if constexpr (std::is_same<AtenOpT, AtenLtTensorOp>() ||
                  std::is_same<AtenOpT, AtenLtScalarOp>()) {
      compareDirectionAttr = chlo::ComparisonDirectionAttr::get(
          op->getContext(), chlo::ComparisonDirection::LT);
    } else if constexpr (std::is_same<AtenOpT, AtenGtTensorOp>() ||
                         std::is_same<AtenOpT, AtenGtScalarOp>()) {
      compareDirectionAttr = chlo::ComparisonDirectionAttr::get(
          op->getContext(), chlo::ComparisonDirection::GT);
    } else if constexpr (std::is_same<AtenOpT, AtenGeTensorOp>() ||
                         std::is_same<AtenOpT, AtenGeScalarOp>()) {
      compareDirectionAttr = chlo::ComparisonDirectionAttr::get(
          op->getContext(), chlo::ComparisonDirection::GE);
    } else if constexpr (std::is_same<AtenOpT, AtenEqTensorOp>() ||
                         std::is_same<AtenOpT, AtenEqScalarOp>()) {
      compareDirectionAttr = chlo::ComparisonDirectionAttr::get(
          op->getContext(), chlo::ComparisonDirection::EQ);
    } else if constexpr (std::is_same<AtenOpT, AtenNeTensorOp>() ||
                         std::is_same<AtenOpT, AtenNeScalarOp>()) {
      compareDirectionAttr = chlo::ComparisonDirectionAttr::get(
          op->getContext(), chlo::ComparisonDirection::NE);
    } else if constexpr (std::is_same<AtenOpT, AtenLtTensorOp>() ||
                         std::is_same<AtenOpT, AtenLtScalarOp>()) {
      compareDirectionAttr = chlo::ComparisonDirectionAttr::get(
          op->getContext(), chlo::ComparisonDirection::LT);
    } else if constexpr (std::is_same<AtenOpT, AtenLeTensorOp>() ||
                         std::is_same<AtenOpT, AtenLeScalarOp>()) {
      compareDirectionAttr = chlo::ComparisonDirectionAttr::get(
          op->getContext(), chlo::ComparisonDirection::LE);
    } else {
      return op.emitError("operator haven't been supported");
    }
    DenseI64ArrayAttr bcastDimensions;
    rewriter.replaceOpWithNewOp<chlo::BroadcastCompareOp>(
        op, outType, lhs, rhs, bcastDimensions, compareDirectionAttr,
        compareTypeAttr);
    return success();
  }
};
} // namespace

// Binary op legalizations for Logical And/Or/Xor.
namespace {
template <typename AtenOpT, typename ChloOpT>
class ConvertAtenLogicalBinaryOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;

  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value lhs = adaptor.getSelf();
    Value rhs = adaptor.getOther();

    RankedTensorType lhsTy = dyn_cast<RankedTensorType>(lhs.getType());
    RankedTensorType rhsTy = dyn_cast<RankedTensorType>(rhs.getType());

    if (!lhsTy)
      return op.emitError("lhs must be a ranked tensor type");

    TensorType outType = cast<TensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));
    Type outElemTy = outType.getElementType();
    lhs = hlo::promoteType(rewriter, op.getLoc(), lhs, outElemTy);
    if (!rhsTy) {
      rhs = hlo::scalarToStablehloTensor(rewriter, op, rhs, outElemTy);
    }
    rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, outElemTy);

    DenseI64ArrayAttr bcastDimensions;
    rewriter.replaceOpWithNewOp<ChloOpT>(op, outType, lhs, rhs,
                                         bcastDimensions);
    return success();
  }
};
} // namespace

// AtenTransposeIntOp
namespace {
class ConvertAtenTransposeIntOp
    : public OpConversionPattern<AtenTransposeIntOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(AtenTransposeIntOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value self = adaptor.getSelf();
    int64_t dim0;
    if (!matchPattern(op.getDim0(), m_TorchConstantInt(&dim0))) {
      return rewriter.notifyMatchFailure(op, "dim0 must be constant");
    }
    int64_t dim1;
    if (!matchPattern(op.getDim1(), m_TorchConstantInt(&dim1))) {
      return rewriter.notifyMatchFailure(op, "dim1 must be constant");
    }

    auto inType = cast<RankedTensorType>(self.getType());
    auto inputRank = inType.getRank();
    auto outType = cast<RankedTensorType>(
        getTypeConverter()->convertType(op->getResult(0).getType()));

    dim0 = toPositiveDim(dim0, inputRank);
    if (!isValidDim(dim0, inputRank)) {
      return rewriter.notifyMatchFailure(op, "dim0 out of range");
    }
    dim1 = toPositiveDim(dim1, inputRank);
    if (!isValidDim(dim1, inputRank)) {
      return rewriter.notifyMatchFailure(op, "dim1 out of range");
    }

    SmallVector<int64_t> permValues(inputRank);
    std::iota(std::begin(permValues), std::end(permValues), 0);
    std::swap(permValues[dim0], permValues[dim1]);
    rewriter.replaceOpWithNewOp<stablehlo::TransposeOp>(op, outType, self,
                                                        permValues);
    return success();
  }
};
} // namespace

// AtenToDtypeOp
template <>
LogicalResult ConvertAtenOp<AtenToDtypeOp>::matchAndRewrite(
    AtenToDtypeOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value self = adaptor.getSelf();
  auto outType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, outType, self);
  return success();
}

template <>
LogicalResult ConvertAtenOp<AtenSizeIntOp>::matchAndRewrite(
    AtenSizeIntOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  // Not a tensor type.
  auto selfType = dyn_cast<TensorType>(adaptor.getSelf().getType());
  if (!selfType)
    return op.emitError("only tensor types are currently supported");

  Value dim;
  int64_t dimInt;
  if (matchPattern(op.getDim(), m_TorchConstantInt(&dimInt))) {
    dimInt = toPositiveDim(dimInt, selfType.getRank());
    if (!isValidDim(dimInt, selfType.getRank()))
      return rewriter.notifyMatchFailure(op, "dim is statically invalid");
    dim = arith::ConstantIndexOp::create(rewriter, op.getLoc(), dimInt);
  } else {
    Value inputRank = arith::ConstantOp::create(
        rewriter, op.getLoc(), rewriter.getI64IntegerAttr(selfType.getRank()));
    dim = toPositiveDimDynamic(rewriter, op.getLoc(), adaptor.getDim(),
                               inputRank);
    dim = arith::IndexCastOp::create(rewriter, op.getLoc(),
                                     rewriter.getIndexType(), dim);
  }

  auto dimSize = tensor::DimOp::create(
      rewriter, op.getLoc(), rewriter.getIndexType(), adaptor.getSelf(), dim);

  rewriter.replaceOpWithNewOp<arith::IndexCastOp>(
      op, getTypeConverter()->convertType(op.getType()), dimSize);

  return success();
}

template <>
LogicalResult ConvertAtenOp<AtenWhereSelfOp>::matchAndRewrite(
    AtenWhereSelfOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value self = adaptor.getSelf();
  Value cond = adaptor.getCondition();
  Value other = adaptor.getOther();

  auto outType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  // promote self and other types
  self =
      hlo::promoteType(rewriter, op.getLoc(), self, outType.getElementType());
  other =
      hlo::promoteType(rewriter, op.getLoc(), other, outType.getElementType());

  if (failed(broadcastRanks(rewriter, op, self, cond)))
    return op.emitError("failed broadcast self and condition ranks");

  if (failed(broadcastRanks(rewriter, op, other, cond)))
    return op.emitError("failed broadcast other and condition ranks");

  rewriter.replaceOpWithNewOp<chlo::BroadcastSelectOp>(
      op, getTypeConverter()->convertType(op.getType()),
      ArrayRef<Value>{cond, self, other});
  return success();
}

// AtenLgammaOp
// chlo.lgamma uses a Lanczos sum. Near the roots x = 1 and x = 2 the terms are
// about 5 and cancel to about 0, so the relative error is unbounded. On
// [0.75, 2.5] use a Taylor series (Abramowitz and Stegun 6.1.33):
//   lgamma(1 + e) = -gamma e + sum_{k>=2} (-1)^k zeta(k) e^k / k
//   lgamma(2 + e) = (1 - gamma) e + sum_{k>=2} (-1)^k (zeta(k) - 1) e^k / k
// Each series is proportional to e, so it keeps the relative accuracy. Do not
// use log1p to get one series from the other: Neuron log1p is not accurate for
// a small argument.
template <>
LogicalResult ConvertAtenOp<AtenLgammaOp>::matchAndRewrite(
    AtenLgammaOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  auto outTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  if (!isa<mlir::FloatType>(outTy.getElementType()))
    return op.emitError(
        "only result to be floating-point datatype legalization supported");

  Value x = hlo::promoteType(rewriter, loc, adaptor.getSelf(),
                             outTy.getElementType());
  // Evaluate in at least f32. chlo.lgamma also upcasts internally.
  bool upcast = outTy.getElementType().getIntOrFloatBitWidth() < 32;
  if (upcast)
    x = hlo::promoteType(rewriter, loc, x, rewriter.getF32Type());

  Value lanczos = chlo::LgammaOp::create(rewriter, loc, x);

  // Coefficients of e^1 ... e^16 for the series about 1 and about 2.
  static constexpr double kCoeffsAboutOne[] = {
      -5.77215664901532866e-01, 8.22467033424113203e-01,
      -4.00685634386531264e-01, 2.70580808427784536e-01,
      -2.07385551028674009e-01, 1.69557176997408188e-01,
      -1.44049896768846108e-01, 1.25509669524743045e-01,
      -1.11334265869564686e-01, 1.00099457512781820e-01,
      -9.09540171458290414e-02, 8.33538405461090037e-02,
      -7.69325164113521948e-02, 7.14329462953613298e-02,
      -6.66687058824204648e-02, 6.25009551412130382e-02};
  static constexpr double kCoeffsAboutTwo[] = {
      4.22784335098467134e-01,  3.22467033424113218e-01,
      -6.73523010531979355e-02, 2.05808084277845429e-02,
      -7.38555102867398568e-03, 2.89051033074152336e-03,
      -1.19275391170326102e-03, 5.09669524743042450e-04,
      -2.23154758453579359e-04, 9.94575127818085310e-05,
      -4.49262367381331420e-05, 2.05072127756706945e-05,
      -9.43948827526839502e-06, 4.37486678990748733e-06,
      -2.03921575380136619e-06, 9.55141213040741935e-07};
  auto cst = [&](double v) {
    return hlo::getConstantLike(rewriter, loc, v, x);
  };
  auto cmp = [&](Value a, double b, stablehlo::ComparisonDirection dir) {
    return stablehlo::CompareOp::create(rewriter, loc, a, cst(b), dir);
  };
  auto series = [&](ArrayRef<double> coeffs, double center) {
    Value e = stablehlo::SubtractOp::create(rewriter, loc, x, cst(center));
    Value poly = cst(coeffs.back());
    for (double c : llvm::reverse(coeffs.drop_back()))
      poly = stablehlo::AddOp::create(
          rewriter, loc, stablehlo::MulOp::create(rewriter, loc, poly, e),
          cst(c));
    return stablehlo::MulOp::create(rewriter, loc, poly, e);
  };

  // Use the series about 1 on [0.75, 1.25), about 2 on [1.25, 2.5].
  Value aboveOne = cmp(x, 1.25, stablehlo::ComparisonDirection::GE);
  Value nearRoot = stablehlo::SelectOp::create(rewriter, loc, aboveOne,
                                               series(kCoeffsAboutTwo, 2.0),
                                               series(kCoeffsAboutOne, 1.0));
  // At x = 1 the series is -0.577 * (+0) = -0.0. Return +0.0 at both roots,
  // as ATen does.
  Value atRoot = stablehlo::OrOp::create(
      rewriter, loc, cmp(x, 1.0, stablehlo::ComparisonDirection::EQ),
      cmp(x, 2.0, stablehlo::ComparisonDirection::EQ));
  nearRoot =
      stablehlo::SelectOp::create(rewriter, loc, atRoot, cst(0.0), nearRoot);
  Value inRange = stablehlo::AndOp::create(
      rewriter, loc, cmp(x, 0.75, stablehlo::ComparisonDirection::GE),
      cmp(x, 2.5, stablehlo::ComparisonDirection::LE));
  Value result =
      stablehlo::SelectOp::create(rewriter, loc, inRange, nearRoot, lanczos);
  if (upcast)
    result = hlo::promoteType(rewriter, loc, result, outTy.getElementType());
  rewriter.replaceOp(op, result);
  return success();
}

// AtenBroadcastToOp
template <>
LogicalResult ConvertAtenOp<AtenBroadcastToOp>::matchAndRewrite(
    AtenBroadcastToOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value self = adaptor.getSelf();
  auto selfTy = cast<RankedTensorType>(self.getType());
  auto outType = cast<RankedTensorType>(
      getTypeConverter()->convertType(op->getResult(0).getType()));

  if (options.enableStaticShape && selfTy.hasStaticShape()) {
    Value bcastOp =
        hlo::promoteAndBroadcast(rewriter, self, outType, std::nullopt);
    rewriter.replaceOp(op, bcastOp);
    return success();
  }

  SmallVector<Value> shape;
  if (!(getListConstructElements(adaptor.getSize(), shape))) {
    return op->emitError("desired shape must be a list of scalar");
  }
  SmallVector<Value> bcastShapeVec;
  int64_t totalRank = shape.size();
  int64_t selfRank = selfTy.getRank();
  int64_t leadingRank = totalRank - selfRank;

  for (int64_t i = 0; i < totalRank; ++i) {
    Value dValue = shape[i];
    Value newD;
    int64_t dInt;
    if (i >= leadingRank && matchPattern(dValue, m_TorchConstantInt(&dInt)) &&
        dInt == -1) {
      newD = mlir::tensor::DimOp::create(rewriter, op->getLoc(), self,
                                         i - leadingRank);
    } else {
      dValue = torch::TorchConversion::ToI64Op::create(rewriter, op->getLoc(),
                                                       dValue);
      newD = mlir::arith::IndexCastOp::create(rewriter, op->getLoc(),
                                              rewriter.getIndexType(), dValue);
    }
    bcastShapeVec.push_back(newD);
  }

  if (options.dimSizeIndexBits == 32) {
    for (auto &dsize : bcastShapeVec) {
      auto dsizeI64 = mlir::arith::IndexCastOp::create(
          rewriter, op->getLoc(), rewriter.getI64Type(), dsize);
      dsize = arith::TruncIOp::create(rewriter, op->getLoc(),
                                      rewriter.getI32Type(), dsizeI64);
    }
  }

  if (bcastShapeVec.size() == 0) {
    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, outType, self);
  } else {
    Value bcastShapeTensor = mlir::tensor::FromElementsOp::create(
        rewriter, op->getLoc(), ValueRange{bcastShapeVec});
    auto dimensionNumbers =
        llvm::to_vector<4>(llvm::seq<int64_t>(leadingRank, totalRank));
    rewriter.replaceOpWithNewOp<stablehlo::DynamicBroadcastInDimOp>(
        op, outType, self, bcastShapeTensor,
        rewriter.getDenseI64ArrayAttr(dimensionNumbers));
  }
  return success();
}

// AtenPermuteOp
template <>
LogicalResult ConvertAtenOp<AtenPermuteOp>::matchAndRewrite(
    AtenPermuteOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value self = adaptor.getSelf();
  // Not a ranked tensor type
  auto inType = dyn_cast<RankedTensorType>(self.getType());
  auto outType = cast<RankedTensorType>(
      getTypeConverter()->convertType(op->getResult(0).getType()));
  if (!inType)
    return op.emitError("only ranked tensor types with static shapes are "
                        "currently supported");

  SmallVector<int64_t> permValues;
  if (!matchPattern(adaptor.getDims(), m_TorchListOfConstantInts(permValues)))
    return rewriter.notifyMatchFailure(
        op, "only constant dimensions are currently supported");

  int64_t inRank = inType.getRank();
  for (auto &d : permValues) {
    d = toPositiveDim(d, inRank);
    if (!isValidDim(d, inRank))
      return op.emitError("not all dims are valid");
  }

  rewriter.replaceOpWithNewOp<stablehlo::TransposeOp>(op, outType, self,
                                                      permValues);
  return success();
}

// ValueTensorLiteralOp
template <>
LogicalResult ConvertAtenOp<ValueTensorLiteralOp>::matchAndRewrite(
    ValueTensorLiteralOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType = cast<RankedTensorType>(
      getTypeConverter()->convertType(op->getResult(0).getType()));

  // Tensors with integer types need to be converted to signless integer
  // element type. All tensors with element types other than integer can reuse
  // existing elements attribute.
  if (auto elements = dyn_cast<DenseIntElementsAttr>(op.getValueAttr())) {
    Type builtinTensorElemTy = resultType.getElementType();
    unsigned bitWidth = builtinTensorElemTy.getIntOrFloatBitWidth();
    bool isUnsigned =
        cast<IntegerType>(builtinTensorElemTy).isUnsignedInteger();

    DenseElementsAttr valueAttr =
        elements.mapValues(builtinTensorElemTy, [&](const APInt &v) {
          APInt intValue =
              isUnsigned ? v.zextOrTrunc(bitWidth) : v.sextOrTrunc(bitWidth);
          return intValue;
        });
    rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(op, resultType,
                                                       valueAttr);
    return success();
  }

  rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(op, resultType,
                                                     adaptor.getValue());
  return success();
}

// AtenTensorIntOp
template <>
LogicalResult ConvertAtenOp<AtenTensorIntOp>::matchAndRewrite(
    AtenTensorIntOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType resultType = cast<RankedTensorType>(
      getTypeConverter()->convertType(op->getResult(0).getType()));
  Type outElementType = resultType.getElementType();
  Value innerValue = adaptor.getT();
  Value stablehloTensor =
      hlo::scalarToStablehloTensor(rewriter, op, innerValue, outElementType);
  rewriter.replaceOp(op, stablehloTensor);
  return success();
}

// AtenReciprocalOp
// Reciprocal(x) = Div(1, x)
template <>
LogicalResult ConvertAtenOp<AtenReciprocalOp>::matchAndRewrite(
    AtenReciprocalOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value input = adaptor.getSelf();
  auto outTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  if (!isa<mlir::FloatType>(outTy.getElementType())) {
    return op.emitError("only floating-point result legalization supported "
                        "for AtenReciprocalOp");
  }

  input = hlo::promoteType(rewriter, op->getLoc(), input,
                           outTy.getElementType());
  Value oneTensor =
      hlo::getConstantLike<int64_t>(rewriter, op->getLoc(), 1, input);
  rewriter.replaceOpWithNewOp<stablehlo::DivOp>(op, outTy, oneTensor, input);
  return success();
}

namespace {
template <typename AtenOpT>
class ConvertAtenPowOp : public OpConversionPattern<AtenOpT> {
public:
  using OpConversionPattern<AtenOpT>::OpConversionPattern;
  using OpAdaptor = typename AtenOpT::Adaptor;
  LogicalResult
  matchAndRewrite(AtenOpT op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto outType = cast<TensorType>(
        OpConversionPattern<AtenOpT>::getTypeConverter()->convertType(
            op.getType()));

    Type outElemTy = outType.getElementType();
    if (!outElemTy.isIntOrFloat()) {
      return op.emitError(
          "only floating-point or integer datatype legalization supported");
    }

    Value lhs = adaptor.getSelf();
    auto lhsType = dyn_cast<TensorType>(lhs.getType());
    Value rhs = adaptor.getExponent();
    auto rhsType = dyn_cast<TensorType>(rhs.getType());

    if (!lhsType && !rhsType) {
      return op.emitError("only Tensor types supported in StableHLO");
    }
    if (!lhsType) {
      lhs = hlo::scalarToStablehloTensor(rewriter, op, lhs, outElemTy);
    }
    if (!rhsType) {
      rhs = hlo::scalarToStablehloTensor(rewriter, op, rhs, outElemTy);
    }

    lhs = hlo::promoteType(rewriter, op.getLoc(), lhs, outElemTy);
    rhs = hlo::promoteType(rewriter, op.getLoc(), rhs, outElemTy);
    DenseI64ArrayAttr bcastDimensions;
    rewriter.replaceOpWithNewOp<chlo::BroadcastPowOp>(op, outType, lhs, rhs,
                                                      bcastDimensions);
    return success();
  }
};
} // namespace

// PrimNumToTensorScalarOp
template <>
LogicalResult ConvertAtenOp<PrimNumToTensorScalarOp>::matchAndRewrite(
    PrimNumToTensorScalarOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  RankedTensorType outputType = cast<RankedTensorType>(
      getTypeConverter()->convertType(op->getResult(0).getType()));
  auto outputElemType = outputType.getElementType();
  Value stablehloTensor = hlo::scalarToStablehloTensor(
      rewriter, op, adaptor.getA(), outputElemType);
  rewriter.replaceOp(op, stablehloTensor);
  return success();
}

// AtenScalarImplicitOp
template <>
LogicalResult ConvertAtenOp<AtenScalarImplicitOp>::matchAndRewrite(
    AtenScalarImplicitOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  Type inputDtype = cast<BaseTensorType>(op.getA().getType()).getDtype();
  Type resultType =
      this->getTypeConverter()->convertType(op->getResult(0).getType());
  auto result = tensor::ExtractOp::create(rewriter, loc, adaptor.getA());

  rewriter.replaceOp(
      op, convertScalarToDtype(rewriter, loc, result, resultType, inputDtype));
  return success();
}

// AtenCloneOp
template <>
LogicalResult ConvertAtenOp<AtenCloneOp>::matchAndRewrite(
    AtenCloneOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto selfType = dyn_cast<RankedTensorType>(adaptor.getSelf().getType());
  if (!selfType)
    return op.emitError("only ranked tensor types are supported");

  auto outTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  if (selfType == outTy) {
    rewriter.replaceOp(op, adaptor.getSelf());
  } else {
    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, outTy, adaptor.getSelf());
  }
  return success();
}

// AtenContiguousOp
// Ref: TosaToTosa.cpp for implementation details
template <>
LogicalResult ConvertAtenOp<AtenContiguousOp>::matchAndRewrite(
    AtenContiguousOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {

  // Not a tensor type.
  auto selfType = dyn_cast<TensorType>(adaptor.getSelf().getType());
  if (!selfType)
    return op.emitError("only tensor types are currently supported");

  // FIXME: memory_format is not handled.

  rewriter.replaceOp(op, adaptor.getSelf());

  return success();
}

// AtenReluOp
// Relu(x) = Max(0, x)
template <>
LogicalResult ConvertAtenOp<AtenReluOp>::matchAndRewrite(
    AtenReluOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value lhs = adaptor.getSelf();
  auto lhsTy = cast<RankedTensorType>(lhs.getType());
  auto lhsElemTy = lhsTy.getElementType();

  if (!isa<mlir::FloatType>(lhsElemTy) && !isa<mlir::IntegerType>(lhsElemTy)) {
    return op->emitError(
        "only float or integer tensor in relu op is supported");
  }

  Value zeroTensor =
      hlo::getConstantLike<int64_t>(rewriter, op->getLoc(), 0, lhs);
  rewriter.replaceOpWithNewOp<stablehlo::MaxOp>(op, lhs, zeroTensor);
  return success();
}

// Convert a Aten::GELU to HLO
// Gelu(x, "none") = x * 0.5 * (1 + erf(x/(sqrt(2))))
// Gelu(x, "tanh") = x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
template <>
LogicalResult ConvertAtenOp<AtenGeluOp>::matchAndRewrite(
    AtenGeluOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  Value input = adaptor.getSelf();
  auto inputTy = dyn_cast<RankedTensorType>(input.getType());
  if (!inputTy) {
    return op.emitError("only ranked tensor type is supported.");
  }

  std::string approximate;
  if (!matchPattern(op.getApproximate(), m_TorchConstantStr(approximate))) {
    return op.emitError("approximate must be constant string");
  }
  if (approximate != "none" && approximate != "tanh") {
    return op.emitError("unsupported approximate: ") << approximate;
  }

  Value one = hlo::getConstantLike(rewriter, loc, 1.0, input);
  Value two = hlo::getConstantLike(rewriter, loc, 2.0, input);
  Value three = hlo::getConstantLike(rewriter, loc, 3.0, input);
  Value half = hlo::getConstantLike(rewriter, loc, 0.5, input);
  // 2/pi
  Value twoDivPi = hlo::getConstantLike(rewriter, loc, M_2_PI, input);
  Value t = hlo::getConstantLike(rewriter, loc, 0.044715, input);

  // x * 0.5
  auto inputMulHalf = stablehlo::MulOp::create(rewriter, loc, input, half);
  if (approximate == "none") {
    auto rsqrtTwo = stablehlo::RsqrtOp::create(rewriter, loc, two);
    auto erfElement = stablehlo::MulOp::create(rewriter, loc, input, rsqrtTwo);
    auto erf = chlo::ErfOp::create(rewriter, loc, erfElement);
    auto erfAdd = stablehlo::AddOp::create(rewriter, loc, erf, one);
    rewriter.replaceOpWithNewOp<stablehlo::MulOp>(op, erfAdd, inputMulHalf);
    return success();
  } else {
    auto sqrtTwoPi = stablehlo::SqrtOp::create(rewriter, loc, twoDivPi);
    // x^3
    auto powThree = stablehlo::PowOp::create(rewriter, loc, input, three);
    // x + 0.044715 * x^3
    auto add = stablehlo::AddOp::create(
        rewriter, loc, input,
        stablehlo::MulOp::create(rewriter, loc, t, powThree));
    auto tanh = stablehlo::TanhOp::create(
        rewriter, loc, stablehlo::MulOp::create(rewriter, loc, sqrtTwoPi, add));
    auto tanhAdd = stablehlo::AddOp::create(rewriter, loc, tanh, one);
    rewriter.replaceOpWithNewOp<stablehlo::MulOp>(op, tanhAdd, inputMulHalf);
    return success();
  }
}

// AtenLog2Op
template <>
LogicalResult ConvertAtenOp<AtenLog2Op>::matchAndRewrite(
    AtenLog2Op op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value input = adaptor.getSelf();
  auto inputTy = dyn_cast<RankedTensorType>(input.getType());
  if (!inputTy) {
    return op.emitError("only ranked tensor type is supported.");
  }
  auto outTy = cast<TensorType>(getTypeConverter()->convertType(op.getType()));
  input =
      hlo::promoteType(rewriter, op.getLoc(), input, outTy.getElementType());

  auto two = hlo::getConstantLike(rewriter, op.getLoc(), 2.0, input);
  auto log2Op = stablehlo::LogOp::create(rewriter, op.getLoc(), two);
  auto logInputOp = stablehlo::LogOp::create(rewriter, op.getLoc(), input);

  rewriter.replaceOpWithNewOp<stablehlo::DivOp>(op, outTy, logInputOp, log2Op);
  return success();
}

// AtenLog10Op
template <>
LogicalResult ConvertAtenOp<AtenLog10Op>::matchAndRewrite(
    AtenLog10Op op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value input = adaptor.getSelf();
  auto inputTy = dyn_cast<RankedTensorType>(input.getType());
  if (!inputTy) {
    return op.emitError("only ranked tensor type is supported.");
  }

  auto outTy = cast<TensorType>(getTypeConverter()->convertType(op.getType()));
  input =
      hlo::promoteType(rewriter, op.getLoc(), input, outTy.getElementType());

  auto ten = hlo::getConstantLike(rewriter, op.getLoc(), 10.0, input);
  auto log10Op = stablehlo::LogOp::create(rewriter, op.getLoc(), ten);
  auto logInputOp = stablehlo::LogOp::create(rewriter, op.getLoc(), input);

  rewriter.replaceOpWithNewOp<stablehlo::DivOp>(op, outTy, logInputOp, log10Op);
  return success();
}

// AtenXlogyTensorOp
// xlogy(x, y) = x * log(y) if x != 0, else 0
template <>
LogicalResult ConvertAtenOp<AtenXlogyTensorOp>::matchAndRewrite(
    AtenXlogyTensorOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value lhs = adaptor.getSelf();
  Value rhs = adaptor.getOther();
  auto outTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  auto elemTy = outTy.getElementType();
  if (!isa<mlir::FloatType>(elemTy))
    return op.emitError("xlogy requires floating point result type");

  auto loc = op.getLoc();
  lhs = hlo::promoteType(rewriter, loc, lhs, elemTy);
  rhs = hlo::promoteType(rewriter, loc, rhs, elemTy);

  DenseI64ArrayAttr bcastDimensions;
  auto zero = hlo::getConstantLike(rewriter, loc, 0.0, lhs);
  auto logRhs = stablehlo::LogOp::create(rewriter, loc, rhs);
  auto mul =
      chlo::BroadcastMulOp::create(rewriter, loc, lhs, logRhs, bcastDimensions);
  auto lhsIsZero = chlo::BroadcastCompareOp::create(
      rewriter, loc, lhs, zero, bcastDimensions, chlo::ComparisonDirection::EQ);
  rewriter.replaceOpWithNewOp<chlo::BroadcastSelectOp>(
      op, ArrayRef<Value>{lhsIsZero, zero, mul.getResult()});
  return success();
}

// AtenLogitOp
template <>
LogicalResult ConvertAtenOp<AtenLogitOp>::matchAndRewrite(
    AtenLogitOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto loc = op.getLoc();

  Value self = adaptor.getSelf();
  auto selfTy = dyn_cast<RankedTensorType>(self.getType());
  if (!selfTy) {
    return op.emitError("only ranked tensor type is supported.");
  }

  auto outTy = cast<TensorType>(getTypeConverter()->convertType(op.getType()));
  self = hlo::promoteType(rewriter, op.getLoc(), self, outTy.getElementType());

  selfTy = dyn_cast<RankedTensorType>(self.getType());

  Value eps = adaptor.getEps();
  auto epsTy = eps.getType();
  Value newSelf;
  if (!isa<Torch::NoneType>(epsTy)) {
    auto epsTensor = hlo::scalarToStablehloTensor(rewriter, op, eps,
                                                  selfTy.getElementType());
    Value oneEpsTensor = hlo::getConstantLike(rewriter, loc, 1.0, epsTensor);
    auto max =
        stablehlo::SubtractOp::create(rewriter, loc, oneEpsTensor, epsTensor);
    newSelf = stablehlo::ClampOp::create(rewriter, loc, epsTensor, self, max);
  } else {
    newSelf = self;
  }

  Value one = hlo::getConstantLike(rewriter, loc, 1.0, self);
  Value zi1 = stablehlo::SubtractOp::create(rewriter, loc, one, newSelf);
  Value newZi = stablehlo::DivOp::create(rewriter, loc, newSelf, zi1);

  Value log = stablehlo::LogOp::create(rewriter, loc, outTy, newZi);

  rewriter.replaceOp(op, log);

  return success();
}

// AtenErfOp
template <>
LogicalResult ConvertAtenOp<AtenErfOp>::matchAndRewrite(
    AtenErfOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value input = adaptor.getSelf();
  auto inputType = cast<TensorType>(input.getType());
  if (!isa<mlir::FloatType>(inputType.getElementType())) {
    return rewriter.notifyMatchFailure(op, "only float tensor is supported");
  }
  rewriter.replaceOpWithNewOp<chlo::ErfOp>(
      op, getTypeConverter()->convertType(op.getType()), input);
  return success();
}

// AtenNextafterOp -> chlo::NextAfterOp (non-broadcast)
template <>
LogicalResult ConvertAtenOp<AtenNextafterOp>::matchAndRewrite(
    AtenNextafterOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto outTy = cast<TensorType>(getTypeConverter()->convertType(op.getType()));
  Value lhs =
      hlo::promoteType(rewriter, op.getLoc(), adaptor.getSelf(),
                       outTy.getElementType());
  Value rhs =
      hlo::promoteType(rewriter, op.getLoc(), adaptor.getOther(),
                       outTy.getElementType());
  rewriter.replaceOpWithNewOp<chlo::NextAfterOp>(op, outTy, lhs, rhs);
  return success();
}

// AtenDigammaOp -> chlo::DigammaOp, but -1 / x at +-0 like ATen (chlo: NaN).
// A divide, since neuronx-cc saturates -inf constants; fp16/bf16 run in fp32,
// since their device divide by +-0 loses the sign of zero.
template <>
LogicalResult ConvertAtenOp<AtenDigammaOp>::matchAndRewrite(
    AtenDigammaOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto outTy = cast<TensorType>(getTypeConverter()->convertType(op.getType()));
  if (!isa<mlir::FloatType>(outTy.getElementType()))
    return op.emitError(
        "only result to be floating-point datatype legalization supported");
  Location loc = op.getLoc();
  Value x = hlo::promoteType(rewriter, loc, adaptor.getSelf(),
                             outTy.getElementType());
  Type elemTy = outTy.getElementType().getIntOrFloatBitWidth() < 32
                    ? rewriter.getF32Type()
                    : outTy.getElementType();
  auto ty = cast<TensorType>(outTy.clone(elemTy));
  x = hlo::promoteType(rewriter, loc, x, elemTy);
  Value digamma = chlo::DigammaOp::create(rewriter, loc, ty, x);
  Value zero = hlo::getConstantLike(rewriter, loc, 0.0, x);
  Value minusOne = hlo::getConstantLike(rewriter, loc, -1.0, x);
  Value isZero = stablehlo::CompareOp::create(
      rewriter, loc, x, zero, stablehlo::ComparisonDirection::EQ);
  Value atZero = stablehlo::DivOp::create(rewriter, loc, minusOne, x);
  Value result =
      stablehlo::SelectOp::create(rewriter, loc, ty, isZero, atZero, digamma);
  if (ty != outTy)
    result = stablehlo::ConvertOp::create(rewriter, loc, outTy, result);
  rewriter.replaceOp(op, result);
  return success();
}

// AtenSpecial_zetaOp -> chlo::ZetaOp (non-broadcast)
template <>
LogicalResult ConvertAtenOp<AtenSpecial_zetaOp>::matchAndRewrite(
    AtenSpecial_zetaOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto outTy = cast<TensorType>(getTypeConverter()->convertType(op.getType()));
  Value lhs =
      hlo::promoteType(rewriter, op.getLoc(), adaptor.getSelf(),
                       outTy.getElementType());
  Value rhs =
      hlo::promoteType(rewriter, op.getLoc(), adaptor.getOther(),
                       outTy.getElementType());
  rewriter.replaceOpWithNewOp<chlo::ZetaOp>(op, outTy, lhs, rhs);
  return success();
}

// AtenBatchNormOp
template <>
LogicalResult ConvertAtenOp<AtenBatchNormOp>::matchAndRewrite(
    AtenBatchNormOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value input = adaptor.getInput();
  auto inputTy = cast<RankedTensorType>(input.getType());
  Value weight = adaptor.getWeight();
  Value bias = adaptor.getBias();
  Value runningMean = adaptor.getRunningMean();
  Value runningVar = adaptor.getRunningVar();
  // momentum is ignored
  Value momentum = adaptor.getMomentum();
  (void)momentum;

  // handle feature index, see torch's BatchNorm1d, BatchNorm2d, BatchNorm3d,
  // all of NC, NCL, NCHW, NCDHW's feature index is 1.
  int64_t feature_index = 1;

  if (!isa<mlir::FloatType>(inputTy.getElementType())) {
    return op.emitError("only input tensor of float type is supported");
  }
  auto inputElemTy = cast<mlir::FloatType>(inputTy.getElementType());

  Value channelDim =
      tensor::DimOp::create(rewriter, op->getLoc(), input, feature_index);

  if (options.dimSizeIndexBits == 32) {
    auto channelDimI64 = mlir::arith::IndexCastOp::create(
        rewriter, op->getLoc(), rewriter.getI64Type(), channelDim);
    channelDim = arith::TruncIOp::create(rewriter, op->getLoc(),
                                         rewriter.getI32Type(), channelDimI64);
  }

  Value channelShape = tensor::FromElementsOp::create(rewriter, op->getLoc(),
                                                      ValueRange{channelDim});
  if (failed(checkNotNone(rewriter, op, weight))) {
    weight = hlo::getConstantOfShape(
        rewriter, op->getLoc(), APFloat(inputElemTy.getFloatSemantics(), 1),
        channelShape,
        RankedTensorType::get({inputTy.getShape()[1]},
                              inputTy.getElementType()));
  }
  if (failed(checkNotNone(rewriter, op, bias))) {
    bias = hlo::getConstantOfShape(
        rewriter, op->getLoc(), APFloat(inputElemTy.getFloatSemantics(), 0),
        channelShape,
        RankedTensorType::get({inputTy.getShape()[1]},
                              inputTy.getElementType()));
  }
  if (failed(checkNotNone(rewriter, op, runningVar))) {
    runningVar = hlo::getConstantOfShape(
        rewriter, op->getLoc(), APFloat(inputElemTy.getFloatSemantics(), 1),
        channelShape,
        RankedTensorType::get({inputTy.getShape()[1]},
                              inputTy.getElementType()));
  }
  if (failed(checkNotNone(rewriter, op, runningMean))) {
    runningMean = hlo::getConstantOfShape(
        rewriter, op->getLoc(), APFloat(inputElemTy.getFloatSemantics(), 0),
        channelShape,
        RankedTensorType::get({inputTy.getShape()[1]},
                              inputTy.getElementType()));
  }

  auto weightTy = cast<RankedTensorType>(weight.getType());
  auto biasTy = cast<RankedTensorType>(bias.getType());
  auto runningMeanTy = cast<RankedTensorType>(runningMean.getType());
  auto runningVarTy = cast<RankedTensorType>(runningVar.getType());

  if (weightTy.getRank() != 1 || biasTy.getRank() != 1 ||
      runningMeanTy.getRank() != 1 || runningVarTy.getRank() != 1) {
    return rewriter.notifyMatchFailure(
        op, "expect weight, bias, running_mean and running_var to be rank 1");
  }
  if (!isa<mlir::FloatType>(weightTy.getElementType()) ||
      !isa<mlir::FloatType>(biasTy.getElementType()) ||
      !isa<mlir::FloatType>(runningMeanTy.getElementType()) ||
      !isa<mlir::FloatType>(runningVarTy.getElementType())) {
    return op.emitError("only float weight/bias/runningMean/runningVar tensor "
                        "of float type is supported");
  }

  double eps = 0.0;
  if (!matchPattern(op.getEps(), m_TorchConstantFloat(&eps))) {
    return rewriter.notifyMatchFailure(op, "non-float(double) eps unsupported");
  }
  bool training = false;
  if (!matchPattern(op.getTraining(), m_TorchConstantBool(&training))) {
    return rewriter.notifyMatchFailure(op, "non-bool training unsupported");
  }
  // TODO: handle cudnnEnabled parameter. Here, we just ignore it!
  bool cudnnEnabled = false;
  if (!matchPattern(op.getCudnnEnabled(), m_TorchConstantBool(&cudnnEnabled))) {
    return rewriter.notifyMatchFailure(op,
                                       "non-bool cudnn_enabled unsupported");
  }
  if (training) {
    TensorType outputTy =
        cast<TensorType>(getTypeConverter()->convertType(op.getType()));

    Value output;
    // supported mixed types, like input type is fp16 and weight type is fp32.
    if (inputTy.getElementType() != weightTy.getElementType()) {
      Type computeType = inputTy.getElementType();
      if (weightTy.getElementType().getIntOrFloatBitWidth() >
          inputTy.getElementType().getIntOrFloatBitWidth()) {
        computeType = weightTy.getElementType();
      }
      input = hlo::promoteType(rewriter, op.getLoc(), input, computeType);
      weight = hlo::promoteType(rewriter, op.getLoc(), weight, computeType);
      bias = hlo::promoteType(rewriter, op.getLoc(), bias, computeType);
      auto batchNormTrainingResult = stablehlo::BatchNormTrainingOp::create(
          rewriter, op.getLoc(),
          RankedTensorType::get(inputTy.getShape(), computeType),
          RankedTensorType::get(weightTy.getShape(), computeType),
          RankedTensorType::get(weightTy.getShape(), computeType), input,
          weight, bias, rewriter.getF32FloatAttr(eps),
          rewriter.getI64IntegerAttr(feature_index));
      output = hlo::promoteType(rewriter, op.getLoc(),
                                batchNormTrainingResult.getResult(0),
                                outputTy.getElementType());
    } else {
      auto batchNormTrainingResult = stablehlo::BatchNormTrainingOp::create(
          rewriter, op.getLoc(), outputTy, weightTy, weightTy, input, weight,
          bias, rewriter.getF32FloatAttr(eps),
          rewriter.getI64IntegerAttr(feature_index));
      output = batchNormTrainingResult.getResult(0);
    }
    rewriter.replaceOp(op, output);
    return success();
  } else {
    TensorType outputTy =
        cast<TensorType>(getTypeConverter()->convertType(op.getType()));
    SmallVector<int64_t, 4> castShape{inputTy.getShape().begin(),
                                      inputTy.getShape().end()};
    castShape[1] = weightTy.getShape()[0];
    auto castTy = RankedTensorType::get(castShape, inputTy.getElementType());
    // Feature counts must match among operands of
    // stablehlo::BatchNormInferenceOp.
    Value inputCasted =
        tensor::CastOp::create(rewriter, op.getLoc(), castTy, input);

    Value output;
    // supported mixed types, like input type is fp16 and weight type is fp32.
    if (inputTy.getElementType() != weightTy.getElementType()) {
      Type computeType = inputTy.getElementType();
      if (weightTy.getElementType().getIntOrFloatBitWidth() >
          inputTy.getElementType().getIntOrFloatBitWidth()) {
        computeType = weightTy.getElementType();
      }
      input = hlo::promoteType(rewriter, op.getLoc(), inputCasted, computeType);
      weight = hlo::promoteType(rewriter, op.getLoc(), weight, computeType);
      bias = hlo::promoteType(rewriter, op.getLoc(), bias, computeType);
      runningMean =
          hlo::promoteType(rewriter, op.getLoc(), runningMean, computeType);
      runningVar =
          hlo::promoteType(rewriter, op.getLoc(), runningVar, computeType);
      Value bnResult = stablehlo::BatchNormInferenceOp::create(
          rewriter, op.getLoc(),
          RankedTensorType::get(inputTy.getShape(), computeType), input, weight,
          bias, runningMean, runningVar, rewriter.getF32FloatAttr(eps),
          rewriter.getI64IntegerAttr(feature_index));
      output = hlo::promoteType(rewriter, op.getLoc(), bnResult,
                                outputTy.getElementType());
    } else {
      output = stablehlo::BatchNormInferenceOp::create(
          rewriter, op.getLoc(), inputCasted.getType(), inputCasted, weight,
          bias, runningMean, runningVar,
          // 'epsilon' must satisfy constraint: 32-bit float attribute.
          rewriter.getF32FloatAttr(eps),
          rewriter.getI64IntegerAttr(feature_index));
    }
    rewriter.replaceOpWithNewOp<tensor::CastOp>(op, outputTy, output);
    return success();
  }
}

// AtenNativeLayerNormOp
template <>
LogicalResult ConvertAtenOp<AtenNativeLayerNormOp>::matchAndRewrite(
    AtenNativeLayerNormOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value input = adaptor.getInput();
  auto inputTy = cast<RankedTensorType>(input.getType());
  auto inputShape = inputTy.getShape();
  auto inputRank = inputTy.getRank();
  Value weight = adaptor.getWeight();
  Value bias = adaptor.getBias();

  SmallVector<int64_t> normalizedShape;
  if (!matchPattern(op.getNormalizedShape(),
                    m_TorchListOfConstantInts(normalizedShape))) {
    return rewriter.notifyMatchFailure(
        op, "normalized_shape must be a list of const int");
  }
  double eps = 0;
  if (!matchPattern(op.getEps(), m_TorchConstantFloat(&eps))) {
    return rewriter.notifyMatchFailure(op,
                                       "non const float eps is unsupported");
  }
  if (failed(checkNotNone(rewriter, op, weight)) ||
      failed(checkNotNone(rewriter, op, bias))) {
    return op->emitError("none weight or bias is unsupported");
  }
  auto weightTy = cast<RankedTensorType>(weight.getType());
  auto biasTy = cast<RankedTensorType>(bias.getType());

  if (!isa<mlir::FloatType>(inputTy.getElementType()) ||
      !isa<mlir::FloatType>(biasTy.getElementType()) ||
      !isa<mlir::FloatType>(weightTy.getElementType())) {
    return op->emitError("currently only float data type are supported");
  }
  int64_t normalizedShapeRank = normalizedShape.size();
  if (weightTy.getRank() != normalizedShapeRank ||
      biasTy.getRank() != normalizedShapeRank ||
      inputRank < normalizedShapeRank || normalizedShapeRank < 1) {
    return rewriter.notifyMatchFailure(op, "input or weight or bias shape or"
                                           "normalized shape not compatible");
  }
  // Normalization dims must be static
  for (int64_t i = 1; i <= normalizedShapeRank; i++) {
    if (ShapedType::isDynamic(inputShape[inputRank - i])) {
      return rewriter.notifyMatchFailure(
          op, "normalized dimensions must be static");
    }
  }
  for (int64_t i = 1; i <= normalizedShapeRank; i++) {
    if (inputShape[inputRank - i] != normalizedShape[normalizedShapeRank - i] ||
        weightTy.getShape()[normalizedShapeRank - i] !=
            normalizedShape[normalizedShapeRank - i] ||
        biasTy.getShape()[normalizedShapeRank - i] !=
            normalizedShape[normalizedShapeRank - i]) {
      return op.emitError("mismatching contracting dimension");
    }
  }

  // numEmbeddingDimSize is always static (from constant normalizedShape).
  int64_t numEmbeddingDimSize = 1;
  for (int64_t i = 0; i < normalizedShapeRank; i++) {
    numEmbeddingDimSize *= normalizedShape[i];
  }

  Location loc = op->getLoc();
  auto outputTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(0)));
  auto outputMeanOrVarTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType(1)));

  // Check if any batch dim is dynamic.
  bool hasDynamicBatchDims = false;
  for (int64_t i = 0; i < inputRank - normalizedShapeRank; i++) {
    if (ShapedType::isDynamic(inputShape[i])) {
      hasDynamicBatchDims = true;
      break;
    }
  }

  if (!hasDynamicBatchDims) {
    // Static path: all dims known at compile time.
    int64_t numFeatureDimSize = 1;
    for (int64_t i = 0; i < inputRank - normalizedShapeRank; i++) {
      numFeatureDimSize *= inputShape[i];
    }
    SmallVector<int64_t> inputFlattenShape{1, numFeatureDimSize,
                                           numEmbeddingDimSize};
    SmallVector<int64_t> meanOrVarStablehloOutShape{numFeatureDimSize};

    auto stablehloBatchNormOutTy =
        RankedTensorType::get(inputFlattenShape, inputTy.getElementType());
    auto stablehloBathNormOutMeanOrVarTy = RankedTensorType::get(
        meanOrVarStablehloOutShape, inputTy.getElementType());

    auto stablehloInput = stablehlo::DynamicReshapeOp::create(
        rewriter, loc, stablehloBatchNormOutTy, input,
        hlo::getConstTensor(rewriter, op, llvm::ArrayRef(inputFlattenShape),
                            {static_cast<int64_t>(inputFlattenShape.size())})
            .value());

    SmallVector<APFloat> zeroConstVec(
        numFeatureDimSize,
        APFloat::getZero(cast<mlir::FloatType>(inputTy.getElementType())
                             .getFloatSemantics()));
    SmallVector<APFloat> oneConstVec(
        numFeatureDimSize,
        APFloat(cast<mlir::FloatType>(inputTy.getElementType())
                    .getFloatSemantics(), 1));
    auto oneOrZeroConstType =
        RankedTensorType::get({numFeatureDimSize}, inputTy.getElementType());

    Value scale = stablehlo::ConstantOp::create(
        rewriter, loc, oneOrZeroConstType,
        DenseElementsAttr::get(oneOrZeroConstType, oneConstVec));
    Value offset = stablehlo::ConstantOp::create(
        rewriter, loc, oneOrZeroConstType,
        DenseElementsAttr::get(oneOrZeroConstType, zeroConstVec));
    auto batchNormTrainingResult = stablehlo::BatchNormTrainingOp::create(
        rewriter, loc, stablehloBatchNormOutTy,
        stablehloBathNormOutMeanOrVarTy, stablehloBathNormOutMeanOrVarTy,
        stablehloInput, scale, offset, rewriter.getF32FloatAttr(eps),
        rewriter.getI64IntegerAttr(1));

    auto output = stablehlo::DynamicReshapeOp::create(
        rewriter, loc, outputTy, batchNormTrainingResult.getResult(0),
        hlo::getConstTensor(rewriter, op, outputTy.getShape(),
                            {static_cast<int64_t>(outputTy.getShape().size())})
            .value());
    auto mean = stablehlo::DynamicReshapeOp::create(
        rewriter, loc, outputMeanOrVarTy,
        batchNormTrainingResult.getResult(1),
        hlo::getConstTensor(
            rewriter, op, outputMeanOrVarTy.getShape(),
            {static_cast<int64_t>(outputMeanOrVarTy.getShape().size())})
            .value());
    auto var = stablehlo::DynamicReshapeOp::create(
        rewriter, loc, outputMeanOrVarTy,
        batchNormTrainingResult.getResult(2),
        hlo::getConstTensor(
            rewriter, op, outputMeanOrVarTy.getShape(),
            {static_cast<int64_t>(outputMeanOrVarTy.getShape().size())})
            .value());

    auto bcastedWeight =
        hlo::promoteAndBroadcast(rewriter, weight, outputTy, std::nullopt);
    auto bcastedBias =
        hlo::promoteAndBroadcast(rewriter, bias, outputTy, std::nullopt);
    auto outputMulWeight =
        stablehlo::MulOp::create(rewriter, loc, output, bcastedWeight);
    auto finalOuput = stablehlo::AddOp::create(rewriter, loc,
                                               outputMulWeight, bcastedBias);
    rewriter.replaceOp(op, {finalOuput, mean, var});
    return success();
  } else {
    // Dynamic path: one or more batch dims are dynamic.
    // Compute numFeatureDimSize at runtime by multiplying leading dims.
    auto i32Type = rewriter.getI32Type();
    auto i32ScalarType = RankedTensorType::get({}, i32Type);
    auto i32x1Type = RankedTensorType::get({1}, i32Type);

    Value numFeatureDimSizeVal = stablehlo::ConstantOp::create(
        rewriter, loc, i32ScalarType,
        DenseElementsAttr::get(i32ScalarType, rewriter.getI32IntegerAttr(1)));
    for (int64_t i = 0; i < inputRank - normalizedShapeRank; i++) {
      Value dimSize = stablehlo::GetDimensionSizeOp::create(
          rewriter, loc, i32ScalarType, input,
          rewriter.getI64IntegerAttr(i));
      numFeatureDimSizeVal = stablehlo::MulOp::create(
          rewriter, loc, numFeatureDimSizeVal, dimSize);
    }

    // Flatten shape: [1, numFeatureDimSize(?), numEmbeddingDimSize]
    SmallVector<int64_t> inputFlattenShape{1, ShapedType::kDynamic,
                                           numEmbeddingDimSize};
    SmallVector<int64_t> meanOrVarStablehloOutShape{ShapedType::kDynamic};

    auto stablehloBatchNormOutTy =
        RankedTensorType::get(inputFlattenShape, inputTy.getElementType());
    auto stablehloBathNormOutMeanOrVarTy = RankedTensorType::get(
        meanOrVarStablehloOutShape, inputTy.getElementType());

    // Build flatten shape tensor: [1, numFeatureDimSize, numEmbeddingDimSize]
    Value one = stablehlo::ConstantOp::create(
        rewriter, loc, i32ScalarType,
        DenseElementsAttr::get(i32ScalarType, rewriter.getI32IntegerAttr(1)));
    Value embDim = stablehlo::ConstantOp::create(
        rewriter, loc, i32ScalarType,
        DenseElementsAttr::get(i32ScalarType,
                               rewriter.getI32IntegerAttr(numEmbeddingDimSize)));
    Value oneR = stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type, one);
    Value featR = stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type,
                                               numFeatureDimSizeVal);
    Value embR = stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type, embDim);
    auto flattenShapeType = RankedTensorType::get({3}, i32Type);
    Value flattenShapeTensor = stablehlo::ConcatenateOp::create(
        rewriter, loc, flattenShapeType, ValueRange{oneR, featR, embR},
        rewriter.getI64IntegerAttr(0));

    // Reshape input to [1, F, E]
    auto stablehloInput = stablehlo::DynamicReshapeOp::create(
        rewriter, loc, stablehloBatchNormOutTy, input, flattenShapeTensor);

    // Create scale (ones) and offset (zeros) of shape [numFeatureDimSize]
    // via broadcast from scalar.
    auto scalarFloatType = RankedTensorType::get({}, inputTy.getElementType());
    Value scalarOne = stablehlo::ConstantOp::create(
        rewriter, loc, scalarFloatType,
        DenseElementsAttr::get(
            scalarFloatType,
            APFloat(cast<mlir::FloatType>(inputTy.getElementType())
                        .getFloatSemantics(), 1)));
    Value scalarZero = stablehlo::ConstantOp::create(
        rewriter, loc, scalarFloatType,
        DenseElementsAttr::get(
            scalarFloatType,
            APFloat::getZero(cast<mlir::FloatType>(inputTy.getElementType())
                                 .getFloatSemantics())));
    Value featShape = stablehlo::ReshapeOp::create(
        rewriter, loc, i32x1Type, numFeatureDimSizeVal);
    Value scale = stablehlo::DynamicBroadcastInDimOp::create(
        rewriter, loc, stablehloBathNormOutMeanOrVarTy, scalarOne, featShape,
        rewriter.getDenseI64ArrayAttr({}));
    Value offset = stablehlo::DynamicBroadcastInDimOp::create(
        rewriter, loc, stablehloBathNormOutMeanOrVarTy, scalarZero, featShape,
        rewriter.getDenseI64ArrayAttr({}));

    auto batchNormTrainingResult = stablehlo::BatchNormTrainingOp::create(
        rewriter, loc, stablehloBatchNormOutTy,
        stablehloBathNormOutMeanOrVarTy, stablehloBathNormOutMeanOrVarTy,
        stablehloInput, scale, offset, rewriter.getF32FloatAttr(eps),
        rewriter.getI64IntegerAttr(1));

    // Build output shape tensor from input dims.
    SmallVector<Value> outputDimSlices;
    for (int64_t i = 0; i < inputRank; i++) {
      Value dimVal;
      if (ShapedType::isDynamic(inputShape[i])) {
        dimVal = stablehlo::GetDimensionSizeOp::create(
            rewriter, loc, i32ScalarType, input,
            rewriter.getI64IntegerAttr(i));
      } else {
        dimVal = stablehlo::ConstantOp::create(
            rewriter, loc, i32ScalarType,
            DenseElementsAttr::get(i32ScalarType,
                                   rewriter.getI32IntegerAttr(inputShape[i])));
      }
      outputDimSlices.push_back(
          stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type, dimVal));
    }
    auto outShapeType = RankedTensorType::get({inputRank}, i32Type);
    Value outputShapeTensor = stablehlo::ConcatenateOp::create(
        rewriter, loc, outShapeType, outputDimSlices,
        rewriter.getI64IntegerAttr(0));

    // Mean/var shape tensor: batch dims + trailing 1s for normalized dims.
    SmallVector<Value> meanVarDimSlices;
    for (int64_t i = 0; i < inputRank - normalizedShapeRank; i++) {
      meanVarDimSlices.push_back(outputDimSlices[i]);
    }
    Value oneForMV = stablehlo::ConstantOp::create(
        rewriter, loc, i32ScalarType,
        DenseElementsAttr::get(i32ScalarType, rewriter.getI32IntegerAttr(1)));
    Value oneForMV_R =
        stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type, oneForMV);
    for (int64_t i = 0; i < normalizedShapeRank; i++) {
      meanVarDimSlices.push_back(oneForMV_R);
    }
    int64_t meanVarRank = inputRank;
    auto mvShapeType = RankedTensorType::get({meanVarRank}, i32Type);
    Value meanVarShapeTensor;
    if (meanVarDimSlices.size() == 1) {
      meanVarShapeTensor = meanVarDimSlices[0];
    } else {
      meanVarShapeTensor = stablehlo::ConcatenateOp::create(
          rewriter, loc, mvShapeType, meanVarDimSlices,
          rewriter.getI64IntegerAttr(0));
    }

    // Reshape back to original shapes.
    auto output = stablehlo::DynamicReshapeOp::create(
        rewriter, loc, outputTy, batchNormTrainingResult.getResult(0),
        outputShapeTensor);
    auto mean = stablehlo::DynamicReshapeOp::create(
        rewriter, loc, outputMeanOrVarTy,
        batchNormTrainingResult.getResult(1), meanVarShapeTensor);
    auto var = stablehlo::DynamicReshapeOp::create(
        rewriter, loc, outputMeanOrVarTy,
        batchNormTrainingResult.getResult(2), meanVarShapeTensor);

    // Apply affine transform: output * weight + bias [element-wise]
    auto bcastedWeight = hlo::promoteAndBroadcast(rewriter, weight, outputTy,
                                                  outputShapeTensor);
    auto bcastedBias = hlo::promoteAndBroadcast(rewriter, bias, outputTy,
                                                outputShapeTensor);
    auto outputMulWeight =
        stablehlo::MulOp::create(rewriter, loc, output, bcastedWeight);
    auto finalOuput = stablehlo::AddOp::create(rewriter, loc,
                                               outputMulWeight, bcastedBias);
    rewriter.replaceOp(op, {finalOuput, mean, var});
    return success();
  }
}

// AtenCatOp
template <>
LogicalResult ConvertAtenOp<AtenCatOp>::matchAndRewrite(
    AtenCatOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto outType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  int64_t dim;
  if (!matchPattern(op.getDim(), m_TorchConstantInt(&dim))) {
    return rewriter.notifyMatchFailure(op,
                                       "only constant dim param is supported");
  }
  dim = toPositiveDim(dim, outType.getRank());
  if (!isValidDim(dim, outType.getRank()))
    return rewriter.notifyMatchFailure(op, "dim is statically invalid");

  SmallVector<Value> torchTensors;
  if (!getListConstructElements(op.getTensors(), torchTensors)) {
    return rewriter.notifyMatchFailure(
        op, "input should comes from a PrimListConstructOp");
  }
  /**
   *  PyTorch ATen supports concatenation with an empty tensor (shape == [0])
   * which results in a no-op. However, stablehlo does not support empty tensors
   * as input, so we need to filter out empty tensors here.
   */
  SmallVector<Value> newTensors;
  for (auto &tensor : torchTensors) {
    BaseTensorType tensorType = cast<BaseTensorType>(tensor.getType());
    unsigned int tensordim = tensorType.getSizes().size();
    if (tensordim == 1) {
      auto mysize = tensorType.getSizes()[0];
      if (mysize == 0) {
        continue; // skip if the shape is [0]
      }
    }
    newTensors.push_back(tensor); // skip if the shape is [0]
  }

  SmallVector<Value> builtinTensors = getTypeConvertedValues(
      rewriter, op->getLoc(), getTypeConverter(), newTensors);

  // Promote type
  for (auto &v : builtinTensors) {
    v = hlo::promoteType(rewriter, op->getLoc(), v, outType.getElementType());
  }

  rewriter.replaceOpWithNewOp<stablehlo::ConcatenateOp>(
      op, outType, ValueRange(builtinTensors), dim);
  return success();
}

// AtenNumelOp
template <>
LogicalResult ConvertAtenOp<AtenNumelOp>::matchAndRewrite(
    AtenNumelOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto self = adaptor.getSelf();
  auto selfTy = dyn_cast<RankedTensorType>(self.getType());
  size_t rank = selfTy.getRank();

  Type intType = rewriter.getIntegerType(options.dimSizeIndexBits);
  auto loc = op->getLoc();
  Value numel = arith::ConstantOp::create(rewriter, loc,
                                          rewriter.getIntegerAttr(intType, 1));
  for (size_t d = 0; d < rank; ++d) {
    Value dimSize = arith::IndexCastOp::create(
        rewriter, loc, intType, tensor::DimOp::create(rewriter, loc, self, d));
    numel = arith::MulIOp::create(rewriter, loc, numel, dimSize);
  }

  auto outTy = getTypeConverter()->convertType(op.getType());
  if (outTy != numel.getType()) {
    rewriter.replaceOpWithNewOp<arith::ExtSIOp>(op, outTy, numel);
  } else {
    rewriter.replaceOp(op, numel);
  }
  return success();
}

// AtenClampOp
template <>
LogicalResult ConvertAtenOp<AtenClampOp>::matchAndRewrite(
    AtenClampOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value input = adaptor.getSelf();
  auto inputType = cast<RankedTensorType>(input.getType());
  auto inputElemType = inputType.getElementType();
  Value minValue = adaptor.getMin();
  Value maxValue = adaptor.getMax();
  if (failed(checkNotNone(rewriter, op, minValue)) &&
      failed(checkNotNone(rewriter, op, maxValue))) {
    return rewriter.notifyMatchFailure(
        op, "this op should be folded as its `min` and `max` both are none");
  } else if (failed(checkNotNone(rewriter, op, minValue))) {
    maxValue =
        hlo::scalarToStablehloTensor(rewriter, op, maxValue, inputElemType);
    auto minInfo = getMinValueOfDtype(op, inputElemType, rewriter);
    if (failed(minInfo)) {
      return rewriter.notifyMatchFailure(
          op, "failed to generate min value of dtype");
    }
    minValue = *minInfo;
  } else if (failed(checkNotNone(rewriter, op, maxValue))) {
    minValue =
        hlo::scalarToStablehloTensor(rewriter, op, minValue, inputElemType);
    auto maxInfo = getMaxValueOfDtype(op, inputElemType, rewriter);
    if (failed(maxInfo)) {
      return rewriter.notifyMatchFailure(
          op, "failed to generate max value of dtype");
    }
    maxValue = *maxInfo;
  } else {
    minValue =
        hlo::scalarToStablehloTensor(rewriter, op, minValue, inputElemType);
    maxValue =
        hlo::scalarToStablehloTensor(rewriter, op, maxValue, inputElemType);
  }
  rewriter.replaceOpWithNewOp<stablehlo::ClampOp>(op, minValue, input,
                                                  maxValue);
  return success();
}

// AtenClampTensorOp
template <>
LogicalResult ConvertAtenOp<AtenClampTensorOp>::matchAndRewrite(
    AtenClampTensorOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value input = adaptor.getSelf();
  auto inputType = cast<RankedTensorType>(input.getType());
  auto inputElemType = inputType.getElementType();
  Value minValue = adaptor.getMin();
  Value maxValue = adaptor.getMax();
  auto minIsNotNone = checkNotNone(rewriter, op, minValue);
  auto maxIsNotNone = checkNotNone(rewriter, op, maxValue);
  if (failed(minIsNotNone) && failed(maxIsNotNone)) {
    return rewriter.notifyMatchFailure(
        op, "this op should be folded as its `min` and `max` both are none");
  } else if (failed(minIsNotNone)) {
    auto minInfo = getMinValueOfDtype(op, inputElemType, rewriter);
    if (failed(minInfo)) {
      return rewriter.notifyMatchFailure(
          op, "failed to generate min value of dtype");
    }
    minValue = *minInfo;
  } else if (failed(maxIsNotNone)) {
    auto maxInfo = getMaxValueOfDtype(op, inputElemType, rewriter);
    if (failed(maxInfo)) {
      return rewriter.notifyMatchFailure(
          op, "failed to generate max value of dtype");
    }
    maxValue = *maxInfo;
  }
  if (inputType.hasStaticShape()) {
    minValue =
        hlo::promoteAndBroadcast(rewriter, minValue, inputType, std::nullopt);
    maxValue =
        hlo::promoteAndBroadcast(rewriter, maxValue, inputType, std::nullopt);
  }
  rewriter.replaceOpWithNewOp<stablehlo::ClampOp>(op, minValue, input,
                                                  maxValue);
  return success();
}

// AtenArangeStartStepOp
// aten.arange.start_step = range(ceil((end-start)/step)) * step + start.
template <>
LogicalResult ConvertAtenOp<AtenArangeStartStepOp>::matchAndRewrite(
    AtenArangeStartStepOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op->getLoc();

  // Get element type of resultType as dtype
  auto outType = cast<RankedTensorType>(
      this->getTypeConverter()->convertType(op.getType()));
  auto dtype = outType.getElementType();
  if (!isa<mlir::IntegerType>(dtype) && !isa<mlir::FloatType>(dtype)) {
    return rewriter.notifyMatchFailure(
        op, "unimplemented: only int or float dtype supported");
  }

  Value start =
      hlo::scalarToStablehloTensor(rewriter, op, adaptor.getStart(), dtype);
  Value end =
      hlo::scalarToStablehloTensor(rewriter, op, adaptor.getEnd(), dtype);
  Value step =
      hlo::scalarToStablehloTensor(rewriter, op, adaptor.getStep(), dtype);

  // Get length of the 1-d output tensor
  Value subOut = stablehlo::SubtractOp::create(rewriter, loc, end, start);
  // promote div to f64
  Type divType = RankedTensorType::get({}, rewriter.getF64Type());
  Value divOut = stablehlo::DivOp::create(
      rewriter, loc,
      stablehlo::ConvertOp::create(rewriter, loc, divType, subOut),
      stablehlo::ConvertOp::create(rewriter, loc, divType, step));
  // ceil to i64
  Value resultLength = stablehlo::ConvertOp::create(
      rewriter, loc, RankedTensorType::get({}, rewriter.getI64Type()),
      stablehlo::CeilOp::create(rewriter, loc, divOut));
  resultLength = stablehlo::ReshapeOp::create(
      rewriter, loc, RankedTensorType::get({1}, rewriter.getI64Type()),
      resultLength);

  Value window =
      stablehlo::DynamicIotaOp::create(rewriter, loc, outType, resultLength, 0);
  DenseI64ArrayAttr broadcastDimensions;
  Value mulOut = chlo::BroadcastMulOp::create(rewriter, loc, window, step,
                                              broadcastDimensions);
  rewriter.replaceOpWithNewOp<chlo::BroadcastAddOp>(op, mulOut, start,
                                                    broadcastDimensions);
  return success();
}

template <>
LogicalResult ConvertAtenOp<AtenConstantPadNdOp>::matchAndRewrite(
    AtenConstantPadNdOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value self = adaptor.getSelf();
  auto selfTy = cast<RankedTensorType>(self.getType());
  auto selfElemTy = selfTy.getElementType();
  int64_t rank = selfTy.getRank();
  Location loc = op.getLoc();

  Value constantValue = hlo::scalarToStablehloTensor(
      rewriter, op, adaptor.getValue(), selfElemTy);

  SmallVector<int64_t> padInts;
  if (matchPattern(op.getPad(), m_TorchListOfConstantInts(padInts))) {
    uint64_t padRank = padInts.size() / 2;
    if (padRank * 2 != padInts.size())
      return rewriter.notifyMatchFailure(op, "pad range size is not even");
    if (rank < 0 || padRank > (uint64_t)rank)
      return rewriter.notifyMatchFailure(op, "padding exceeds tensor rank");

    SmallVector<int64_t> lowPadding(rank, 0);
    SmallVector<int64_t> highPadding(rank, 0);
    for (uint64_t i = 0; i < padRank; ++i) {
      lowPadding[rank - i - 1] = padInts[i * 2];
      highPadding[rank - i - 1] = padInts[i * 2 + 1];
    }

    SmallVector<int64_t> interiorPadding(rank, 0);
    rewriter.replaceOpWithNewOp<stablehlo::PadOp>(
        op, self, constantValue, lowPadding, highPadding, interiorPadding);
    return success();
  }

  SmallVector<Value> padValues;
  if (!getListConstructElements(op.getPad(), padValues))
    return rewriter.notifyMatchFailure(
        op, "pad must be a ListConstruct");

  uint64_t padRank = padValues.size() / 2;
  if (padRank * 2 != padValues.size())
    return rewriter.notifyMatchFailure(op, "pad range size is not even");
  if (rank < 0 || padRank > (uint64_t)rank)
    return rewriter.notifyMatchFailure(op, "padding exceeds tensor rank");

  auto i64Type = rewriter.getI64Type();
  Value zero = arith::ConstantOp::create(rewriter, loc,
                                          rewriter.getI64IntegerAttr(0));

  SmallVector<Value> lowVals(rank, zero);
  SmallVector<Value> highVals(rank, zero);
  for (uint64_t i = 0; i < padRank; ++i) {
    lowVals[rank - i - 1] = torch::TorchConversion::ToI64Op::create(
        rewriter, loc, padValues[i * 2]);
    highVals[rank - i - 1] = torch::TorchConversion::ToI64Op::create(
        rewriter, loc, padValues[i * 2 + 1]);
  }

  auto padTensorType = RankedTensorType::get({rank}, i64Type);
  Value edgePaddingLow =
      tensor::FromElementsOp::create(rewriter, loc, padTensorType, lowVals);
  Value edgePaddingHigh =
      tensor::FromElementsOp::create(rewriter, loc, padTensorType, highVals);

  SmallVector<Value> interiorVals(rank, zero);
  Value interiorPadding =
      tensor::FromElementsOp::create(rewriter, loc, padTensorType, interiorVals);

  auto outTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  rewriter.replaceOpWithNewOp<stablehlo::DynamicPadOp>(
      op, outTy, self, constantValue, edgePaddingLow, edgePaddingHigh,
      interiorPadding);
  return success();
}

template <>
LogicalResult ConvertAtenOp<AtenReflectionPad1dOp>::matchAndRewrite(
    AtenReflectionPad1dOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  Value self = adaptor.getSelf();
  auto selfTy = cast<RankedTensorType>(self.getType());
  int64_t rank = selfTy.getRank();
  int64_t dim = rank - 1;

  SmallVector<int64_t> padInts;
  if (!matchPattern(op.getPadding(), m_TorchListOfConstantInts(padInts))) {
    return rewriter.notifyMatchFailure(op,
                                       "only support constant int pad ranges");
  }
  if (padInts.size() != 2) {
    return rewriter.notifyMatchFailure(op, "pad size must be 2");
  }

  int64_t lastDimSize = selfTy.getDimSize(dim);
  if (!ShapedType::isDynamic(lastDimSize)) {
    if (padInts[0] >= lastDimSize || padInts[1] >= lastDimSize) {
      return rewriter.notifyMatchFailure(op,
                                         "pad size must be less than dim size");
    }
  }

  if (selfTy.hasStaticShape()) {
    // Static path: use SliceOp with constant indices.
    Value left;
    {
      SmallVector<int64_t> startIndices(rank, 0);
      SmallVector<int64_t> limitIndices(selfTy.getShape().begin(),
                                        selfTy.getShape().end());
      SmallVector<int64_t> strides(rank, 1);
      startIndices[dim] = 1;
      limitIndices[dim] = padInts[0] + 1;
      left = stablehlo::SliceOp::create(rewriter, loc, self, startIndices,
                                        limitIndices, strides);
      left = stablehlo::ReverseOp::create(rewriter, loc, left,
                                          ArrayRef<int64_t>({dim}));
    }
    Value right;
    {
      SmallVector<int64_t> startIndices(rank, 0);
      SmallVector<int64_t> limitIndices(selfTy.getShape().begin(),
                                        selfTy.getShape().end());
      SmallVector<int64_t> strides(rank, 1);
      startIndices[dim] = lastDimSize - 1 - padInts[1];
      limitIndices[dim] = lastDimSize - 1;
      right = stablehlo::SliceOp::create(rewriter, loc, self, startIndices,
                                         limitIndices, strides);
      right = stablehlo::ReverseOp::create(rewriter, loc, right,
                                           ArrayRef<int64_t>({dim}));
    }
    Value result = stablehlo::ConcatenateOp::create(
        rewriter, loc, ValueRange{left, self, right}, dim);
    rewriter.replaceOp(op, result);
    return success();
  } else {
    // Dynamic path: use RealDynamicSliceOp since SliceOp requires static
    // limit_indices for all dimensions (including non-padded dynamic dims).
    auto i32Type = rewriter.getI32Type();
    auto i32ScalarType = RankedTensorType::get({}, i32Type);
    auto i32x1Type = RankedTensorType::get({1}, i32Type);
    auto indexTensorType = RankedTensorType::get({rank}, i32Type);

    SmallVector<Value> dimSizes;
    for (int64_t i = 0; i < rank; i++) {
      dimSizes.push_back(stablehlo::GetDimensionSizeOp::create(
          rewriter, loc, i32ScalarType, self,
          rewriter.getI64IntegerAttr(i)));
    }

    auto makeConst = [&](int64_t val) -> Value {
      return stablehlo::ConstantOp::create(
          rewriter, loc, i32ScalarType,
          DenseElementsAttr::get(i32ScalarType,
                                 rewriter.getI32IntegerAttr(val)));
    };

    // Reshape a scalar tensor<i32> to tensor<1xi32> for concatenation.
    auto toR1 = [&](Value scalar) -> Value {
      return stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type, scalar);
    };

    // Left slice: [0,..,0, 1] to [d0,..,dk, padInts[0]+1], stride 1.
    Value left;
    {
      SmallVector<Value> starts, ends, strides;
      for (int64_t i = 0; i < rank; i++) {
        strides.push_back(toR1(makeConst(1)));
        if (i == dim) {
          starts.push_back(toR1(makeConst(1)));
          ends.push_back(toR1(makeConst(padInts[0] + 1)));
        } else {
          starts.push_back(toR1(makeConst(0)));
          ends.push_back(toR1(dimSizes[i]));
        }
      }
      auto startTensor = stablehlo::ConcatenateOp::create(
          rewriter, loc, indexTensorType, starts,
          rewriter.getI64IntegerAttr(0));
      auto endTensor = stablehlo::ConcatenateOp::create(
          rewriter, loc, indexTensorType, ends,
          rewriter.getI64IntegerAttr(0));
      auto stridesTensor = stablehlo::ConcatenateOp::create(
          rewriter, loc, indexTensorType, strides,
          rewriter.getI64IntegerAttr(0));

      SmallVector<int64_t> leftShape(selfTy.getShape().begin(),
                                     selfTy.getShape().end());
      leftShape[dim] = padInts[0];
      auto leftTy = RankedTensorType::get(leftShape, selfTy.getElementType());

      left = stablehlo::RealDynamicSliceOp::create(
          rewriter, loc, leftTy, self, startTensor, endTensor, stridesTensor);
      left = stablehlo::ReverseOp::create(rewriter, loc, left,
                                          ArrayRef<int64_t>({dim}));
    }

    // Right slice: [0,..,0, dimSize-1-padInts[1]] to [d0,..,dk, dimSize-1].
    Value right;
    {
      Value lastDim = dimSizes[dim];
      Value rightStart = stablehlo::SubtractOp::create(
          rewriter, loc, lastDim, makeConst(1 + padInts[1]));
      Value rightEnd = stablehlo::SubtractOp::create(
          rewriter, loc, lastDim, makeConst(1));

      SmallVector<Value> starts, ends, strides;
      for (int64_t i = 0; i < rank; i++) {
        strides.push_back(toR1(makeConst(1)));
        if (i == dim) {
          starts.push_back(toR1(rightStart));
          ends.push_back(toR1(rightEnd));
        } else {
          starts.push_back(toR1(makeConst(0)));
          ends.push_back(toR1(dimSizes[i]));
        }
      }
      auto startTensor = stablehlo::ConcatenateOp::create(
          rewriter, loc, indexTensorType, starts,
          rewriter.getI64IntegerAttr(0));
      auto endTensor = stablehlo::ConcatenateOp::create(
          rewriter, loc, indexTensorType, ends,
          rewriter.getI64IntegerAttr(0));
      auto stridesTensor = stablehlo::ConcatenateOp::create(
          rewriter, loc, indexTensorType, strides,
          rewriter.getI64IntegerAttr(0));

      SmallVector<int64_t> rightShape(selfTy.getShape().begin(),
                                      selfTy.getShape().end());
      rightShape[dim] = padInts[1];
      auto rightTy =
          RankedTensorType::get(rightShape, selfTy.getElementType());

      right = stablehlo::RealDynamicSliceOp::create(
          rewriter, loc, rightTy, self, startTensor, endTensor, stridesTensor);
      right = stablehlo::ReverseOp::create(rewriter, loc, right,
                                           ArrayRef<int64_t>({dim}));
    }

    Value result = stablehlo::ConcatenateOp::create(
        rewriter, loc, ValueRange{left, self, right}, dim);
    rewriter.replaceOp(op, result);
    return success();
  }
}

template <>
LogicalResult ConvertAtenOp<AtenGeluBackwardOp>::matchAndRewrite(
    AtenGeluBackwardOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  Value input = adaptor.getSelf();
  auto outType =
      cast<TensorType>(this->getTypeConverter()->convertType(op.getType()));
  if (!outType) {
    return op.emitError("only tensor type is supported");
  }
  // TODO: Handle approximate.
  std::string approximate;
  if (!matchPattern(op.getApproximate(), m_TorchConstantStr(approximate)) ||
      approximate != "none") {
    return rewriter.notifyMatchFailure(op, "Unsupported value of approximate");
  }
  // Create constant value
  Value kAlpha =
      hlo::getConstantLike(rewriter, loc, 0.70710678118654752440, input);
  Value cstAlpha0 =
      hlo::getConstantLike(rewriter, loc, 1.12837916709551257390, input);
  Value half = hlo::getConstantLike(rewriter, loc, .5, input);
  Value one = hlo::getConstantLike(rewriter, loc, 1.0, input);
  Value negHalf = hlo::getConstantLike(rewriter, loc, -0.5, input);

  // Compute
  Value kBeta0 =
      stablehlo::MulOp::create(rewriter, loc, outType, kAlpha, cstAlpha0);
  Value kBeta = stablehlo::MulOp::create(rewriter, loc, outType, kBeta0, half);
  Value erfArg = stablehlo::MulOp::create(rewriter, loc, outType, kAlpha,
                                          adaptor.getSelf());
  Value erf = mlir::chlo::ErfOp::create(rewriter, loc, outType, erfArg);
  Value erfAdd = stablehlo::AddOp::create(rewriter, loc, outType, erf, one);
  Value cdf = stablehlo::MulOp::create(rewriter, loc, outType, erfAdd, half);
  Value inputSquared = stablehlo::MulOp::create(
      rewriter, loc, outType, adaptor.getSelf(), adaptor.getSelf());
  Value negHalfInputSquared =
      stablehlo::MulOp::create(rewriter, loc, outType, inputSquared, negHalf);
  Value expRes =
      stablehlo::ExpOp::create(rewriter, loc, outType, negHalfInputSquared);
  Value pdf = stablehlo::MulOp::create(rewriter, loc, outType, kBeta, expRes);
  Value pdfTimesInput =
      stablehlo::MulOp::create(rewriter, loc, outType, pdf, adaptor.getSelf());
  Value pdfTimesInputAddCdf =
      stablehlo::AddOp::create(rewriter, loc, outType, pdfTimesInput, cdf);
  rewriter.replaceOpWithNewOp<stablehlo::MulOp>(
      op, outType, adaptor.getGradOutput(), pdfTimesInputAddCdf);
  return success();
}

// Converts `aten.empty.memory_format` to `tensor.empty` op.
template <>
LogicalResult ConvertAtenOp<AtenEmptyMemoryFormatOp>::matchAndRewrite(
    AtenEmptyMemoryFormatOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {

  // TODO: Add support pin_memory and memory_format features.
  // At this point all tensors should have value semantics, and hence the
  // `layout` check can be ignored.

  // The pin_memory should be either `False` or `none`.
  bool pinMemory;
  if (!isa<Torch::NoneType>(op.getPinMemory().getType()) &&
      (!matchPattern(op.getPinMemory(), m_TorchConstantBool(&pinMemory)) ||
       pinMemory))
    return rewriter.notifyMatchFailure(
        op, "unimplemented: pin_memory must be either None or false");

  // Only `none`, `contiguous` and `preserve` memory_format is supported.
  if (!isa<Torch::NoneType>(op.getMemoryFormat().getType())) {
    int64_t memoryFormat;
    if (!matchPattern(op.getMemoryFormat(), m_TorchConstantInt(&memoryFormat)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: the memory format should be specified in "
              "an integer constant");
    if (memoryFormat != torch_upstream::MemoryFormat::Contiguous &&
        memoryFormat != torch_upstream::MemoryFormat::Preserve)
      return rewriter.notifyMatchFailure(
          op, "unimplemented: only none, contiguous and preserve "
              "memory_format is supported");
  }

  if (!isa<Torch::NoneType>(op.getDevice().getType())) {
    std::string device;
    if (!matchPattern(op.getDevice(), m_TorchConstantDevice(device)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: device must be a constant str");
  }

  // TODO: Add support for non-strided layout.
  // torch.layout is by default strided i.e. 0.
  if (!isa<Torch::NoneType>(op.getLayout().getType())) {
    int64_t tensorLayout;
    if (!matchPattern(op.getLayout(), m_TorchConstantInt(&tensorLayout)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: layout must be a constant");
    else if (tensorLayout != torch_upstream::Layout::Strided)
      return rewriter.notifyMatchFailure(
          op, "unimplemented: layout is expected to be strided");
  }

  Location loc = op.getLoc();
  const TypeConverter *typeConverter = this->getTypeConverter();
  SmallVector<Value> resultSizeTorchInt, resultSize, resultSizeIndex;
  if (!getListConstructElements(op.getSize(), resultSizeTorchInt)) {
    return rewriter.notifyMatchFailure(
        op, "unimplemented: size must be constructed using ListConstruct");
  }
  resultSize =
      getTypeConvertedValues(rewriter, loc, typeConverter, resultSizeTorchInt);
  for (auto size : resultSize)
    resultSizeIndex.push_back(castIntToIndex(rewriter, loc, size));

  auto resultType =
      cast<RankedTensorType>(typeConverter->convertType(op.getType()));
  Type resultElementType;
  if (isa<Torch::NoneType>(op.getDtype().getType())) {
    resultElementType = resultType.getElementType();
  } else {
    int64_t dtypeInt;
    if (!matchPattern(op.getDtype(), m_TorchConstantInt(&dtypeInt)))
      return rewriter.notifyMatchFailure(
          op, "unimplemented: dtype must be a constant integer or none");
    FailureOr<Type> maybeResultElementType =
        torch_to_stablehlo::getBackendTypeForScalarType(
            op->getContext(), (torch_upstream::ScalarType)dtypeInt);
    if (failed(maybeResultElementType)) {
      return rewriter.notifyMatchFailure(
          op, "unable to convert `dtypeInt` to builtin type");
    }
    resultElementType = *maybeResultElementType;
  }

  // Create an uninitialized tensor of `resultSize` shape.
  Value initTensor = tensor::EmptyOp::create(
      rewriter, loc, getAsOpFoldResult(resultSizeIndex), resultElementType);
  rewriter.replaceOpWithNewOp<tensor::CastOp>(op, resultType, initTensor);
  return success();
}

// RuntimeAssertOp
namespace {
class ConvertRuntimeAssertOp : public OpConversionPattern<RuntimeAssertOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(RuntimeAssertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool condition;
    if (matchPattern(op.getCondition(), m_TorchConstantBool(&condition))) {
      if (!condition) {
        return op->emitError("condition must be true");
      }
    }
    rewriter.eraseOp(op);
    return success();
  }
};
} // namespace

// AtenFillScalarOp
template <>
LogicalResult ConvertAtenOp<AtenFillScalarOp>::matchAndRewrite(
    AtenFillScalarOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto outType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  auto dtype = outType.getElementType();
  Value scalarTensor =
      hlo::scalarToStablehloTensor(rewriter, op, adaptor.getValue(), dtype);
  Value shapeTensor =
      shape::ShapeOfOp::create(rewriter, op->getLoc(), adaptor.getSelf());
  Value bcastScalar = stablehlo::DynamicBroadcastInDimOp::create(
      rewriter, op->getLoc(), outType, scalarTensor, shapeTensor,
      rewriter.getDenseI64ArrayAttr({}));
  rewriter.replaceOp(op, bcastScalar);
  return success();
}

// AtenFillTensorOp
template <>
LogicalResult ConvertAtenOp<AtenFillTensorOp>::matchAndRewrite(
    AtenFillTensorOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto outType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  Value valueTensor = hlo::promoteType(
      rewriter, op->getLoc(), adaptor.getValue(), outType.getElementType());
  auto valueTensorType = cast<RankedTensorType>(valueTensor.getType());
  if (valueTensorType.getRank() != 0) {
    return rewriter.notifyMatchFailure(op, "value tensor must be rank 0");
  }
  Value shapeTensor =
      shape::ShapeOfOp::create(rewriter, op->getLoc(), adaptor.getSelf());
  Value bcastValue = stablehlo::DynamicBroadcastInDimOp::create(
      rewriter, op->getLoc(), outType, valueTensor, shapeTensor,
      rewriter.getDenseI64ArrayAttr({}));
  rewriter.replaceOp(op, bcastValue);
  return success();
}

// AtenFlipOp
template <>
LogicalResult ConvertAtenOp<AtenFlipOp>::matchAndRewrite(
    AtenFlipOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value self = adaptor.getSelf();
  auto outType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  SmallVector<int64_t> dims;
  if (!matchPattern(op.getDims(), m_TorchListOfConstantInts(dims))) {
    return rewriter.notifyMatchFailure(op, "dims must be a list of const int");
  }
  for (unsigned i = 0, e = dims.size(); i < e; i++) {
    dims[i] = toPositiveDim(dims[i], outType.getRank());
    if (!isValidDim(dims[i], outType.getRank())) {
      return rewriter.notifyMatchFailure(op, "dim is statically invalid");
    }
  }

  rewriter.replaceOpWithNewOp<stablehlo::ReverseOp>(op, outType, self, dims);
  return success();
}

// AtenFmodTensorOp
// torch.fmod(a, b) == a - a.div(b, rounding_mode="trunc") * b
template <>
LogicalResult ConvertAtenOp<AtenFmodTensorOp>::matchAndRewrite(
    AtenFmodTensorOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto loc = op->getLoc();
  Value lhs = adaptor.getSelf();
  Value rhs = adaptor.getOther();

  auto resultType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  lhs = hlo::promoteType(rewriter, op->getLoc(), lhs,
                         resultType.getElementType());
  rhs = hlo::promoteType(rewriter, op->getLoc(), rhs,
                         resultType.getElementType());

  stablehlo::MulOp mul;
  auto div = stablehlo::DivOp::create(rewriter, loc, lhs, rhs);
  if (isa<mlir::FloatType>(resultType.getElementType())) {
    // rounding mode is trunc
    auto sign = stablehlo::SignOp::create(rewriter, loc, div);
    auto abs = stablehlo::AbsOp::create(rewriter, loc, div);
    auto floor = stablehlo::FloorOp::create(rewriter, loc, abs);
    auto trunc = stablehlo::MulOp::create(rewriter, loc, sign, floor);
    mul = stablehlo::MulOp::create(rewriter, loc, trunc, rhs);
  } else {
    mul = stablehlo::MulOp::create(rewriter, loc, div, rhs);
  }
  rewriter.replaceOpWithNewOp<stablehlo::SubtractOp>(op, lhs, mul);
  return success();
}

// AtenFmodScalarOp
template <>
LogicalResult ConvertAtenOp<AtenFmodScalarOp>::matchAndRewrite(
    AtenFmodScalarOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  auto loc = op->getLoc();
  Value lhs = adaptor.getSelf();
  Value rhs = adaptor.getOther();

  auto resultType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  lhs = hlo::promoteType(rewriter, op->getLoc(), lhs,
                         resultType.getElementType());

  rhs = hlo::scalarToStablehloTensor(rewriter, op, rhs,
                                     resultType.getElementType());
  if (resultType.hasStaticShape()) {
    rhs = hlo::promoteAndBroadcast(rewriter, rhs, resultType, std::nullopt);
  } else {
    auto dimSizes = hlo::getDimSizesOfTensor(rewriter, op, lhs,
                                             options.dimSizeIndexBits);
    if (failed(dimSizes))
      return failure();
    Value shapeTensor =
        tensor::FromElementsOp::create(rewriter, loc, *dimSizes);
    rhs = hlo::promoteAndBroadcast(rewriter, rhs, resultType, shapeTensor);
  }

  stablehlo::MulOp mul;
  auto div = stablehlo::DivOp::create(rewriter, loc, lhs, rhs);
  if (isa<mlir::FloatType>(resultType.getElementType())) {

    auto sign = stablehlo::SignOp::create(rewriter, loc, div);
    auto abs = stablehlo::AbsOp::create(rewriter, loc, div);
    auto floor = stablehlo::FloorOp::create(rewriter, loc, abs);
    auto trunc = stablehlo::MulOp::create(rewriter, loc, sign, floor);
    mul = stablehlo::MulOp::create(rewriter, loc, trunc, rhs);
  } else {
    mul = stablehlo::MulOp::create(rewriter, loc, div, rhs);
  }
  rewriter.replaceOpWithNewOp<stablehlo::SubtractOp>(op, lhs, mul);
  return success();
}

// AtenBitwiseLeftShiftTensorOp
template <>
LogicalResult ConvertAtenOp<AtenBitwiseLeftShiftTensorOp>::matchAndRewrite(
    AtenBitwiseLeftShiftTensorOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value lhs = adaptor.getSelf();
  Value rhs = adaptor.getOther();

  auto resultType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  lhs = hlo::promoteAndBroadcast(rewriter, lhs, resultType, std::nullopt);
  rhs = hlo::promoteAndBroadcast(rewriter, rhs, resultType, std::nullopt);
  rewriter.replaceOpWithNewOp<stablehlo::ShiftLeftOp>(op, lhs, rhs);
  return success();
}

// AtenBitwiseRightShiftTensorOp
template <>
LogicalResult ConvertAtenOp<AtenBitwiseRightShiftTensorOp>::matchAndRewrite(
    AtenBitwiseRightShiftTensorOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value lhs = adaptor.getSelf();
  Value rhs = adaptor.getOther();

  auto resultType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  lhs = hlo::promoteAndBroadcast(rewriter, lhs, resultType, std::nullopt);
  rhs = hlo::promoteAndBroadcast(rewriter, rhs, resultType, std::nullopt);
  rewriter.replaceOpWithNewOp<stablehlo::ShiftRightArithmeticOp>(op, lhs, rhs);
  return success();
}

// Aten__Rshift__TensorOp — same semantics as bitwise_right_shift.Tensor
template <>
LogicalResult ConvertAtenOp<Aten__Rshift__TensorOp>::matchAndRewrite(
    Aten__Rshift__TensorOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value lhs = adaptor.getSelf();
  Value rhs = adaptor.getOther();

  auto resultType =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  lhs = hlo::promoteAndBroadcast(rewriter, lhs, resultType, std::nullopt);
  rhs = hlo::promoteAndBroadcast(rewriter, rhs, resultType, std::nullopt);
  rewriter.replaceOpWithNewOp<stablehlo::ShiftRightArithmeticOp>(op, lhs, rhs);
  return success();
}

template <>
LogicalResult ConvertAtenOp<AtenTrilOp>::matchAndRewrite(
    AtenTrilOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {

  Location loc = op.getLoc();

  Value self = adaptor.getSelf();

  auto selfTy = cast<RankedTensorType>(self.getType());
  ArrayRef<int64_t> selfShape = selfTy.getShape();
  int64_t selfRank = selfTy.getRank();
  auto iotaElementTy = mlir::IntegerType::get(op.getContext(), 64);

  auto resTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  auto resElemTy = resTy.getElementType();

  Value diagonal = adaptor.getDiagonal();
  Value diagonalTensor =
      tensor::FromElementsOp::create(rewriter, loc, diagonal).getResult();

  if (selfTy.hasStaticShape()) {
    // Static path.
    auto iotaTy = RankedTensorType::get(
        {selfShape[selfRank - 2], selfShape[selfRank - 1]}, iotaElementTy);
    Value colIdxTensor =
        stablehlo::IotaOp::create(rewriter, loc, iotaTy, 1).getResult();
    Value rowIdxTensor =
        stablehlo::IotaOp::create(rewriter, loc, iotaTy, 0).getResult();

    Value shiftedRowIdxTensor = chlo::BroadcastAddOp::create(
        rewriter, loc, rowIdxTensor, diagonalTensor,
        rewriter.getDenseI64ArrayAttr({1}));

    auto cmpDirectionAttr = stablehlo::ComparisonDirectionAttr::get(
        rewriter.getContext(), stablehlo::ComparisonDirection::LE);
    auto cmpTypeAttr = stablehlo::ComparisonTypeAttr::get(
        rewriter.getContext(), stablehlo::ComparisonType::SIGNED);
    auto cmpTy = iotaTy.clone(rewriter.getI1Type());
    Value cmpRes = stablehlo::CompareOp::create(
        rewriter, loc, cmpTy, colIdxTensor, shiftedRowIdxTensor,
        cmpDirectionAttr, cmpTypeAttr);

    auto bcastTy = resTy.clone(rewriter.getI1Type());
    auto bcastAttr =
        rewriter.getDenseI64ArrayAttr({selfRank - 2, selfRank - 1});
    Value bcastedCmpRes = stablehlo::BroadcastInDimOp::create(
        rewriter, loc, bcastTy, cmpRes, bcastAttr);

    Value zeroTensor;
    if (isa<mlir::FloatType>(resElemTy)) {
      auto constAttr = SplatElementsAttr::get(
          resTy, llvm::APFloat::getZero(
                     cast<FloatType>(resElemTy).getFloatSemantics(), false));
      zeroTensor =
          stablehlo::ConstantOp::create(rewriter, loc, resTy, constAttr);
    } else if (isa<mlir::IntegerType>(resElemTy)) {
      auto constAttr = SplatElementsAttr::get(
          resTy,
          llvm::APInt::getZero(cast<mlir::IntegerType>(resElemTy).getWidth()));
      zeroTensor =
          stablehlo::ConstantOp::create(rewriter, loc, resTy, constAttr);
    } else {
      return op.emitError("element type is not float or integer");
    }

    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(
        op.getOperation(), resTy, bcastedCmpRes, self, zeroTensor);
    return success();
  } else {
    // Dynamic path: use DynamicIotaOp + DynamicBroadcastInDimOp.
    auto i32Type = rewriter.getI32Type();
    auto i32ScalarType = RankedTensorType::get({}, i32Type);
    auto i32x1Type = RankedTensorType::get({1}, i32Type);

    // Build shape tensor [rows, cols] for the iota.
    Value rowDim = stablehlo::GetDimensionSizeOp::create(
        rewriter, loc, i32ScalarType, self,
        rewriter.getI64IntegerAttr(selfRank - 2));
    Value colDim = stablehlo::GetDimensionSizeOp::create(
        rewriter, loc, i32ScalarType, self,
        rewriter.getI64IntegerAttr(selfRank - 1));
    Value rowDimR =
        stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type, rowDim);
    Value colDimR =
        stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type, colDim);
    auto iotaShapeType = RankedTensorType::get({2}, i32Type);
    Value iotaShape = stablehlo::ConcatenateOp::create(
        rewriter, loc, iotaShapeType, ValueRange{rowDimR, colDimR},
        rewriter.getI64IntegerAttr(0));

    // Create dynamic iota for row and col indices.
    auto iotaTy = RankedTensorType::get(
        {selfShape[selfRank - 2], selfShape[selfRank - 1]}, iotaElementTy);
    Value colIdxTensor = stablehlo::DynamicIotaOp::create(
        rewriter, loc, iotaTy, iotaShape, rewriter.getI64IntegerAttr(1));
    Value rowIdxTensor = stablehlo::DynamicIotaOp::create(
        rewriter, loc, iotaTy, iotaShape, rewriter.getI64IntegerAttr(0));

    // shiftedRow = row + diagonal
    Value shiftedRowIdxTensor = chlo::BroadcastAddOp::create(
        rewriter, loc, rowIdxTensor, diagonalTensor,
        rewriter.getDenseI64ArrayAttr({1}));

    // mask = (col <= shiftedRow)
    auto cmpDirectionAttr = stablehlo::ComparisonDirectionAttr::get(
        rewriter.getContext(), stablehlo::ComparisonDirection::LE);
    auto cmpTypeAttr = stablehlo::ComparisonTypeAttr::get(
        rewriter.getContext(), stablehlo::ComparisonType::SIGNED);
    auto cmpTy = iotaTy.clone(rewriter.getI1Type());
    Value cmpRes = stablehlo::CompareOp::create(
        rewriter, loc, cmpTy, colIdxTensor, shiftedRowIdxTensor,
        cmpDirectionAttr, cmpTypeAttr);

    // Build full output shape tensor for broadcast.
    SmallVector<Value> dimSlices;
    for (int64_t i = 0; i < selfRank; i++) {
      Value dimVal = stablehlo::GetDimensionSizeOp::create(
          rewriter, loc, i32ScalarType, self,
          rewriter.getI64IntegerAttr(i));
      dimSlices.push_back(
          stablehlo::ReshapeOp::create(rewriter, loc, i32x1Type, dimVal));
    }
    auto fullShapeType = RankedTensorType::get({selfRank}, i32Type);
    Value fullShape = stablehlo::ConcatenateOp::create(
        rewriter, loc, fullShapeType, dimSlices,
        rewriter.getI64IntegerAttr(0));

    // Broadcast mask to full output shape.
    auto bcastTy = resTy.clone(rewriter.getI1Type());
    auto bcastAttr =
        rewriter.getDenseI64ArrayAttr({selfRank - 2, selfRank - 1});
    Value bcastedCmpRes = stablehlo::DynamicBroadcastInDimOp::create(
        rewriter, loc, bcastTy, cmpRes, fullShape, bcastAttr);

    // Create zero tensor via broadcast from scalar.
    auto scalarType = RankedTensorType::get({}, resElemTy);
    Value scalarZero;
    if (isa<mlir::FloatType>(resElemTy)) {
      scalarZero = stablehlo::ConstantOp::create(
          rewriter, loc, scalarType,
          DenseElementsAttr::get(
              scalarType,
              APFloat::getZero(
                  cast<FloatType>(resElemTy).getFloatSemantics(), false)));
    } else if (isa<mlir::IntegerType>(resElemTy)) {
      scalarZero = stablehlo::ConstantOp::create(
          rewriter, loc, scalarType,
          DenseElementsAttr::get(
              scalarType,
              APInt::getZero(
                  cast<mlir::IntegerType>(resElemTy).getWidth())));
    } else {
      return op.emitError("element type is not float or integer");
    }
    Value zeroTensor = stablehlo::DynamicBroadcastInDimOp::create(
        rewriter, loc, resTy, scalarZero, fullShape,
        rewriter.getDenseI64ArrayAttr({}));

    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(
        op.getOperation(), resTy, bcastedCmpRes, self, zeroTensor);
    return success();
  }
}

template <>
LogicalResult ConvertAtenOp<AtenIsfiniteOp>::matchAndRewrite(
    AtenIsfiniteOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value self = adaptor.getSelf();
  auto selfTy = cast<RankedTensorType>(self.getType());
  if (!selfTy)
    return rewriter.notifyMatchFailure(
        op, "Only Tensor types are currently supported");

  auto outType =
      dyn_cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));
  Type outElemTy = outType.getElementType();
  if (!outElemTy.isInteger(1)) {
    return rewriter.notifyMatchFailure(
        op, "Only i1 output element type is supported");
  }

  rewriter.replaceOpWithNewOp<stablehlo::IsFiniteOp>(op.getOperation(), outType,
                                                     self);

  return success();
}

template <>
LogicalResult ConvertAtenOp<Aten_ConjOp>::matchAndRewrite(
    Aten_ConjOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  Value self = adaptor.getSelf();
  auto selfTy = cast<RankedTensorType>(self.getType());
  auto resultTy =
      cast<RankedTensorType>(getTypeConverter()->convertType(op.getType()));

  if (!isa<ComplexType>(selfTy.getElementType())) {
    rewriter.replaceOp(op, self);
    return success();
  }

  auto loc = op.getLoc();
  auto realPart = stablehlo::RealOp::create(rewriter, loc, self);
  auto imagPart = stablehlo::ImagOp::create(rewriter, loc, self);
  auto negImagPart = stablehlo::NegOp::create(rewriter, loc, imagPart);
  auto result = stablehlo::ComplexOp::create(rewriter, loc, resultTy, realPart,
                                             negImagPart);

  rewriter.replaceOp(op, result);
  return success();
}

void mlir::torch::torch_to_stablehlo::populateBasicOpPatternsAndLegality(
    TypeConverter &typeConverter, RewritePatternSet &patterns,
    ConversionTarget &target, const TorchToStablehloOptions &options) {
  MLIRContext *context = patterns.getContext();

  target.addIllegalOp<AtenTransposeIntOp>();
  patterns.add<ConvertAtenTransposeIntOp>(typeConverter, context);
  target.addIllegalOp<RuntimeAssertOp>();
  patterns.add<ConvertRuntimeAssertOp>(typeConverter, context);

#define INSERT_UNARY_PATTERN(AtenOp, StablehloOp)                              \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenUnaryOp<AtenOp, StablehloOp>>(typeConverter, context)
  INSERT_UNARY_PATTERN(AtenNegOp, stablehlo::NegOp);
  INSERT_UNARY_PATTERN(AtenLogicalNotOp, stablehlo::NotOp);
  INSERT_UNARY_PATTERN(AtenBitwiseNotOp, stablehlo::NotOp);
  INSERT_UNARY_PATTERN(AtenAbsOp, stablehlo::AbsOp);
  INSERT_UNARY_PATTERN(AtenExpm1Op, stablehlo::Expm1Op);
#undef INSERT_UNARY_PATTERN

#define INSERT_UNARY_ROUND_LIKE_PATTERN(AtenOp, StablehloOp)                   \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenRoundLikeFPOnlyOp<AtenOp, StablehloOp>>(             \
      typeConverter, context)
  INSERT_UNARY_ROUND_LIKE_PATTERN(AtenCeilOp, stablehlo::CeilOp);
  INSERT_UNARY_ROUND_LIKE_PATTERN(AtenFloorOp, stablehlo::FloorOp);
  INSERT_UNARY_ROUND_LIKE_PATTERN(AtenRoundOp, stablehlo::RoundNearestEvenOp);
#undef INSERT_UNARY_ROUND_LIKE_PATTERN

#define INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenOp, StablehloOp)                \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenUnaryPromoteToFPOp<AtenOp, StablehloOp>>(            \
      typeConverter, context)
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenLogOp, stablehlo::LogOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenLog1pOp, stablehlo::Log1pOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenExpOp, stablehlo::ExpOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenSqrtOp, stablehlo::SqrtOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenRsqrtOp, stablehlo::RsqrtOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenSigmoidOp, stablehlo::LogisticOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenTanhOp, stablehlo::TanhOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenSinOp, stablehlo::SineOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenCosOp, stablehlo::CosineOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenTanOp, chlo::TanOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenAsinOp, chlo::AsinOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenSinhOp, chlo::SinhOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenAcosOp, chlo::AcosOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenCoshOp, chlo::CoshOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenAtanOp, chlo::AtanOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenAsinhOp, chlo::AsinhOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenAcoshOp, chlo::AcoshOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenAtanhOp, chlo::AtanhOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenErfcOp, chlo::ErfcOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenErfinvOp, chlo::ErfInvOp);
  INSERT_UNARY_PROMOTE_TO_FP_PATTERN(AtenSpecial_i1eOp, chlo::BesselI1eOp);
#undef INSERT_UNARY_PROMOTE_TO_FP_PATTERN

#define INSERT_CONSTANT_FILL_PATTERN(AtenOp, fillVal)                          \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenConstPatternOp<AtenOp, fillVal>>(typeConverter,      \
                                                           context)
  INSERT_CONSTANT_FILL_PATTERN(AtenOnesOp, 1);
  INSERT_CONSTANT_FILL_PATTERN(AtenZerosOp, 0);
#undef INSERT_CONSTANT_FILL_PATTERN

#define INSERT_TENSOR_TO_SCALAR_PATTERN(AtenOp)                                \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenTensorToScalarLikeOp<AtenOp>>(typeConverter, context)

  INSERT_TENSOR_TO_SCALAR_PATTERN(AtenIntTensorOp);
  INSERT_TENSOR_TO_SCALAR_PATTERN(AtenFloatTensorOp);
  INSERT_TENSOR_TO_SCALAR_PATTERN(AtenBoolTensorOp);
#undef INSERT_TENSOR_TO_SCALAR_PATTERN

#define INSERT_BINARY_ADDSUB_PATTERN(AtenOp, ChloOp)                           \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenAddSubOp<AtenOp, ChloOp>>(typeConverter, context)
  INSERT_BINARY_ADDSUB_PATTERN(AtenAddTensorOp, chlo::BroadcastAddOp);
  INSERT_BINARY_ADDSUB_PATTERN(AtenAddScalarOp, chlo::BroadcastAddOp);
  INSERT_BINARY_ADDSUB_PATTERN(AtenSubTensorOp, chlo::BroadcastSubOp);
  INSERT_BINARY_ADDSUB_PATTERN(AtenSubScalarOp, chlo::BroadcastSubOp);
  INSERT_BINARY_ADDSUB_PATTERN(AtenRsubScalarOp, chlo::BroadcastSubOp);
#undef INSERT_BINARY_ADDSUB_PATTERN

#define INSERT_BINARY_MULDIV_PATTERN(AtenOp, ChloOp)                           \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenMulDivOp<AtenOp, ChloOp>>(typeConverter, context)
  INSERT_BINARY_MULDIV_PATTERN(AtenMulTensorOp, chlo::BroadcastMulOp);
  INSERT_BINARY_MULDIV_PATTERN(AtenMulScalarOp, chlo::BroadcastMulOp);
  INSERT_BINARY_MULDIV_PATTERN(AtenDivTensorOp, chlo::BroadcastDivOp);
  INSERT_BINARY_MULDIV_PATTERN(AtenDivTensorModeOp, chlo::BroadcastDivOp);
  INSERT_BINARY_MULDIV_PATTERN(AtenDivScalarOp, chlo::BroadcastDivOp);
  INSERT_BINARY_MULDIV_PATTERN(AtenDivScalarModeOp, chlo::BroadcastDivOp);
  INSERT_BINARY_MULDIV_PATTERN(AtenRemainderTensorOp, chlo::BroadcastRemOp);
  INSERT_BINARY_MULDIV_PATTERN(AtenRemainderScalarOp, chlo::BroadcastRemOp);
#undef INSERT_BINARY_MULDIV_PATTERN

#define INSERT_BINARY_COMPARE_PATTERN(AtenOp)                                  \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenCompareOp<AtenOp>>(typeConverter, context)

  INSERT_BINARY_COMPARE_PATTERN(AtenGtTensorOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenGtScalarOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenGeTensorOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenGeScalarOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenLtTensorOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenLtScalarOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenLeTensorOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenLeScalarOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenEqTensorOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenEqScalarOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenNeTensorOp);
  INSERT_BINARY_COMPARE_PATTERN(AtenNeScalarOp);
#undef INSERT_BINARY_COMPARE_PATTERN

#define INSERT_BINARY_LOGICAL_PATTERN(AtenOp, ChloOp)                          \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenLogicalBinaryOp<AtenOp, ChloOp>>(typeConverter,      \
                                                           context)

  INSERT_BINARY_LOGICAL_PATTERN(AtenLogicalOrOp, chlo::BroadcastOrOp);
  INSERT_BINARY_LOGICAL_PATTERN(AtenLogicalAndOp, chlo::BroadcastAndOp);
  INSERT_BINARY_LOGICAL_PATTERN(AtenLogicalXorOp, chlo::BroadcastXorOp);
  INSERT_BINARY_LOGICAL_PATTERN(AtenBitwiseOrScalarOp, chlo::BroadcastOrOp);
  INSERT_BINARY_LOGICAL_PATTERN(AtenBitwiseAndScalarOp, chlo::BroadcastAndOp);
  INSERT_BINARY_LOGICAL_PATTERN(AtenBitwiseXorScalarOp, chlo::BroadcastXorOp);

#undef INSERT_BINARY_LOGICAL_PATTERN

#define INSERT_BINARY_POW_PATTERN(AtenOp)                                      \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenPowOp<AtenOp>>(typeConverter, context)
  INSERT_BINARY_POW_PATTERN(AtenPowTensorScalarOp);
  INSERT_BINARY_POW_PATTERN(AtenPowTensorTensorOp);
  INSERT_BINARY_POW_PATTERN(AtenPowScalarOp);
#undef INSERT_BINARY_ADDSUB_PATTERN

#define INSERT_ATENOP_PATTERN(AtenOp)                                          \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenOp<AtenOp>>(typeConverter, context, options)

  INSERT_ATENOP_PATTERN(AtenBroadcastToOp);
  INSERT_ATENOP_PATTERN(AtenPermuteOp);
  INSERT_ATENOP_PATTERN(AtenNextafterOp);
  INSERT_ATENOP_PATTERN(AtenDigammaOp);
  INSERT_ATENOP_PATTERN(AtenSpecial_zetaOp);

  INSERT_ATENOP_PATTERN(ValueTensorLiteralOp);
  INSERT_ATENOP_PATTERN(AtenTensorIntOp);
  INSERT_ATENOP_PATTERN(AtenReciprocalOp);
  INSERT_ATENOP_PATTERN(PrimNumToTensorScalarOp);
  INSERT_ATENOP_PATTERN(AtenScalarImplicitOp);
  INSERT_ATENOP_PATTERN(AtenCloneOp);
  INSERT_ATENOP_PATTERN(AtenContiguousOp);
  INSERT_ATENOP_PATTERN(AtenConstantPadNdOp);
  INSERT_ATENOP_PATTERN(AtenReflectionPad1dOp);

  INSERT_ATENOP_PATTERN(AtenReluOp);
  INSERT_ATENOP_PATTERN(AtenGeluOp);
  INSERT_ATENOP_PATTERN(AtenLog2Op);
  INSERT_ATENOP_PATTERN(AtenLog10Op);
  INSERT_ATENOP_PATTERN(AtenXlogyTensorOp);
  INSERT_ATENOP_PATTERN(AtenLogitOp);
  INSERT_ATENOP_PATTERN(AtenErfOp);
  INSERT_ATENOP_PATTERN(AtenGeluBackwardOp);

  INSERT_ATENOP_PATTERN(AtenCatOp);
  INSERT_ATENOP_PATTERN(AtenClampOp);
  INSERT_ATENOP_PATTERN(AtenClampTensorOp);
  INSERT_ATENOP_PATTERN(AtenArangeStartStepOp);

  INSERT_ATENOP_PATTERN(AtenBatchNormOp);
  INSERT_ATENOP_PATTERN(AtenNativeLayerNormOp);
  INSERT_ATENOP_PATTERN(AtenNumelOp);
  INSERT_ATENOP_PATTERN(AtenSizeIntOp);
  INSERT_ATENOP_PATTERN(AtenToDtypeOp);
  INSERT_ATENOP_PATTERN(AtenWhereSelfOp);
  INSERT_ATENOP_PATTERN(AtenLgammaOp);

  INSERT_ATENOP_PATTERN(AtenEmptyMemoryFormatOp);
  INSERT_ATENOP_PATTERN(AtenFillScalarOp);
  INSERT_ATENOP_PATTERN(AtenFillTensorOp);
  INSERT_ATENOP_PATTERN(AtenFlipOp);
  INSERT_ATENOP_PATTERN(AtenFmodTensorOp);
  INSERT_ATENOP_PATTERN(AtenFmodScalarOp);
  INSERT_ATENOP_PATTERN(AtenBitwiseLeftShiftTensorOp);
  INSERT_ATENOP_PATTERN(AtenBitwiseRightShiftTensorOp);
  INSERT_ATENOP_PATTERN(Aten__Rshift__TensorOp);

  INSERT_ATENOP_PATTERN(AtenTrilOp);
  INSERT_ATENOP_PATTERN(AtenIsfiniteOp);
  INSERT_ATENOP_PATTERN(Aten_ConjOp);
#undef INSERT_ATENOP_PATTERN

#define INSERT_BINARY_BROADCAST_PATTERN(AtenOp, StablehloOp)                   \
  target.addIllegalOp<AtenOp>();                                               \
  patterns.add<ConvertAtenBinaryBroadcastOp<AtenOp, StablehloOp>>(             \
      typeConverter, context)
  INSERT_BINARY_BROADCAST_PATTERN(AtenMaximumOp, chlo::BroadcastMaxOp);
  INSERT_BINARY_BROADCAST_PATTERN(AtenMinimumOp, chlo::BroadcastMinOp);
  INSERT_BINARY_BROADCAST_PATTERN(Aten__And__TensorOp, chlo::BroadcastAndOp);
  INSERT_BINARY_BROADCAST_PATTERN(AtenBitwiseAndTensorOp, chlo::BroadcastAndOp);
  INSERT_BINARY_BROADCAST_PATTERN(AtenBitwiseOrTensorOp, chlo::BroadcastOrOp);
  INSERT_BINARY_BROADCAST_PATTERN(AtenBitwiseXorTensorOp, chlo::BroadcastXorOp);
  INSERT_BINARY_BROADCAST_PATTERN(AtenAtan2Op, chlo::BroadcastAtan2Op);
#undef INSERT_BINARY_BROADCAST_PATTERN
}
