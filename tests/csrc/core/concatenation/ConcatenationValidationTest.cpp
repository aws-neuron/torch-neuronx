#include <gtest/gtest.h>

#include <limits>

#include "torch_neuronx/csrc/core/concatenation/ConcatenationValidation.h"
#include "torch_neuronx/csrc/core/concatenation/IrNodeManager.h"

using namespace torch_neuronx;
using Reason = ConcatenationRejectionReason;

class ConcatenationValidationTest : public ::testing::Test {
 protected:
  IrNodeManager manager;

  std::unique_ptr<StableHloNode> Node(size_t input, size_t output, size_t offset = 0) {
    const std::string text = R"(
module {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)";
    auto input_ptr = reinterpret_cast<void*>(input);
    auto output_ptr = reinterpret_cast<void*>(output);
    auto node = std::make_unique<StableHloNode>(
        "add", "same-operation-key", std::vector<uint8_t>(text.begin(), text.end()),
        std::vector<void*>{input_ptr}, std::vector<void*>{output_ptr}, false, manager.GetContext());
    node->input_data_refs.emplace_back(input_ptr);
    node->output_data_refs.emplace_back(output_ptr);
    node->input_contexts.push_back(
        {4, 16, 4, {4}, offset, c10::TensorOptions().dtype(c10::kFloat), true});
    node->output_contexts.push_back(node->input_contexts.front());
    return node;
  }
};

TEST_F(ConcatenationValidationTest, SharedRegionsAreCheckedAfterAddressChanges) {
  auto first = Node(1, 2);
  auto second = Node(1, 3, 4);
  auto relocated_first = Node(10, 20);
  auto relocated_second = Node(10, 30, 4);
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::SharedRegionMismatch);
  EXPECT_EQ(GetStorageRejectionReason({relocated_first.get(), relocated_second.get()}),
            Reason::SharedRegionMismatch);
}

TEST_F(ConcatenationValidationTest, IndependentStoragePassesAfterSharedStorageRejection) {
  auto first = Node(1, 2);
  auto shared = Node(1, 3, 4);
  auto independent = Node(4, 3, 4);
  EXPECT_EQ(GetStorageRejectionReason({first.get(), shared.get()}), Reason::SharedRegionMismatch);
  EXPECT_FALSE(GetStorageRejectionReason({first.get(), independent.get()}));
}

TEST_F(ConcatenationValidationTest, ExactRegionCanPassWithAnIntermediateReader) {
  auto writer = Node(1, 2, 4);
  auto reader = Node(2, 3, 4);
  EXPECT_FALSE(GetStorageRejectionReason({writer.get(), reader.get()}));
}

TEST_F(ConcatenationValidationTest, ChangedOffsetsAreCheckedOnEveryAttempt) {
  auto first = Node(1, 2);
  auto second = Node(1, 3);
  EXPECT_FALSE(GetStorageRejectionReason({first.get(), second.get()}));
  second->input_contexts.front().storage_offset = 8;
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::SharedRegionMismatch);
  second->input_contexts = first->input_contexts;
  EXPECT_FALSE(GetStorageRejectionReason({first.get(), second.get()}));
}

TEST_F(ConcatenationValidationTest, SharedStorageRequiresCompleteMetadata) {
  auto first = Node(1, 2);
  auto second = Node(1, 3);
  second->input_contexts.clear();
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::MissingRegionMetadata);
  second->input_contexts = first->input_contexts;
  second->input_contexts.front().numel = std::numeric_limits<size_t>::max();
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::MissingRegionMetadata);
}

TEST_F(ConcatenationValidationTest, SharedStorageChecksShapeDtypeAndLayout) {
  auto first = Node(1, 2);
  auto second = Node(1, 3);
  second->input_contexts.front().shape = {2, 2};
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::SharedRegionMismatch);
  second->input_contexts = first->input_contexts;
  second->input_contexts.front().options = c10::TensorOptions().dtype(c10::kInt);
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::SharedRegionMismatch);
  second->input_contexts.front().options =
      c10::TensorOptions().dtype(c10::kFloat).layout(c10::kSparse);
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::UnsupportedLayout);
}

TEST_F(ConcatenationValidationTest, OrderedLifetimesDistinguishReusedAddresses) {
  auto first = Node(1, 2);
  auto second = Node(3, 2);
  AllocHintNode allocate(reinterpret_cast<void*>(2));
  DeallocHintNode release(reinterpret_cast<void*>(2));
  AllocHintNode reuse(reinterpret_cast<void*>(2));
  EXPECT_EQ(GetStorageRejectionReason({&allocate, first.get(), &release, &reuse, second.get()}),
            Reason::ReusedStorage);
  EXPECT_FALSE(GetStorageRejectionReason({&allocate, first.get(), second.get(), &release}));
}

TEST_F(ConcatenationValidationTest, DifferentOwnersRejectAnAddressWithoutFreeHints) {
  auto first = Node(1, 2);
  auto second = Node(1, 3);
  auto owner = std::make_shared<int>(1);
  first->input_data_refs.front().tensor_ptr =
      at::neuron::NeuronTensorPtr(owner, reinterpret_cast<nrt_tensor_t*>(10));
  second->input_data_refs.front().tensor_ptr =
      at::neuron::NeuronTensorPtr(owner, reinterpret_cast<nrt_tensor_t*>(20));
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::ReusedStorage);
  second->input_data_refs.front().tensor_ptr = first->input_data_refs.front().tensor_ptr;
  EXPECT_FALSE(GetStorageRejectionReason({first.get(), second.get()}));
}

TEST_F(ConcatenationValidationTest, EqualShapeTransposeDoesNotProveEqualRegion) {
  auto tensor = torch::arange(4, torch::kFloat).reshape({2, 2});
  auto first = Node(1, 2);
  auto second = Node(1, 3);
  first->input_contexts.front() = at::neuron::TensorContext::FromTensor(tensor);
  second->input_contexts.front() = at::neuron::TensorContext::FromTensor(tensor.t());
  const auto& contiguous = first->input_contexts.front();
  const auto& transposed = second->input_contexts.front();
  ASSERT_EQ(contiguous.shape, transposed.shape);
  ASSERT_EQ(contiguous.storage_offset, transposed.storage_offset);
  ASSERT_EQ(contiguous.numel, transposed.numel);
  ASSERT_EQ(contiguous.size_bytes, transposed.size_bytes);
  ASSERT_EQ(contiguous.get_layout(), transposed.get_layout());
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::UnsupportedLayout);
  EXPECT_EQ(GetStorageRejectionReason({second.get(), first.get()}), Reason::UnsupportedLayout);
}

TEST_F(ConcatenationValidationTest, SharedStorageRequiresExplicitLinearBinding) {
  auto first = Node(1, 2);
  auto second = Node(1, 3);
  second->input_contexts.front().raw_linear_binding = false;
  EXPECT_EQ(GetStorageRejectionReason({first.get(), second.get()}), Reason::UnsupportedLayout);
  second->input_contexts.front().raw_linear_binding = true;
  EXPECT_FALSE(GetStorageRejectionReason({first.get(), second.get()}));
}

TEST_F(ConcatenationValidationTest, LazyConjugateAndNegativeViewsAreNotRawLinearBindings) {
  auto complex = torch::ones({4}, torch::kComplexFloat);
  auto negative = at::_neg_view(torch::ones({4}, torch::kFloat));
  EXPECT_TRUE(at::neuron::TensorContext::FromTensor(complex).raw_linear_binding);
  EXPECT_FALSE(at::neuron::TensorContext::FromTensor(complex.conj()).raw_linear_binding);
  EXPECT_FALSE(at::neuron::TensorContext::FromTensor(negative).raw_linear_binding);
}
