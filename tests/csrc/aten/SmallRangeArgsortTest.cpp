#include <gtest/gtest.h>
#include <torch/torch.h>

#include "torch_neuronx/csrc/aten/NeuronNativeFunctions.h"

namespace torch_neuronx {
namespace {

// The helper returns an undefined tensor when it declines, so a defined result proves that
// the counting sort ran.
void ExpectSorted(const at::Tensor& x, int64_t dim = 0) {
  for (bool descending : {false, true}) {
    auto got = small_range_argsort_cpu(x, dim, descending);
    ASSERT_TRUE(got.defined()) << "numel " << x.numel() << " dtype " << x.scalar_type();
    EXPECT_TRUE(torch::equal(got, x.argsort(/*stable=*/true, 0, descending)));
  }
}

void ExpectDeclined(const at::Tensor& x, int64_t dim = 0) {
  EXPECT_FALSE(small_range_argsort_cpu(x, dim, false).defined())
      << "numel " << x.numel() << " dtype " << x.scalar_type();
}

TEST(SmallRangeArgsortTest, LengthBounds) {
  ExpectSorted(torch::randint(0, 128, {1024}, torch::kLong));
  ExpectSorted(torch::randint(0, 128, {int64_t{1} << 17}, torch::kLong));
  ExpectDeclined(torch::randint(0, 128, {1023}, torch::kLong));
  ExpectDeclined(torch::randint(0, 128, {(int64_t{1} << 17) + 1}, torch::kLong));
}

TEST(SmallRangeArgsortTest, RangeBounds) {
  auto below_n = torch::arange(1024, torch::kLong);
  below_n[0] = 1;
  ExpectSorted(below_n);
  ExpectDeclined(torch::cat({torch::arange(1023, torch::kLong), torch::tensor({1024})}));
  auto below_limit = torch::zeros({65536}, torch::kLong);
  below_limit[-1] = 65535;
  ExpectSorted(below_limit);
  auto at_limit = torch::zeros({65537}, torch::kLong);
  at_limit[-1] = 65536;
  ExpectDeclined(at_limit);
}

TEST(SmallRangeArgsortTest, Dtypes) {
  for (auto dtype : {torch::kByte, torch::kChar, torch::kShort, torch::kInt, torch::kLong}) {
    ExpectSorted(torch::randint(0, 100, {4096}, dtype));
  }
  ExpectSorted(torch::randint(-128, 128, {4096}, torch::kChar));
  ExpectSorted(torch::randint(0, 256, {4096}, torch::kByte));
  ExpectDeclined(torch::randint(0, 100, {4096}, torch::kFloat));
  ExpectDeclined(torch::randint(0, 2, {4096}, torch::kBool));
}

TEST(SmallRangeArgsortTest, Dims) {
  auto x = torch::randint(0, 100, {4096}, torch::kLong);
  ExpectSorted(x, -1);
  ExpectDeclined(x, 1);
  ExpectDeclined(torch::randint(0, 100, {64, 64}, torch::kLong), 1);
}

}  // namespace
}  // namespace torch_neuronx
