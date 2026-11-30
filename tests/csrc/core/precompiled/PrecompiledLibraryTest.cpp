#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "torch_neuronx/csrc/core/cache/CacheUtils.h"
#include "torch_neuronx/csrc/core/precompiled/PrecompiledLibrary.h"
#include "torch_neuronx/csrc/core/utils/TempDirectory.h"

namespace at::neuron::precompiled {
namespace {

class PrecompiledLibraryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    root_ = std::make_unique<TempDirectory>("precompiled_library_test_");
    WriteFile(pack() / "neffs" / "k1.neff", neff_);
  }

  std::filesystem::path pack() const { return root_->fs_path() / "trn2_lnc2"; }

  static void WriteFile(const std::filesystem::path& path, const std::string& data) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary) << data;
  }

  void WriteIndex(const std::string& neuronx_cc = "2.0", const std::string& xxh3 = "",
                  const std::string& file = "neffs/k1.neff") {
    const std::string hash =
        xxh3.empty() ? cache_utils::ComputeXXH3Hash128({neff_.begin(), neff_.end()}) : xxh3;
    WriteFile(pack() / "index.json",
              "{\"format\": 1, \"target\": \"trn2\", \"lnc\": \"2\", \"neuronx_cc\": \"" +
                  neuronx_cc + "\", \"neffs\": {\"k1\": {\"file\": \"" + file + "\", " +
                  "\"xxh3\": \"" + hash + "\"}}}");
  }

  Library Open() const { return Library(root_->fs_path(), "trn2", "2", "2.0"); }

  std::unique_ptr<TempDirectory> root_;
  const std::string neff_ = "neff-bytes";
};

TEST_F(PrecompiledLibraryTest, FindsNeffByPersistentKey) {
  WriteIndex();
  const auto library = Open();
  EXPECT_EQ(library.Status(), "ok");
  EXPECT_EQ(library.Size(Store::kNeff), 1u);
  EXPECT_EQ(library.Read(Store::kNeff, "k1"), std::vector<uint8_t>(neff_.begin(), neff_.end()));
  EXPECT_FALSE(library.Read(Store::kNeff, "k2").has_value());
}

TEST_F(PrecompiledLibraryTest, RejectsPackOfOtherCompiler) {
  WriteIndex("2.1");
  const auto library = Open();
  EXPECT_NE(library.Status().find("neuronx_cc mismatch"), std::string::npos);
  EXPECT_FALSE(library.Read(Store::kNeff, "k1").has_value());
}

TEST_F(PrecompiledLibraryTest, MissesOnBadOrMissingFile) {
  WriteIndex("2.0", std::string(32, '0'));
  EXPECT_FALSE(Open().Read(Store::kNeff, "k1").has_value());
  WriteIndex();
  std::filesystem::remove(pack() / "neffs" / "k1.neff");
  EXPECT_FALSE(Open().Read(Store::kNeff, "k1").has_value());
}

TEST_F(PrecompiledLibraryTest, SkipsFilesOutsideThePack) {
  WriteFile(root_->fs_path() / "k1.neff", neff_);
  WriteIndex("2.0", "", "../k1.neff");
  EXPECT_EQ(Open().Size(Store::kNeff), 0u);
  WriteIndex("2.0", "", (root_->fs_path() / "k1.neff").string());
  EXPECT_EQ(Open().Size(Store::kNeff), 0u);
}

TEST_F(PrecompiledLibraryTest, HasNoNeffsWithoutValidPackOrRoot) {
  EXPECT_EQ(Open().Status(), "no pack");
  WriteFile(pack() / "index.json", "{");
  EXPECT_EQ(Open().Status().rfind("bad index", 0), 0u);
  EXPECT_EQ(Library({}, "trn2", "2", "2.0").Status(), "off");
}

}  // namespace
}  // namespace at::neuron::precompiled
