#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "torch_neuronx/csrc/core/compilation/service/NccWorker.h"
#include "torch_neuronx/csrc/core/utils/Environment.h"

extern "C" char** environ;

using at::neuron::NccWorker;
namespace fs = std::filesystem;

namespace {

// CommandDriverMain of the fake compiler. Its import appends a line to the file "imports" in
// NCS_TEST_DIR, so the count of lines is the count of worker starts. main writes its argv and
// NCS_TEST_VALUE to report.txt in its cwd, writes a line to stderr, and exits with the code in its
// last argument.
constexpr const char* kFakeCommandDriverMain = R"(
import os
import sys

with open(os.path.join(os.environ["NCS_TEST_DIR"], "imports"), "a") as f:
    f.write("import\n")


class CommandDriver:
    pass


def main():
    with open("report.txt", "w") as f:
        f.write(" ".join(sys.argv) + "\n" + os.environ.get("NCS_TEST_VALUE", "") + "\n")
    print("fake compiler stderr", file=sys.stderr)
    sys.exit(int(sys.argv[-1]))
)";

void WriteFile(const std::string& path, const std::string& text, mode_t mode = 0644) {
  std::ofstream(path) << text;
  chmod(path.c_str(), mode);
}

std::string ReadFile(const std::string& path) {
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int CountLines(const std::string& path) {
  std::ifstream f(path);
  int n = 0;
  for (std::string line; std::getline(f, line);) ++n;
  return n;
}

// Sets environment variables for one test and restores the old values at the end.
class ScopedEnv {
 public:
  void Set(const char* name, const std::string& value) {
    Save(name);
    setenv(name, value.c_str(), 1);
  }
  void Unset(const char* name) {
    Save(name);
    unsetenv(name);
  }
  ~ScopedEnv() {
    for (auto it = saved_.rbegin(); it != saved_.rend(); ++it) {
      if (it->second) {
        setenv(it->first.c_str(), it->second->c_str(), 1);
      } else {
        unsetenv(it->first.c_str());
      }
    }
  }

 private:
  void Save(const char* name) {
    const char* value = std::getenv(name);
    saved_.emplace_back(name, value ? std::optional<std::string>(value) : std::nullopt);
  }
  std::vector<std::pair<std::string, std::optional<std::string>>> saved_;
};

class NccWorkerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // A short directory in /tmp, because the socket path must fit in sun_path.
    char tmpl[] = "/tmp/ncc_w_XXXXXX";
    ASSERT_NE(mkdtemp(tmpl), nullptr);
    dir_ = tmpl;
    fs::create_directories(dir_ + "/bin");
    env_.Set("PATH", dir_ + "/bin");
    env_.Set("TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR", dir_);
    env_.Set("NCS_TEST_DIR", dir_);
    env_.Unset("NEURON_COMPILE_SERVICE_NCC_WORKER");
  }

  void TearDown() override { fs::remove_all(dir_); }

  // Uses the real worker script with a fake neuronxcc package, and a neuronx-cc script that names
  // a real python. Returns false when the test environment has no python or no worker script.
  bool UseRealWorker() {
    std::string python;
    // run-cpp-test sets PYTHONHOME to the hermetic python of the build.
    const char* home = std::getenv("PYTHONHOME");
    if (home && access((std::string(home) + "/bin/python3").c_str(), X_OK) == 0) {
      python = std::string(home) + "/bin/python3";
    } else if (access("/usr/bin/python3", X_OK) == 0) {
      python = "/usr/bin/python3";
      env_.Unset("PYTHONHOME");
    }
    const char* srcdir = std::getenv("TEST_SRCDIR");
    const char* workspace = std::getenv("TEST_WORKSPACE");
    if (python.empty() || !srcdir || !workspace) return false;
    const std::string script =
        std::string(srcdir) + "/" + workspace + "/torch_neuronx/compilation_service/ncc_worker.py";
    if (access(script.c_str(), R_OK) != 0) return false;

    fs::create_directories(dir_ + "/pkgs/neuronxcc/driver");
    WriteFile(dir_ + "/pkgs/neuronxcc/__init__.py", "__version__ = \"0.0\"\n");
    WriteFile(dir_ + "/pkgs/neuronxcc/driver/__init__.py", "");
    WriteFile(dir_ + "/pkgs/neuronxcc/driver/CommandDriverMain.py", kFakeCommandDriverMain);
    WriteFile(dir_ + "/bin/neuronx-cc", "#!" + python + "\n", 0755);
    env_.Set("PYTHONPATH", dir_ + "/pkgs");
    script_ = script;
    return true;
  }

  // A worker with the environment of this process now, as the service creates it at its start.
  std::shared_ptr<NccWorker> CreateWorker() {
    return NccWorker::Create(std::make_shared<at::neuron::utils::EnvironmentSnapshot>(environ),
                             script_);
  }

  std::string dir_;
  std::string script_;
  ScopedEnv env_;
};

#define REQUIRE_REAL_WORKER() \
  if (!UseRealWorker()) GTEST_SKIP() << "No python3 or no ncc_worker.py in the runfiles."

}  // namespace

TEST_F(NccWorkerTest, LauncherWithoutAPythonShebangDisablesTheWorker) {
  REQUIRE_REAL_WORKER();
  WriteFile(dir_ + "/bin/neuronx-cc", "#!/bin/sh\n", 0755);
  EXPECT_EQ(CreateWorker(), nullptr);
}

TEST_F(NccWorkerTest, WorkerCanBeDisabledWithoutDisablingTheService) {
  REQUIRE_REAL_WORKER();
  env_.Set("NEURON_COMPILE_SERVICE_NCC_WORKER", "0");
  EXPECT_EQ(CreateWorker(), nullptr);
  EXPECT_FALSE(fs::exists(dir_ + "/imports"));
}

TEST_F(NccWorkerTest, WorkerStartsOnTheFirstCompile) {
  REQUIRE_REAL_WORKER();
  auto worker = CreateWorker();
  ASSERT_NE(worker, nullptr);
  EXPECT_FALSE(fs::exists(dir_ + "/imports"));
  for (const auto& entry : fs::recursive_directory_iterator(dir_)) {
    EXPECT_NE(entry.path().filename(), "worker.log");
  }
  ASSERT_TRUE(worker->TryExecute({"neuronx-cc", "compile", "0"}, "test", dir_));
  EXPECT_EQ(CountLines(dir_ + "/imports"), 1);
}

// One worker serves both compiles, with the environment that the service had when it created the
// worker, not the environment of the compile.
TEST_F(NccWorkerTest, CompilesRunInOneWorkerWithTheEnvironmentOfItsCreation) {
  REQUIRE_REAL_WORKER();
  env_.Set("NCS_TEST_VALUE", "at create");
  auto worker = CreateWorker();
  ASSERT_NE(worker, nullptr);
  env_.Set("NCS_TEST_VALUE", "later");
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(worker->TryExecute({"neuronx-cc", "compile", "0"}, "test", dir_));
    EXPECT_EQ(ReadFile(dir_ + "/report.txt"), "neuronx-cc compile 0\nat create\n");
    fs::remove(dir_ + "/report.txt");
  }
  EXPECT_EQ(CountLines(dir_ + "/imports"), 1);
}

TEST_F(NccWorkerTest, CompilesFromManyThreadsRunAtTheSameTime) {
  REQUIRE_REAL_WORKER();
  auto worker = CreateWorker();
  ASSERT_NE(worker, nullptr);
  constexpr int kThreads = 4;
  std::vector<std::thread> threads;
  std::vector<int> ok(kThreads, 0);
  for (int t = 0; t < kThreads; ++t) {
    const std::string workdir = dir_ + "/w" + std::to_string(t);
    fs::create_directories(workdir);
    threads.emplace_back([&worker, &ok, t, workdir] {
      ok[t] = worker->TryExecute({"neuronx-cc", "compile", "0"}, "test", workdir);
    });
  }
  for (auto& thread : threads) thread.join();
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_TRUE(ok[t]) << "thread " << t;
    EXPECT_TRUE(fs::exists(dir_ + "/w" + std::to_string(t) + "/report.txt")) << "thread " << t;
  }
}

TEST_F(NccWorkerTest, WorkerStaysAliveBetweenCompiles) {
  REQUIRE_REAL_WORKER();
  auto worker = CreateWorker();
  ASSERT_NE(worker, nullptr);
  const std::vector<std::string> args = {"neuronx-cc", "compile", "0"};
  ASSERT_TRUE(worker->TryExecute(args, "test", dir_));
  std::this_thread::sleep_for(std::chrono::seconds(13));
  ASSERT_TRUE(worker->TryExecute(args, "test", dir_));
  EXPECT_EQ(CountLines(dir_ + "/imports"), 1);
}

TEST_F(NccWorkerTest, CompilerFailureThrowsWithTheCompilerStderr) {
  REQUIRE_REAL_WORKER();
  auto worker = CreateWorker();
  ASSERT_NE(worker, nullptr);
  try {
    worker->TryExecute({"neuronx-cc", "compile", "3"}, "test", dir_);
    FAIL() << "TryExecute did not throw for exit code 3.";
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    EXPECT_NE(what.find("exit code 3"), std::string::npos) << what;
    EXPECT_NE(what.find("fake compiler stderr"), std::string::npos) << what;
  }
}

// A worker that exits at start makes each compile fall back at once, not after the start timeout,
// and it is not started again.
TEST_F(NccWorkerTest, WorkerThatExitsAtStartFallsBackForEachRequest) {
  // The interpreter name passes the "python" check, but it is a shell, so the worker script is a
  // shell script that exits at once.
  ASSERT_EQ(symlink("/bin/sh", (dir_ + "/bin/python3").c_str()), 0);
  WriteFile(dir_ + "/bin/neuronx-cc", "#!" + dir_ + "/bin/python3\n", 0755);
  script_ = dir_ + "/worker.sh";
  WriteFile(script_, "echo start >> " + dir_ + "/starts\nexit 1\n", 0755);

  const auto start = std::chrono::steady_clock::now();
  auto worker = CreateWorker();
  ASSERT_NE(worker, nullptr);
  const std::vector<std::string> args = {"neuronx-cc", "--version"};
  EXPECT_FALSE(worker->TryExecute(args, "test", dir_));
  EXPECT_FALSE(worker->TryExecute(args, "test", dir_));
  EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(30));
  EXPECT_EQ(CountLines(dir_ + "/starts"), 1);
}

// A worker that creates its socket but cannot import the compiler exits before its hello. It is
// not started again: each compile then runs neuronx-cc directly.
TEST_F(NccWorkerTest, WorkerThatCannotImportTheCompilerIsNotStartedAgain) {
  REQUIRE_REAL_WORKER();
  WriteFile(dir_ + "/pkgs/neuronxcc/driver/CommandDriverMain.py",
            "import os\n"
            "with open(os.path.join(os.environ['NCS_TEST_DIR'], 'imports'), 'a') as f:\n"
            "    f.write('import\\n')\n"
            "raise ImportError('broken compiler')\n");
  auto worker = CreateWorker();
  ASSERT_NE(worker, nullptr);
  const std::vector<std::string> args = {"neuronx-cc", "compile", "0"};
  EXPECT_FALSE(worker->TryExecute(args, "test", dir_));
  EXPECT_FALSE(worker->TryExecute(args, "test", dir_));
  EXPECT_FALSE(fs::exists(dir_ + "/report.txt"));
  EXPECT_EQ(CountLines(dir_ + "/imports"), 1);
}
