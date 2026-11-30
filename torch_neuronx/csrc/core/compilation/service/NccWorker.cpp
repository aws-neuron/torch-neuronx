#include "torch_neuronx/csrc/core/compilation/service/NccWorker.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <thread>

#include "torch_neuronx/csrc/core/NeuronLogging.h"
#include "torch_neuronx/csrc/core/utils/Environment.h"
#include "torch_neuronx/csrc/core/utils/ProcessExecutor.h"

// Exported by the env-lock preload of the upstream tests (see ProcessExecutor.cpp).
extern "C" int torch_neuronx_posix_spawn_with_stable_environ(
    pid_t* pid, const char* file, const posix_spawn_file_actions_t* file_actions,
    const posix_spawnattr_t* attrp, char* const argv[], const char* working_dir)
    __attribute__((weak));

namespace at::neuron {

namespace {

constexpr auto kStartTimeout = std::chrono::seconds(60);
// The protocol of ncc_worker.py that this client speaks.
constexpr const char* kProtocolVersion = "1";

using JsonFields = std::map<std::string, std::string>;

// The worker protocol has one flat JSON object per line, with string and integer values.
void AppendJsonString(std::string& out, const std::string& s) {
  out += '"';
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += static_cast<char>(c);
    } else if (c < 0x20) {
      char escaped[8];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else {
      out += static_cast<char>(c);
    }
  }
  out += '"';
}

void AppendUtf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

bool ReadHex4(const std::string& text, size_t at, uint32_t& value) {
  if (at + 4 > text.size()) return false;
  value = 0;
  for (size_t i = at; i < at + 4; ++i) {
    int digit = std::isdigit(static_cast<unsigned char>(text[i])) ? text[i] - '0'
                : std::isxdigit(static_cast<unsigned char>(text[i]))
                    ? std::tolower(static_cast<unsigned char>(text[i])) - 'a' + 10
                    : -1;
    if (digit < 0) return false;
    value = value * 16 + static_cast<uint32_t>(digit);
  }
  return true;
}

// Reads the JSON string that starts at text[pos], the opening quote, and moves pos past it.
bool ReadJsonString(const std::string& text, size_t& pos, std::string& out) {
  ++pos;
  while (pos < text.size()) {
    char c = text[pos++];
    if (c == '"') return true;
    if (c != '\\') {
      out += c;
      continue;
    }
    if (pos >= text.size()) return false;
    char escape = text[pos++];
    uint32_t cp = 0, low = 0;
    switch (escape) {
      case 'n':
        out += '\n';
        break;
      case 't':
        out += '\t';
        break;
      case 'r':
        out += '\r';
        break;
      case 'b':
        out += '\b';
        break;
      case 'f':
        out += '\f';
        break;
      case 'u':
        if (!ReadHex4(text, pos, cp)) return false;
        pos += 4;
        if (cp >= 0xD800 && cp < 0xDC00 && text.compare(pos, 2, "\\u") == 0 &&
            ReadHex4(text, pos + 2, low) && low >= 0xDC00 && low < 0xE000) {
          cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
          pos += 6;
        }
        AppendUtf8(out, cp);
        break;
      default:
        out += escape;  // '"', '\\' and '/'
    }
  }
  return false;
}

// Parses one flat JSON object. A number keeps its text form.
bool ParseJsonObject(const std::string& text, JsonFields& fields) {
  size_t pos = text.find('{');
  if (pos == std::string::npos) return false;
  ++pos;
  auto skip_space = [&] {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
  };
  for (;;) {
    skip_space();
    if (pos < text.size() && text[pos] == '}') return true;
    std::string key, value;
    if (pos >= text.size() || text[pos] != '"' || !ReadJsonString(text, pos, key)) return false;
    skip_space();
    if (pos >= text.size() || text[pos++] != ':') return false;
    skip_space();
    if (pos < text.size() && text[pos] == '"') {
      if (!ReadJsonString(text, pos, value)) return false;
    } else {
      size_t end = text.find_first_of(",}", pos);
      if (end == std::string::npos) return false;
      value = text.substr(pos, end - pos);
      while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) {
        value.pop_back();
      }
      pos = end;
    }
    fields[key] = value;
    skip_space();
    if (pos < text.size() && text[pos] == ',') ++pos;
  }
}

// JSON strings must be UTF-8, so a request with other bytes cannot be sent. Rejects overlong forms,
// surrogates and code points above U+10FFFF, as the JSON decoder of the worker does.
bool IsUtf8(const std::string& s) {
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = s[i];
    size_t n = 0;
    unsigned char low = 0x80, high = 0xBF;  // range of the second byte
    if (c < 0x80) {
      n = 1;
    } else if (c >= 0xC2 && c <= 0xDF) {
      n = 2;
    } else if (c >= 0xE0 && c <= 0xEF) {
      n = 3;
      if (c == 0xE0) low = 0xA0;
      if (c == 0xED) high = 0x9F;
    } else if (c >= 0xF0 && c <= 0xF4) {
      n = 4;
      if (c == 0xF0) low = 0x90;
      if (c == 0xF4) high = 0x8F;
    } else {
      return false;
    }
    if (i + n > s.size()) return false;
    for (size_t k = 1; k < n; ++k) {
      const unsigned char b = s[i + k];
      if (b < (k == 1 ? low : 0x80) || b > (k == 1 ? high : 0xBF)) return false;
    }
    i += n;
  }
  return true;
}

// The worker socket is in this directory, so only this user can write to it.
bool EnsurePrivateDir(const std::string& dir) {
  if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return false;
  struct stat st{};
  if (lstat(dir.c_str(), &st) != 0) return false;
  return S_ISDIR(st.st_mode) && st.st_uid == geteuid() && (st.st_mode & 0077) == 0;
}

int ConnectUnix(const std::string& path) {
  struct sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
  FdGuard fd(socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0));
  if (fd.fd < 0 || connect(fd.fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
    return -1;
  }
  return fd.release();
}

enum class ReadStatus { kLine, kClosed, kTimeout };

// Reads one line from fd, waiting at most timeout for each byte.
ReadStatus ReadLine(int fd, std::string& line, std::chrono::milliseconds timeout) {
  line.clear();
  struct pollfd pfd = {fd, POLLIN, 0};
  for (;;) {
    int ret = poll(&pfd, 1, static_cast<int>(timeout.count()));
    if (ret < 0 && errno == EINTR) continue;
    if (ret == 0) return ReadStatus::kTimeout;
    if (ret < 0) return ReadStatus::kClosed;
    char c;
    ssize_t n = read(fd, &c, 1);
    if (n < 0 && errno == EINTR) continue;
    if (n != 1) return ReadStatus::kClosed;
    if (c == '\n') return ReadStatus::kLine;
    line += c;
  }
}

bool SendAll(int fd, const std::string& data) {
  size_t sent = 0;
  while (sent < data.size()) {
    ssize_t n = send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

// The worker must run the same compiler install as a direct neuronx-cc call: the Python of the
// first neuronx-cc on PATH.
std::string FindCompilerInterpreter(const utils::EnvironmentSnapshot& env) {
  const std::string launcher = ProcessExecutor::ResolveExecutable("neuronx-cc", env, "");
  if (launcher.find('/') == std::string::npos) return "";
  std::ifstream f(launcher);
  std::string line;
  if (!std::getline(f, line) || line.rfind("#!", 0) != 0) return "";
  line = line.substr(2);
  const size_t b = line.find_first_not_of(' ');
  if (b == std::string::npos) return "";
  line = line.substr(b);
  // An "#!/usr/bin/env python" line has arguments, and pip and uv write a "#!/bin/sh" launcher
  // when the interpreter path is long; only a direct path to Python is supported.
  if (line.find(' ') != std::string::npos || line[0] != '/') return "";
  if (line.substr(line.rfind('/') + 1).rfind("python", 0) != 0) return "";
  return line;
}

// Returns false, so the caller runs neuronx-cc directly for this request.
bool Fallback(const std::string& reason) {
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true)) {
    TORCH_NEURONX_WARN("neuronx-cc worker not used for a compilation:", reason,
                       "It runs neuronx-cc directly.");
  } else {
    TORCH_NEURONX_DEBUG("neuronx-cc worker not used for a compilation:", reason);
  }
  return false;
}

// The JSON request of one compile: the argv of neuronx-cc without its name and the cwd. Returns
// false when a value is not UTF-8.
bool BuildRequest(const std::vector<std::string>& args, const std::string& working_dir,
                  std::string& request) {
  if (!IsUtf8(working_dir)) return false;
  request = "{\"argv\": [";
  for (size_t i = 1; i < args.size(); ++i) {
    if (!IsUtf8(args[i])) return false;
    if (i > 1) request += ", ";
    AppendJsonString(request, args[i]);
  }
  request += "], \"cwd\": ";
  AppendJsonString(request, working_dir);
  request += "}\n";
  return true;
}

}  // namespace

std::shared_ptr<NccWorker> NccWorker::Create(
    std::shared_ptr<const utils::EnvironmentSnapshot> env) {
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&FindCompilerInterpreter), &info) == 0 ||
      !info.dli_fname) {
    return nullptr;
  }
  const std::string script = (std::filesystem::path(info.dli_fname).parent_path() /
                              "compilation_service" / "ncc_worker.py")
                                 .string();
  if (access(script.c_str(), R_OK) != 0) {
    TORCH_NEURONX_INFO("neuronx-cc worker not used:", script, "does not exist.");
    return nullptr;
  }
  return Create(std::move(env), script);
}

std::shared_ptr<NccWorker> NccWorker::Create(std::shared_ptr<const utils::EnvironmentSnapshot> env,
                                             const std::string& script) {
  if (env->Get("NEURON_COMPILE_SERVICE_NCC_WORKER").value_or("1") == "0") return nullptr;
  // Under the env-lock preload of the upstream tests, PATH can be missing for a moment, and only
  // ProcessExecutor repairs it.
  if (torch_neuronx_posix_spawn_with_stable_environ != nullptr) return nullptr;
  const std::string interpreter = FindCompilerInterpreter(*env);
  if (interpreter.empty()) {
    TORCH_NEURONX_INFO(
        "neuronx-cc worker not used: the first neuronx-cc on PATH does not start with "
        "#!/path/to/python.");
    return nullptr;
  }
  std::string local_dir = env->Get("TORCH_NEURONX_NEFF_LOCAL_CACHE_DIR").value_or("");
  if (local_dir.empty()) local_dir = "/tmp/local_cache";
  std::error_code ec;
  std::filesystem::create_directories(local_dir, ec);
  const std::string user_dir = local_dir + "/ncc_worker_" + std::to_string(geteuid());
  // The sockets are in this directory, so only this user can connect to them. Processes in other
  // pid namespaces can share user_dir, so each process gets its own directory in it.
  std::string dir = user_dir + "/p" + std::to_string(getpid()) + "_XXXXXX";
  if (!EnsurePrivateDir(user_dir) || !mkdtemp(dir.data())) {
    TORCH_NEURONX_WARN("neuronx-cc worker not used: cannot create a private directory in",
                       user_dir);
    return nullptr;
  }
  return std::shared_ptr<NccWorker>(
      new NccWorker(std::move(env), interpreter, script, std::move(dir)));
}

NccWorker::NccWorker(std::shared_ptr<const utils::EnvironmentSnapshot> env, std::string interpreter,
                     std::string script, std::string dir)
    : env_(std::move(env)),
      interpreter_(std::move(interpreter)),
      script_(std::move(script)),
      dir_(std::move(dir)) {}

NccWorker::~NccWorker() {
  Retire();
  for (pid_t pid : retired_) {
    kill(pid, SIGKILL);
    waitpid(pid, nullptr, 0);
  }
  std::error_code ec;
  std::filesystem::remove_all(dir_, ec);
}

void NccWorker::Retire() {
  if (pid_ > 0) retired_.push_back(pid_);
  pid_ = -1;
  socket_path_.clear();
}

bool NccWorker::Start() {
  if (failed_) return false;
  failed_ = true;  // until this worker sends its first hello
  for (auto it = retired_.begin(); it != retired_.end();) {
    it = waitpid(*it, nullptr, WNOHANG) == 0 ? it + 1 : retired_.erase(it);
  }
  const std::string path = dir_ + "/worker" + std::to_string(starts_++) + ".sock";
  if (path.size() >= sizeof(sockaddr_un::sun_path)) {
    TORCH_NEURONX_WARN("neuronx-cc worker not used: the socket path", path, "is too long.");
    return false;
  }
  std::vector<std::string> args = {interpreter_, script_,       "--socket",
                                   path,         "--owner-pid", std::to_string(getpid())};
  std::vector<char*> argv;
  for (auto& a : args) argv.push_back(a.data());
  argv.push_back(nullptr);

  const std::string log_path = dir_ + "/worker.log";
  posix_spawn_file_actions_t actions;
  int rc = posix_spawn_file_actions_init(&actions);
  if (rc != 0) return false;
  rc = posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
  if (rc == 0) {
    rc = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log_path.c_str(),
                                          O_WRONLY | O_CREAT | O_APPEND, 0600);
  }
  if (rc == 0) rc = posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
  // The worker lives long, so it must not hold the fds of this process, for example the pipe of
  // a direct run that another thread starts at the same time.
  if (rc == 0) rc = posix_spawn_file_actions_addclosefrom_np(&actions, STDERR_FILENO + 1);
  pid_t pid = -1;
  // The environment of the service when it created the worker, not environ: this can run on a
  // compilation worker while Python changes environ.
  if (rc == 0) rc = posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), env_->Envp());
  posix_spawn_file_actions_destroy(&actions);
  if (rc != 0) {
    TORCH_NEURONX_WARN("neuronx-cc worker did not start:", strerror(rc));
    return false;
  }

  const auto deadline = std::chrono::steady_clock::now() + kStartTimeout;
  struct stat st{};
  while (lstat(path.c_str(), &st) != 0 || !S_ISSOCK(st.st_mode)) {
    int status = 0;
    const pid_t waited = waitpid(pid, &status, WNOHANG);
    // ECHILD: something else reaped the worker.
    if (waited == pid || (waited < 0 && errno == ECHILD)) {
      TORCH_NEURONX_WARN("neuronx-cc worker exited at start. See", log_path);
      return false;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      kill(pid, SIGKILL);
      waitpid(pid, nullptr, 0);
      TORCH_NEURONX_WARN("neuronx-cc worker did not create its socket. See", log_path);
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  pid_ = pid;
  socket_path_ = path;
  return true;
}

int NccWorker::Connect() {
  for (int attempt = 0; attempt < 2; ++attempt) {
    std::string socket_path;
    {
      std::lock_guard<std::mutex> guard(mutex_);
      if (pid_ < 0 && !Start()) return -1;
      socket_path = socket_path_;
    }
    FdGuard conn(ConnectUnix(socket_path));
    std::string hello;
    // The first hello waits for the worker to import the compiler.
    const ReadStatus status =
        conn.fd >= 0 ? ReadLine(conn.fd, hello, kStartTimeout) : ReadStatus::kClosed;
    if (status == ReadStatus::kLine) {
      JsonFields fields;
      if (ParseJsonObject(hello, fields) && fields["type"] == "hello" &&
          fields["protocol"] == kProtocolVersion) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (socket_path == socket_path_) failed_ = false;
        return conn.release();
      }
    }
    // Restart a worker that previously sent a hello. A worker that never sent a hello is broken.
    std::lock_guard<std::mutex> guard(mutex_);
    if (socket_path == socket_path_) {
      if (status == ReadStatus::kLine || status == ReadStatus::kTimeout) {
        kill(pid_, SIGKILL);  // not a worker that this client can use
      }
      Retire();
    }
  }
  return -1;
}

bool NccWorker::TryExecute(const std::vector<std::string>& args, const std::string& context,
                           const std::string& working_dir) {
  if (working_dir.empty()) return false;
  std::string request;
  if (!BuildRequest(args, working_dir, request)) return Fallback("its argv or cwd is not UTF-8.");

  FdGuard conn(Connect());
  if (conn.fd < 0) return Fallback("the worker is not available. See " + dir_ + "/worker.log.");
  // Nothing has run before the request is sent, so a direct run is still safe.
  if (!SendAll(conn.fd, request)) {
    return Fallback("the worker closed the connection before the request.");
  }

  const std::string where = context.empty() ? "compile worker" : context + ", compile worker";
  std::vector<std::string> received;
  if (!ProcessExecutor::ReadUntilEof({conn.fd}, received, where)) {
    throw std::runtime_error("neuronx-cc worker request failed: poll failed");
  }
  std::string err_text, exit_code;
  size_t begin = 0;
  for (size_t end; (end = received[0].find('\n', begin)) != std::string::npos; begin = end + 1) {
    JsonFields fields;
    if (!ParseJsonObject(received[0].substr(begin, end - begin), fields)) continue;
    if (fields["type"] == "stderr") err_text += fields["data"];
    if (fields["type"] == "result") exit_code = fields["exit_code"];
  }
  char* end = nullptr;
  const long code = std::strtol(exit_code.c_str(), &end, 10);
  if (exit_code.empty() || *end != '\0') {
    // The compile can still run in the workdir, so a direct run there is not safe.
    throw std::runtime_error("neuronx-cc worker stopped without a result (" + where +
                             "): " + err_text);
  }
  if (code != 0) {
    throw std::runtime_error(
        ProcessExecutor::FailureMessage(where, static_cast<int>(code), err_text));
  }
  return true;
}

}  // namespace at::neuron
