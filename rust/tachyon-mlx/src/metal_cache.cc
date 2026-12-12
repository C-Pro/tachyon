// Persistent compiled Metal pipelines for the fused kernels.
//
// A `fused_kernel` call compiles one MSL library and one `MTLComputePipelineState`
// per function. The library is MLX's to cache in the process; this file keeps
// the pipeline itself across starts in an `MTLBinaryArchive`, the only Metal
// object that can be serialized from source-compiled code. A second start with
// the same device, OS, MLX and tachyon-mlx version and kernel source opens the
// archive and lets Metal look the pipeline up instead of compiling it again.
//
// On a miss the pipeline is compiled and returned at once; the archive is built
// afterwards on a background thread, because adding a function to an archive
// compiles it a second time and that must not sit on the first-token path.
//
// The archive can be stale for reasons we cannot see from here (OS or driver
// update, a different Metal toolchain); Metal then compiles as usual. A cache
// failure of any kind is never fatal: the pipeline is built the plain way, and
// the first failure of the process is logged with its reason.

#include "metal_cache.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unistd.h>

#include "mlx/backend/metal/device.h"
#include "mlx/version.h"

#ifndef PIPELINE_CACHE_CRATE_VERSION
#error "build.rs must define PIPELINE_CACHE_CRATE_VERSION"
#endif

namespace tachyon::metal_cache {
namespace {

namespace fs = std::filesystem;

std::mutex g_mutex;
std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> g_pipelines;
std::atomic<std::uint64_t> g_loads{0};
std::atomic<std::uint64_t> g_writes{0};
std::atomic<std::uint64_t> g_pipelines_created{0};
std::atomic<std::uint64_t> g_compiles{0};
std::atomic<std::uint64_t> g_failures{0};
std::atomic<bool> g_failure_logged{false};
bool g_dir_resolved = false;
std::string g_dir;

/// Count a cache failure; the first one of the process is printed with its
/// reason, so a read-only home or a full disk is not silent.
void note_failure(const std::string& what) {
  ++g_failures;
  if (!g_failure_logged.exchange(true)) {
    std::fprintf(
        stderr,
        "tachyon: metal pipeline cache: %s; kernels compile on every start "
        "(unset TACHYON_METAL_CACHE to turn the cache off)\n",
        what.c_str());
  }
}

std::string ns_error_text(NS::Error* error) {
  if (error == nullptr || error->localizedDescription() == nullptr) {
    return "no reason given";
  }
  return error->localizedDescription()->utf8String();
}

std::string sanitize(const std::string& text) {
  std::string out = text;
  for (char& c : out) {
    const bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
    if (!keep) {
      c = '_';
    }
  }
  return out;
}

std::uint64_t fnv1a(const std::string& text) {
  std::uint64_t hash = 14695981039346656037ULL;
  for (unsigned char c : text) {
    hash ^= c;
    hash *= 1099511628211ULL;
  }
  return hash;
}

std::string hex(std::uint64_t value) {
  static const char digits[] = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[i] = digits[value & 0xf];
    value >>= 4;
  }
  return out;
}

/// The same words the boolean knobs take for "on" (`knobs.rs`).
bool switch_is_on(const char* value) {
  if (value == nullptr) {
    return false;
  }
  std::string v(value);
  const auto first = v.find_first_not_of(" \t");
  const auto last = v.find_last_not_of(" \t");
  v = first == std::string::npos ? "" : v.substr(first, last - first + 1);
  for (char& c : v) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return v == "1" || v == "true" || v == "on" || v == "yes";
}

/// Off unless `TACHYON_METAL_CACHE` is 1 (or true, on, yes): on a GPU-only
/// measurement a warm archive was no faster than the operating system's own
/// shader cache. Then `TACHYON_METAL_CACHE_DIR`, else
/// `$XDG_CACHE_HOME/tachyon/metal`, else `~/Library/Caches/tachyon/metal`;
/// an empty result means the cache is off.
const std::string& cache_dir() {
  if (g_dir_resolved) {
    return g_dir;
  }
  g_dir_resolved = true;
  if (!switch_is_on(std::getenv("TACHYON_METAL_CACHE"))) {
    return g_dir;
  }
  const char* override_dir = std::getenv("TACHYON_METAL_CACHE_DIR");
  const char* xdg = std::getenv("XDG_CACHE_HOME");
  if (override_dir != nullptr && *override_dir != '\0') {
    g_dir = override_dir;
  } else if (xdg != nullptr && *xdg == '/') {
    g_dir = std::string(xdg) + "/tachyon/metal";
  } else {
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
      note_failure("HOME is not set and no cache directory is configured");
      return g_dir;
    }
    g_dir = std::string(home) + "/Library/Caches/tachyon/metal";
  }
  std::error_code error;
  fs::create_directories(g_dir, error);
  if (error) {
    note_failure("cannot create " + g_dir + ": " + error.message());
    g_dir.clear();
  }
  return g_dir;
}

/// The part of an archive's name that says which build made it: math mode,
/// MLX, tachyon-mlx, device and OS, then the extension. Archives of another
/// build share the directory and are not ours to prune.
std::string build_identity(
    const mlx::core::metal::Device& device,
    int math_mode) {
  const auto os = NS::ProcessInfo::processInfo()->operatingSystemVersion();
  const std::string os_version = std::to_string(os.majorVersion) + "." +
      std::to_string(os.minorVersion) + "." + std::to_string(os.patchVersion);
  return "~m" + std::to_string(math_mode) + "~mlx" +
      sanitize(mlx::core::version()) + "~t" +
      sanitize(PIPELINE_CACHE_CRATE_VERSION) + "~" +
      sanitize(device.get_architecture()) + "~os" + sanitize(os_version) +
      ".archive";
}

struct ArchiveName {
  std::string path;     // empty when the cache is off
  std::string prefix;   // `<library>~<function>~`
  std::string identity; // build identity and extension
};

ArchiveName archive_name(
    const mlx::core::metal::Device& device,
    const std::string& library_name,
    const std::string& function,
    const std::string& source,
    int math_mode) {
  ArchiveName name;
  name.prefix = sanitize(library_name) + "~" + sanitize(function) + "~";
  name.identity = build_identity(device, math_mode);
  const std::string& dir = cache_dir();
  if (!dir.empty()) {
    name.path = dir + "/" + name.prefix + "h" + hex(fnv1a(source)) + "~n" +
        std::to_string(source.size()) + name.identity;
  }
  return name;
}

bool process_is_gone(long pid) {
  return pid > 0 && kill(static_cast<pid_t>(pid), 0) == -1 && errno == ESRCH;
}

/// Remove what a new archive makes dead: archives of the same library,
/// function and build identity under an older source hash (the current key
/// never looks at them), and temp files of writers that no longer run.
/// Archives of other builds sharing the directory stay.
void prune_old(const ArchiveName& name) {
  const fs::path keep(name.path);
  std::error_code error;
  fs::directory_iterator it(keep.parent_path(), error);
  if (error) {
    return;
  }
  const std::string tmp_marker = name.identity + ".tmp.";
  for (const auto& entry : it) {
    const std::string file = entry.path().filename().string();
    if (file.compare(0, name.prefix.size(), name.prefix) != 0) {
      continue;
    }
    bool dead = false;
    const auto tmp = file.find(tmp_marker);
    if (tmp != std::string::npos) {
      // `<archive name>.tmp.<pid>`: a writer killed before its rename.
      dead = process_is_gone(std::atol(file.c_str() + tmp + tmp_marker.size()));
    } else {
      dead = entry.path() != keep && file.size() > name.identity.size() &&
          file.compare(
              file.size() - name.identity.size(), name.identity.size(),
              name.identity) == 0;
    }
    if (dead) {
      std::error_code ignored;
      fs::remove(entry.path(), ignored);
    }
  }
}

NS::SharedPtr<MTL::BinaryArchive> open_archive(MTL::Device* metal, const std::string& path) {
  std::error_code exists_error;
  if (path.empty() || !fs::is_regular_file(path, exists_error)) {
    return nullptr;
  }
  auto descriptor = NS::TransferPtr(MTL::BinaryArchiveDescriptor::alloc()->init());
  descriptor->setUrl(NS::URL::fileURLWithPath(
      NS::String::string(path.c_str(), NS::UTF8StringEncoding)));
  NS::Error* error = nullptr;
  auto* archive = metal->newBinaryArchive(descriptor.get(), &error);
  if (archive == nullptr) {
    // Corruption on disk must not make the next start pay for it again.
    std::error_code ignored;
    fs::remove(path, ignored);
    note_failure("cannot open archive " + path + ": " + ns_error_text(error));
    return nullptr;
  }
  ++g_loads;
  return NS::TransferPtr(archive);
}

MTL::ComputePipelineState* create_pipeline(
    MTL::Device* metal,
    MTL::Function* function,
    MTL::BinaryArchive* archive,
    const std::string& name) {
  auto descriptor = NS::TransferPtr(MTL::ComputePipelineDescriptor::alloc()->init());
  descriptor->setComputeFunction(function);
  if (archive != nullptr) {
    NS::Object* archives[] = {archive};
    descriptor->setBinaryArchives(NS::Array::array(archives, 1));
  }
  NS::Error* error = nullptr;
  auto* pipeline = metal->newComputePipelineState(
      descriptor.get(), MTL::PipelineOptionNone, nullptr, &error);
  if (pipeline == nullptr) {
    std::string message = "[metal] unable to load kernel " + name;
    if (error != nullptr) {
      message += ": ";
      message += error->localizedDescription()->utf8String();
    }
    throw std::runtime_error(message);
  }
  return pipeline;
}

bool write_archive(
    MTL::Device* metal,
    MTL::Function* function,
    const std::string& path) {
  auto descriptor = NS::TransferPtr(MTL::ComputePipelineDescriptor::alloc()->init());
  descriptor->setComputeFunction(function);
  auto archive_descriptor = NS::TransferPtr(MTL::BinaryArchiveDescriptor::alloc()->init());
  NS::Error* error = nullptr;
  auto* archive_raw = metal->newBinaryArchive(archive_descriptor.get(), &error);
  NS::SharedPtr<MTL::BinaryArchive> archive = NS::TransferPtr(archive_raw);
  if (!archive) {
    note_failure("cannot create an archive: " + ns_error_text(error));
    return false;
  }
  if (!archive->addComputePipelineFunctions(descriptor.get(), &error)) {
    note_failure("cannot add a pipeline to an archive: " + ns_error_text(error));
    return false;
  }
  const std::string temp =
      path + ".tmp." + std::to_string(static_cast<long long>(getpid()));
  auto url = NS::URL::fileURLWithPath(
      NS::String::string(temp.c_str(), NS::UTF8StringEncoding));
  if (!archive->serializeToURL(url, &error)) {
    std::error_code ignored;
    fs::remove(temp, ignored);
    note_failure("cannot write " + path + ": " + ns_error_text(error));
    return false;
  }
  std::error_code rename_error;
  fs::rename(temp, path, rename_error);
  if (rename_error) {
    std::error_code ignored;
    fs::remove(temp, ignored);
    note_failure("cannot rename into " + path + ": " + rename_error.message());
    return false;
  }
  ++g_writes;
  return true;
}

/// One archive to build after its pipeline already served a request.
struct WriteJob {
  MTL::Device* metal = nullptr;
  NS::SharedPtr<MTL::Function> function;
  ArchiveName name;
};

/// The archive writer: one thread, one queue. Leaked on purpose, so a job
/// that is still running at exit never meets a destroyed mutex.
struct Writer {
  std::mutex mutex;
  std::condition_variable wake;
  std::condition_variable idle;
  std::deque<WriteJob> queue;
  bool running = false;
  bool stopping = false;
  bool started = false;
};

Writer& writer() {
  static Writer* instance = new Writer();
  return *instance;
}

void writer_loop() {
  Writer& w = writer();
  for (;;) {
    WriteJob job;
    {
      std::unique_lock<std::mutex> lock(w.mutex);
      w.wake.wait(lock, [&] { return !w.queue.empty() || w.stopping; });
      if (w.queue.empty()) {
        return;
      }
      job = std::move(w.queue.front());
      w.queue.pop_front();
      w.running = true;
    }
    {
      auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
      try {
        if (write_archive(job.metal, job.function.get(), job.name.path)) {
          prune_old(job.name);
        }
      } catch (const std::exception& e) {
        note_failure(std::string("archive writer: ") + e.what());
      }
      job.function.reset();
    }
    {
      std::lock_guard<std::mutex> lock(w.mutex);
      w.running = false;
    }
    w.idle.notify_all();
  }
}

/// At exit: drop the jobs not started and wait for the one that runs, so no
/// Metal call is in flight while MLX's device is torn down.
void stop_writer() {
  Writer& w = writer();
  std::unique_lock<std::mutex> lock(w.mutex);
  w.stopping = true;
  w.queue.clear();
  w.wake.notify_all();
  w.idle.wait(lock, [&] { return !w.running; });
}

void enqueue_write(WriteJob job) {
  Writer& w = writer();
  std::lock_guard<std::mutex> lock(w.mutex);
  if (w.stopping) {
    return;
  }
  w.queue.push_back(std::move(job));
  if (!w.started) {
    w.started = true;
    // Registered after MLX's device exists, so it runs before the device's
    // destructor.
    std::atexit(stop_writer);
    std::thread(writer_loop).detach();
  }
  w.wake.notify_one();
}

} // namespace

MTL::ComputePipelineState* pipeline(
    mlx::core::metal::Device& device,
    MTL::Library* library,
    const std::string& library_name,
    const std::string& function,
    const std::string& source,
    int math_mode) {
  auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
  std::lock_guard<std::mutex> lock(g_mutex);
  const std::string key = library_name + '\x1f' + function + '\x1f' +
      std::to_string(math_mode);
  if (auto cached = g_pipelines.find(key); cached != g_pipelines.end()) {
    return cached->second.get();
  }

  auto name = NS::String::string(function.c_str(), NS::UTF8StringEncoding);
  auto* function_object = library->newFunction(name);
  if (function_object == nullptr) {
    throw std::runtime_error("[metal] no function " + function);
  }
  NS::SharedPtr<MTL::Function> owned_function =
      NS::TransferPtr(function_object);
  MTL::Device* metal = device.mtl_device();

  ArchiveName archive_file =
      archive_name(device, library_name, function, source, math_mode);
  NS::SharedPtr<MTL::BinaryArchive> archive = open_archive(metal, archive_file.path);
  MTL::ComputePipelineState* created = nullptr;
  if (archive) {
    try {
      created = create_pipeline(metal, owned_function.get(), archive.get(), function);
    } catch (const std::exception& e) {
      // An archive Metal rejects must not block the kernel.
      archive.reset();
      note_failure(std::string("archive rejected by Metal: ") + e.what());
    }
  }
  if (created == nullptr) {
    created = create_pipeline(metal, owned_function.get(), nullptr, function);
    ++g_compiles;
    if (!archive_file.path.empty()) {
      enqueue_write(WriteJob{metal, owned_function, std::move(archive_file)});
    }
  }
  ++g_pipelines_created;
  NS::SharedPtr<MTL::ComputePipelineState> owned = NS::TransferPtr(created);
  auto* result = owned.get();
  g_pipelines.emplace(key, std::move(owned));
  return result;
}

void flush() {
  Writer& w = writer();
  std::unique_lock<std::mutex> lock(w.mutex);
  w.idle.wait(lock, [&] { return w.queue.empty() && !w.running; });
}

Stats stats() {
  std::lock_guard<std::mutex> lock(g_mutex);
  Stats out;
  out.dir = cache_dir();
  out.enabled = !out.dir.empty();
  out.loads = g_loads;
  out.writes = g_writes;
  out.pipelines = g_pipelines_created;
  out.compiles = g_compiles;
  out.failures = g_failures;
  return out;
}

} // namespace tachyon::metal_cache
