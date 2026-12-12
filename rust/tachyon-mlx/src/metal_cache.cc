// Persistent compiled Metal pipelines for the fused kernels.
//
// A `fused_kernel` call compiles one MSL library and one `MTLComputePipelineState`
// per function. The library is MLX's to cache in the process; this file keeps
// the pipeline itself across starts in an `MTLBinaryArchive`, the only Metal
// object that can be serialized from source-compiled code. A second start with
// the same device, OS, MLX and tachyon-mlx version and kernel source opens the
// archive and lets Metal look the pipeline up instead of compiling it again.
//
// The archive can be stale for reasons we cannot see from here (OS or driver
// update, a different Metal toolchain); Metal then compiles as usual. A cache
// failure of any kind is never fatal: the pipeline is built the plain way.

#include "metal_cache.h"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unistd.h>

#include "mlx/backend/metal/device.h"
#include "mlx/version.h"

#ifndef TACHYON_MLX_VERSION
#error "build.rs must define TACHYON_MLX_VERSION"
#endif

namespace tachyon::metal_cache {
namespace {

namespace fs = std::filesystem;

std::mutex g_mutex;
std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> g_pipelines;
std::uint64_t g_loads = 0;
std::uint64_t g_writes = 0;
std::uint64_t g_pipelines_created = 0;
std::uint64_t g_failures = 0;
bool g_dir_resolved = false;
std::string g_dir;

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

/// `TACHYON_METAL_CACHE_DIR`, else `~/.cache/tachyon/metal`; empty disables the
/// cache. `TACHYON_METAL_CACHE=0` disables it too.
const std::string& cache_dir() {
  if (g_dir_resolved) {
    return g_dir;
  }
  g_dir_resolved = true;
  const char* off = std::getenv("TACHYON_METAL_CACHE");
  if (off != nullptr && std::strcmp(off, "0") == 0) {
    return g_dir;
  }
  const char* override_dir = std::getenv("TACHYON_METAL_CACHE_DIR");
  if (override_dir != nullptr && *override_dir != '\0') {
    g_dir = override_dir;
  } else {
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
      return g_dir;
    }
    g_dir = std::string(home) + "/.cache/tachyon/metal";
  }
  std::error_code error;
  fs::create_directories(g_dir, error);
  if (error) {
    g_dir.clear();
  }
  return g_dir;
}

std::string archive_path(
    const mlx::core::metal::Device& device,
    const std::string& library_name,
    const std::string& function,
    const std::string& source,
    int math_mode) {
  const auto os = NS::ProcessInfo::processInfo()->operatingSystemVersion();
  const std::string os_version = std::to_string(os.majorVersion) + "." +
      std::to_string(os.minorVersion) + "." + std::to_string(os.patchVersion);
  std::string name = sanitize(library_name) + "~" + sanitize(function) + "~h" +
      hex(fnv1a(source)) + "~n" + std::to_string(source.size()) + "~m" +
      std::to_string(math_mode) + "~mlx" + sanitize(mlx::core::version()) +
      "~t" + sanitize(TACHYON_MLX_VERSION) + "~" +
      sanitize(device.get_architecture()) + "~os" + sanitize(os_version);
  const std::string& dir = cache_dir();
  return dir.empty() ? "" : dir + "/" + name + ".archive";
}

/// Remove archives for the same library and function under an older source
/// hash; the current key never looks at them.
void prune_old(const std::string& path, const std::string& prefix) {
  const fs::path keep(path);
  std::error_code error;
  fs::directory_iterator it(keep.parent_path(), error);
  if (error) {
    return;
  }
  for (const auto& entry : it) {
    const std::string name = entry.path().filename().string();
    if (name.size() <= 8 || name.compare(name.size() - 8, 8, ".archive") != 0 ||
        name.compare(0, prefix.size(), prefix) != 0 || entry.path() == keep) {
      continue;
    }
    std::error_code ignored;
    fs::remove(entry.path(), ignored);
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
    ++g_failures;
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
  if (!archive || !archive->addComputePipelineFunctions(descriptor.get(), &error)) {
    ++g_failures;
    return false;
  }
  const std::string temp =
      path + ".tmp." + std::to_string(static_cast<long long>(getpid()));
  auto url = NS::URL::fileURLWithPath(
      NS::String::string(temp.c_str(), NS::UTF8StringEncoding));
  if (!archive->serializeToURL(url, &error)) {
    std::error_code ignored;
    fs::remove(temp, ignored);
    ++g_failures;
    return false;
  }
  std::error_code rename_error;
  fs::rename(temp, path, rename_error);
  if (rename_error) {
    std::error_code ignored;
    fs::remove(temp, ignored);
    ++g_failures;
    return false;
  }
  ++g_writes;
  return true;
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

  const std::string path = archive_path(device, library_name, function, source, math_mode);
  NS::SharedPtr<MTL::BinaryArchive> archive = open_archive(metal, path);
  MTL::ComputePipelineState* created = nullptr;
  if (archive) {
    try {
      created = create_pipeline(metal, owned_function.get(), archive.get(), function);
    } catch (const std::exception&) {
      // An archive Metal rejects must not block the kernel.
      archive.reset();
      ++g_failures;
    }
  }
  if (created == nullptr) {
    created = create_pipeline(metal, owned_function.get(), nullptr, function);
    if (!path.empty() && write_archive(metal, owned_function.get(), path)) {
      prune_old(
          path, sanitize(library_name) + "~" + sanitize(function) + "~");
    }
  }
  ++g_pipelines_created;
  NS::SharedPtr<MTL::ComputePipelineState> owned = NS::TransferPtr(created);
  auto* result = owned.get();
  g_pipelines.emplace(key, std::move(owned));
  return result;
}

Stats stats() {
  std::lock_guard<std::mutex> lock(g_mutex);
  Stats out;
  out.dir = cache_dir();
  out.enabled = !out.dir.empty();
  out.loads = g_loads;
  out.writes = g_writes;
  out.pipelines = g_pipelines_created;
  out.failures = g_failures;
  return out;
}

} // namespace tachyon::metal_cache
