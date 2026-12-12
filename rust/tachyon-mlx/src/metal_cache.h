#pragma once

#include <cstdint>
#include <string>

namespace MTL {
class ComputePipelineState;
class Library;
} // namespace MTL

namespace mlx::core::metal {
class Device;
} // namespace mlx::core::metal

namespace tachyon::metal_cache {

/// Process-wide counters of the pipeline archive cache.
struct Stats {
  bool enabled = false;
  std::string dir;
  std::uint64_t loads = 0;
  std::uint64_t writes = 0;
  std::uint64_t pipelines = 0;
  /// Pipelines compiled from source because no archive had them.
  std::uint64_t compiles = 0;
  std::uint64_t failures = 0;
};

/// Pipeline for `function`, reusing the process cache and, on a second start,
/// a serialized `MTLBinaryArchive` written by the first one. The archive path
/// also carries the device, OS, MLX version, this crate's version and an FNV-1a
/// hash of `source`, so a stale key misses and compiles instead of loading.
/// On a miss the archive is written afterwards on a background thread.
///
/// The cache owns the returned pipeline; it stays valid for the process.
/// A cache read or write failure is not fatal: the pipeline is compiled as if
/// the cache were off, so a corrupt or unwritable archive never blocks a load.
MTL::ComputePipelineState* pipeline(
    mlx::core::metal::Device& device,
    MTL::Library* library,
    const std::string& library_name,
    const std::string& function,
    const std::string& source,
    int math_mode);

/// Wait until every queued archive write has finished. Pipelines never wait
/// for their archive; tests and tools that read the directory do.
void flush();

/// Counters and the resolved directory; `enabled` is false without a usable
/// directory or unless `TACHYON_METAL_CACHE` is 1, true, on or yes.
Stats stats();

} // namespace tachyon::metal_cache
