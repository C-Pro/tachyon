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
  std::uint64_t failures = 0;
};

/// Pipeline for `function`, reusing the process cache and, on a second start,
/// a serialized `MTLBinaryArchive` written by the first one. The archive path
/// also carries the device, OS, MLX version, this crate's version and an FNV-1a
/// hash of `source`, so a stale key misses and compiles instead of loading.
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

/// Counters and the resolved directory; `enabled` is false without `HOME`, a
/// usable directory or when `TACHYON_METAL_CACHE=0`.
Stats stats();

} // namespace tachyon::metal_cache
