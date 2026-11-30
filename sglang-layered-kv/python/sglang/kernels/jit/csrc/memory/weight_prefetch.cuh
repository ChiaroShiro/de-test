/// \file weight_prefetch.cuh
/// \brief Give the local L2 controller asynchronous hints for upcoming BF16 weights.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <algorithm>
#include <limits>

namespace sglang {
namespace weight_prefetch {
constexpr uint32_t chunk_bytes = 4096;

// The primary weight is one physical row-major output projection. For the
// packed gate/up weight split the optional budget equally across its two
// contiguous matrices; both are consumed by the following SwiGLU GEMM.
template <bool Bulk>
__global__ void issue(const char* w_o, const char* gate, const char* up,
                      uint32_t o_chunks, uint32_t half_chunks) {
  const uint32_t count = o_chunks + 2 * half_chunks;
  const uint32_t lane = device::get_lane_id();
  uint32_t task = blockIdx.x * 4 + threadIdx.x / 32;
  for (; task < count; task += gridDim.x * 4) {
    uint32_t index = task;
    const char* base = w_o;
    if (task >= o_chunks) {
      index -= o_chunks;
      base = gate;
      if (index >= half_chunks) { index -= half_chunks; base = up; }
    }
    const char* addr = base + static_cast<uint64_t>(index) * chunk_bytes;
    if constexpr (Bulk) {
      if (lane == 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(addr), "n"(chunk_bytes));
    } else {
      // Each lane names a 128-byte line in the same 4 KiB region.
      asm volatile("prefetch.global.L2 [%0];" :: "l"(addr + 128 * lane));
    }
  }
}
}  // namespace weight_prefetch

template <bool Bulk>
struct WeightPrefetch {
  using T = tvm::ffi::TensorView;
  /// \brief Tensors are read-only local weights; neither correctness nor stream progress depends on the hint.
  static void run(T o, T gate_up, int64_t gate_bytes, int64_t max_blocks) {
    using namespace host;
    auto in = SymbolicSize{"input"}, hidden = SymbolicSize{"hidden"}, both = SymbolicSize{"gate+up rows"};
    auto dev = SymbolicDevice{};
    TensorMatcher({hidden,in}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(16).verify(o);
    TensorMatcher({both,hidden}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(16).verify(gate_up);
    CHECK_HOST(gate_bytes >= 0 && gate_bytes <= both.unwrap() * hidden.unwrap() * 2 && max_blocks >= 1 && max_blocks <= 1024);
    const int64_t o_size = hidden.unwrap()*in.unwrap()*2, plane_bytes = both.unwrap()*hidden.unwrap();
    CHECK_HOST(both.unwrap() % 2 == 0 && plane_bytes % 16 == 0 && o_size % weight_prefetch::chunk_bytes == 0 &&
               gate_bytes % (2 * weight_prefetch::chunk_bytes) == 0);
    CHECK_HOST(o_size/weight_prefetch::chunk_bytes + gate_bytes/weight_prefetch::chunk_bytes
               <= std::numeric_limits<uint32_t>::max()-4u);
    const uint32_t a = static_cast<uint32_t>(o_size / weight_prefetch::chunk_bytes);
    const uint32_t b = static_cast<uint32_t>(gate_bytes / (2 * weight_prefetch::chunk_bytes));
    auto* weight=static_cast<const char*>(gate_up.data_ptr());
    const auto grid=std::min(static_cast<uint32_t>(max_blocks), host::div_ceil(a+2*b,4u));
    if (grid) LaunchKernel(grid,128,dev.unwrap())(weight_prefetch::issue<Bulk>,static_cast<const char*>(o.data_ptr()),
                                                   weight,weight+plane_bytes,a,b);
  }
};
}  // namespace sglang
