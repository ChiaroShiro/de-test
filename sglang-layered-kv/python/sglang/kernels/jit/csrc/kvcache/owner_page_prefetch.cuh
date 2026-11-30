/// \file owner_page_prefetch.cuh
/// \brief Warm limited immutable prefix pages on their physical owner's existing L2.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <algorithm>
#include <limits>

namespace sglang {
namespace owner_page_hint {

template <bool WithValue>
__global__ void issue(const char* keys, const char* values, const int32_t* pages, const int32_t* lengths,
                      int32_t batch, int32_t columns, int32_t page_size, int32_t page_bytes, int32_t physical_pages,
                      uint32_t budget_pages) {
  const uint32_t lane = device::get_lane_id();
  for (uint32_t j=blockIdx.x*4+threadIdx.x/32; j<budget_pages; j+=gridDim.x*4) {
    // Round robin across sequences, contiguous oldest pages within each
    // sequence. Do not warm a page containing the current, unwritten KV row.
    const uint32_t col=j/static_cast<uint32_t>(batch), req=j%static_cast<uint32_t>(batch);
    if (col>=static_cast<uint32_t>(columns) || col>=static_cast<uint32_t>(max(0,lengths[req]-1)/page_size)) continue;
    const int32_t page=pages[static_cast<int64_t>(req)*columns+col];
    if (page<=0 || page>=physical_pages) __trap();
    if (lane==0) {
      const int64_t offset=static_cast<int64_t>(page)*page_bytes;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(keys+offset), "r"(page_bytes));
      if constexpr (WithValue)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(values+offset), "r"(page_bytes));
    }
  }
}
}  // namespace owner_page_hint

template <bool WithValue>
struct OwnerPagePrefetch {
  using T = tvm::ffi::TensorView;
  /// \brief All inputs, including the canonical K/V allocation, belong to the launching GPU.
  static void run(T k, T v, T table, T lengths, int64_t page, int64_t budget, int64_t blocks) {
    using namespace host;
    auto slots=SymbolicSize{"cache slots"},heads=SymbolicSize{"KV heads"},b=SymbolicSize{"batch"},cols=SymbolicSize{"logical pages"};
    auto dev=SymbolicDevice{};
    TensorMatcher({slots,heads,128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(16).verify(k).verify(v);
    TensorMatcher({b,cols}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(table);
    TensorMatcher({b}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(lengths);
    constexpr int64_t bound=std::numeric_limits<int32_t>::max();
    CHECK_HOST((page==16 || page==32 || page==64) && slots.unwrap()>0 && slots.unwrap()<=bound && slots.unwrap()%page==0);
    const int64_t bytes=page*heads.unwrap()*128*sizeof(bf16_t);
    CHECK_HOST(bytes>0 && bytes<=bound && b.unwrap()>0 && cols.unwrap()>0 && b.unwrap()*cols.unwrap()<bound);
    CHECK_HOST(blocks>0 && blocks<=1024 && budget>0);
    const uint32_t count=static_cast<uint32_t>(std::min(b.unwrap()*cols.unwrap(),budget/(bytes*(WithValue?2:1))));
    if (!count) return;
    const uint32_t grid=std::min(static_cast<uint32_t>(blocks),host::div_ceil(count,4u));
    LaunchKernel(grid,128,dev.unwrap())(owner_page_hint::issue<WithValue>,static_cast<const char*>(k.data_ptr()),
        static_cast<const char*>(v.data_ptr()),static_cast<const int32_t*>(table.data_ptr()),static_cast<const int32_t*>(lengths.data_ptr()),
        static_cast<int32_t>(b.unwrap()),static_cast<int32_t>(cols.unwrap()),static_cast<int32_t>(page),static_cast<int32_t>(bytes),
        static_cast<int32_t>(slots.unwrap()/page),count);
  }
};
}  // namespace sglang
