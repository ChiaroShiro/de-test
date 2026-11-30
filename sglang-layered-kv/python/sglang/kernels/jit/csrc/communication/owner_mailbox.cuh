/// \file owner_mailbox.cuh
/// \brief Bounded handoff between independent GPU contexts over CUDA IPC.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <limits>

namespace sglang {
namespace owner_mailbox {

// One requester and one responder per layer. The requester waits for the
// previous response before publishing another ticket. Equality therefore
// remains unambiguous across uint32 wrap and repeated CUDA graph replays.
SGL_DEVICE uint32_t acquire(const uint32_t* ptr) {
  uint32_t result;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(result) : "l"(ptr) : "memory");
  return result;
}

SGL_DEVICE void release(uint32_t* ptr, uint32_t value) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
}

SGL_DEVICE uint64_t timer_ns() {
  uint64_t result;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(result));
  return result;
}

// Separate cache lines for the request and reply writers.
constexpr int kWords = 64, kDone = 32;

__global__ void submit(const uint4* src, uint4* dest, int64_t vectors, uint32_t* flags) {
  for (int64_t i = threadIdx.x; i < vectors; i += blockDim.x) dest[i] = src[i];
  __syncthreads();
  if (threadIdx.x == 0) release(flags, acquire(flags) + 1u);
}

template <typename Index>
__global__ void submit_kv(const uint4* q, uint4* target, const uint4* k, const uint4* v,
                          uint4* cache_k, uint4* cache_v, const Index* indices, int32_t slots,
                          int32_t q_vecs, int32_t kv_vecs, int64_t q_pitch, int64_t k_pitch, int64_t v_pitch,
                          uint32_t* flags) {
  // One CTA per request. The counter is on the requester GPU, separate from
  // the two ticket cache lines. AtomInc resets it after the last arrival, so
  // a graph replay requires neither a separate memset nor a host epoch.
  const int32_t row = blockIdx.x;
  const int64_t slot = indices[row];
  if (slot < 0 || slot >= slots) __trap();
  if (target != q) {
    for (int32_t i = threadIdx.x; i < q_vecs; i += blockDim.x)
      target[static_cast<int64_t>(row) * q_vecs + i] = q[row * q_pitch + i];
  }
  // store_cache reserves slot zero. Several padded graph lanes may point
  // there concurrently; they still participate in the global Q ticket.
  if (slot != 0) {
    for (int32_t i = threadIdx.x; i < kv_vecs; i += blockDim.x) {
      cache_k[slot * kv_vecs + i] = k[row * k_pitch + i];
      cache_v[slot * kv_vecs + i] = v[row * v_pitch + i];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    // Publish Q (local HBM) and the new K/V rows (possibly remote) to all
    // owner CTAs before granting the ticket. Acq-rel atomics chain the
    // per-request CTAs' writes into the last CTA's system-scope release.
    const uint32_t last = gridDim.x - 1;
    uint32_t prior = 0;
    if (last != 0)
      asm volatile("atom.global.acq_rel.sys.inc.u32 %0, [%1], %2;"
                   : "=r"(prior) : "l"(flags + 16), "r"(last) : "memory");
    if (prior == last) release(flags, acquire(flags) + 1u);
  }
}

template <bool WaitForRequest>
__global__ void wait(uint32_t* flags, uint64_t timeout_ns, uint32_t sleep_ns) {
  // Only one thread polls; the full attention grid is launched *after* this
  // kernel retires. Other streams on the same context can make progress.
  if (threadIdx.x != 0) return;
  const uint64_t start = timer_ns();
  const uint32_t own_ticket = acquire(flags + (WaitForRequest ? kDone : 0));
  uint32_t* other = flags + (WaitForRequest ? 0 : kDone);
  for (;;) {
    const uint32_t seen = acquire(other);
    if (WaitForRequest ? seen != own_ticket : seen == own_ticket) return;
    if (timer_ns() - start > timeout_ns) __trap();
    __nanosleep(sleep_ns);
  }
}

__global__ void reply(uint32_t* flags) {
  if (threadIdx.x == 0) release(flags + kDone, acquire(flags));
}

__global__ void signal(uint32_t* flags, uint32_t value) {
  if (threadIdx.x == 0) release(flags, value);
}

__global__ void observe(const uint32_t* progress, const uint32_t* target, uint64_t timeout_ns) {
  if (threadIdx.x) return;
  const uint32_t ticket = acquire(target + kDone) + 1u;
  const uint64_t start = timer_ns();
  while (static_cast<int32_t>(acquire(progress)-ticket) < 0) {
    if (timer_ns()-start > timeout_ns) __trap();
    __nanosleep(256);
  }
}

template <typename Request, typename Length>
__global__ void publish_pages(const int32_t* table, const Request* requests, const Length* lengths,
                              int32_t* blocks, int32_t* published_lengths, int32_t rows, int64_t pitch,
                              int32_t max_context, int32_t columns, int32_t page) {
  const int32_t b = blockIdx.x;
  const int64_t n = lengths[b], req = requests[b];
  if (n < 0 || n > max_context) __trap();
  if (n && (req < 0 || req >= rows)) __trap();
  // A padded decode lane may legitimately use slot zero for its one-token
  // dummy page. Its table entry must remain in bounds just like a live lane.
  // TRTLLM's all-masked softmax has no specified zero-length result.
  // Broker zero-initializes the reserved page and store_cache/submit_kv
  // never write slot zero. One sentinel KV with V=0 yields exactly zero O.
  if (threadIdx.x == 0) published_lengths[b] = max(1, static_cast<int32_t>(n));
  for (int32_t col = threadIdx.x; col < columns; col += blockDim.x) {
    int32_t id = 0;
    const int32_t pos = col * page;
    if (pos < n) {
      const int32_t slot = table[req * pitch + pos];
      // This path requires genuine aligned physical pages, including the
      // last logical partial page; arbitrary page-size-1 slots are rejected.
      if (slot < 0 || slot % page != 0) __trap();
      const int32_t last = min(page - 1, static_cast<int32_t>(n) - 1 - pos);
      if (table[req * pitch + pos + last] != slot + last) __trap();
      id = slot / page;
    }
    blocks[static_cast<int64_t>(b) * columns + col] = id;
  }
}

}  // namespace owner_mailbox

/// \brief GPU-generated tickets and completion fences for a single producer/consumer.
struct OwnerMailbox {
  using T = tvm::ffi::TensorView;

  static uint32_t* flags_ptr(T flags) {
    host::TensorMatcher({owner_mailbox::kWords}).with_dtype<int32_t>().with_device<kDLCUDA>().ensure_alignment(128).verify(flags);
    return static_cast<uint32_t*>(flags.data_ptr());
  }

  /// \brief Copy the fresh query to IPC memory and release its ticket on this stream.
  static void submit(T q, T slot, T flags) {
    auto b = host::SymbolicSize{"batch"}, h = host::SymbolicSize{"heads"};
    auto device = host::SymbolicDevice{};
    host::TensorMatcher({b, h, 128}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(q).verify(slot);
    auto* ptr = flags_ptr(flags);
    CHECK_HOST(flags.device().device_id == device.unwrap().device_id && b.unwrap() > 0 && h.unwrap() > 0);
    const int64_t vectors = b.unwrap() * h.unwrap() * 16;
    host::LaunchKernel(1, 256, device.unwrap())(owner_mailbox::submit, static_cast<const uint4*>(q.data_ptr()),
                                                 static_cast<uint4*>(slot.data_ptr()), vectors, ptr);
  }

  /// \brief Fuse authoritative new-row stores and query publication.
  static void submit_kv(T q, T slot, T k, T v, T cache_k, T cache_v, T indices, T flags) {
    using namespace host;
    auto b = SymbolicSize{"batch"}, qh = SymbolicSize{"Q heads"}, kh = SymbolicSize{"KV heads"};
    auto slots = SymbolicSize{"slots"}, qp = SymbolicSize{"Q batch pitch"}, kp = SymbolicSize{"K batch pitch"}, vp = SymbolicSize{"V batch pitch"};
    auto dev = SymbolicDevice{};
    TensorMatcher({b,qh,128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).with_strides({qp,128,1}).ensure_alignment(16).verify(q);
    TensorMatcher({b,qh,128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(16).verify(slot);
    TensorMatcher({slots,kh,128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(16).verify(cache_k).verify(cache_v);
    TensorMatcher({b,kh,128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).with_strides({kp,128,1}).ensure_alignment(16).verify(k);
    TensorMatcher({b,kh,128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).with_strides({vp,128,1}).ensure_alignment(16).verify(v);
    TensorMatcher({b}).with_dtype<int32_t,int64_t>().with_device<kDLCUDA>(dev).verify(indices);
    auto* ptr = flags_ptr(flags);
    const int64_t bound = std::numeric_limits<int32_t>::max();
    CHECK_HOST(flags.device().device_id == dev.unwrap().device_id && b.unwrap() > 0 && b.unwrap() <= bound &&
               slots.unwrap() > 0 && slots.unwrap() <= bound && qh.unwrap() > 0 && kh.unwrap() > 0 &&
               qh.unwrap() <= bound / 16 && kh.unwrap() <= bound / 16);
    auto launch = [&](auto index) {
      using I = decltype(index);
      host::LaunchKernel(b.unwrap(), 128, dev.unwrap())(
          owner_mailbox::submit_kv<I>, static_cast<const uint4*>(q.data_ptr()), static_cast<uint4*>(slot.data_ptr()),
          static_cast<const uint4*>(k.data_ptr()), static_cast<const uint4*>(v.data_ptr()), static_cast<uint4*>(cache_k.data_ptr()),
          static_cast<uint4*>(cache_v.data_ptr()), static_cast<const I*>(indices.data_ptr()), static_cast<int32_t>(slots.unwrap()),
          static_cast<int32_t>(qh.unwrap() * 16), static_cast<int32_t>(kh.unwrap() * 16), q.stride(0) / 8,
          k.stride(0) / 8, v.stride(0) / 8, ptr);
    };
    if (host::is_type<int64_t>(indices.dtype())) launch(int64_t{});
    else launch(int32_t{});
  }

  /// \brief Bound a missing peer by a fatal device error that terminates this session.
  static void wait(T flags, bool request, int64_t timeout_ns) {
    wait_delay(flags, request, timeout_ns, 128);
  }

  static void wait_delay(T flags, bool request, int64_t timeout_ns, int64_t sleep_ns) {
    auto* ptr = flags_ptr(flags);
    CHECK_HOST(timeout_ns > 0 && sleep_ns >= 0 && sleep_ns <= 1'000'000);
    const auto ns = static_cast<uint64_t>(timeout_ns);
    const auto poll_ns = static_cast<uint32_t>(sleep_ns);
    if (request) host::LaunchKernel(1, 32, flags.device())(owner_mailbox::wait<true>, ptr, ns, poll_ns);
    else host::LaunchKernel(1, 32, flags.device())(owner_mailbox::wait<false>, ptr, ns, poll_ns);
  }

  /// \brief Release O to the requester after all owner attention work completed.
  static void reply(T flags) {
    host::LaunchKernel(1, 32, flags.device())(owner_mailbox::reply, flags_ptr(flags));
  }

  static void signal(T flags, int64_t value) {
    CHECK_HOST(value == 0 || value == 1);
    host::LaunchKernel(1, 32, flags.device())(owner_mailbox::signal, flags_ptr(flags), static_cast<uint32_t>(value));
  }

  static void observe(T progress, T target, int64_t timeout_ns) {
    CHECK_HOST(progress.device().device_id == target.device().device_id && timeout_ns>0);
    host::LaunchKernel(1,32,progress.device())(owner_mailbox::observe,flags_ptr(progress),flags_ptr(target),
                                                static_cast<uint64_t>(timeout_ns));
  }

  /// \brief Convert the current requests' aligned NHD pages into TRTLLM block IDs once per step.
  static void publish_pages(T table, T requests, T lengths, T blocks, T published_lengths,
                            int64_t context, int64_t page) {
    using namespace host;
    auto rows = SymbolicSize{"request pool"}, pitch = SymbolicSize{"table pitch"}, b = SymbolicSize{"batch"};
    auto dev = SymbolicDevice{};
    CHECK_HOST((page == 16 || page == 32 || page == 64) && context > 0 && context < std::numeric_limits<int32_t>::max() - page);
    TensorMatcher({rows,pitch}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(table);
    TensorMatcher({b}).with_dtype<int32_t,int64_t>().with_device<kDLCUDA>(dev).verify(requests);
    TensorMatcher({b}).with_dtype<int32_t,int64_t>().with_device<kDLCUDA>(dev).verify(lengths);
    const int64_t pages = (context + page - 1) / page;
    TensorMatcher({b,pages}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(blocks);
    TensorMatcher({b}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(published_lengths);
    CHECK_HOST(context <= pitch.unwrap() && rows.unwrap() <= std::numeric_limits<int32_t>::max());
    auto launch = [&](auto req_type, auto len_type) {
      using R = decltype(req_type);
      using L = decltype(len_type);
      if (!b.unwrap()) return;
      LaunchKernel(b.unwrap(), 128, dev.unwrap())(
          owner_mailbox::publish_pages<R,L>, static_cast<const int32_t*>(table.data_ptr()),
          static_cast<const R*>(requests.data_ptr()), static_cast<const L*>(lengths.data_ptr()),
          static_cast<int32_t*>(blocks.data_ptr()), static_cast<int32_t*>(published_lengths.data_ptr()),
          static_cast<int32_t>(rows.unwrap()),pitch.unwrap(),static_cast<int32_t>(context),
          static_cast<int32_t>(pages),static_cast<int32_t>(page));
    };
    if (is_type<int64_t>(requests.dtype())) {
      if (is_type<int64_t>(lengths.dtype())) launch(int64_t{},int64_t{});
      else launch(int64_t{},int32_t{});
    } else {
      if (is_type<int64_t>(lengths.dtype())) launch(int32_t{},int64_t{});
      else launch(int32_t{},int32_t{});
    }
  }
};
}  // namespace sglang
