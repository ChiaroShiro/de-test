/// \file peer_kv_decode.cuh
/// \brief SM100 paged GQA decode on local or IPC-mapped peer HBM.
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cudaTypedefs.h>
#include <limits>
#include <math_constants.h>
#include <type_traits>

namespace sglang {
namespace peer_decode {

constexpr int kDim = 128;
constexpr int kQueryTile = 8;
constexpr int kConsumers = 2;
constexpr int kThreads = (1 + kConsumers) * 32;
constexpr uint32_t kMask = 0xffffffffu;
constexpr float kLog2E = 1.4426950408889634f;

enum Transfer { Adaptive = 0, Gather4 = 1, Bulk = 2 };

struct TensorMaps {
  CUtensorMap gather_k, gather_v, affine_k, affine_v;
};

struct Params {
  const bf16_t* q;
  const bf16_t* k;
  const bf16_t* v;
  const int32_t* table;
  const void* requests;
  const void* lengths;
  bf16_t* out;
  float* partial;
  float* lse;
  int32_t table_rows, table_cols, slots, q_heads, kv_heads, splits;
  bool requests64, lengths64;
  float scale, soft_cap, v_scale;
};

struct WarpPartials {
  float acc[kConsumers][kQueryTile][kDim];
  float maximum[kConsumers][kQueryTile], sum[kConsumers][kQueryTile];
};

struct NoPartials {};

// At fixed bytes in flight, the pair schedule trades token depth for head
// width. A 512-byte row carries two neighboring NHD heads. Each consumer
// owns a distinct output head group, eliminating the inter-warp reduction.
template <int Pack>
struct Tile {
  static_assert(Pack == 1 || Pack == 2);
  static constexpr int rows = 16 * kConsumers / Pack, width = kDim * Pack;
};

template <int Stages, int Pack>
struct Shared {
  alignas(128) uint16_t k[Stages][Tile<Pack>::rows][Tile<Pack>::width];
  alignas(128) uint16_t v[Stages][Tile<Pack>::rows][Tile<Pack>::width];
  uint64_t full[Stages], empty[Stages];
  std::conditional_t<Pack == 1, WarpPartials, NoPartials> partials;
};

// The ordinary bulk helper addresses a single row. SM100 gather4 accepts
// four different slot IDs with the same feature offset in one TMA operation.
SGL_DEVICE void gather4(uint16_t* dst, const CUtensorMap* map, int x, int4 rows, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7];" ::
          "r"(device::ptx::to_shared(dst)), "l"(map), "r"(x), "r"(rows.x), "r"(rows.y),
          "r"(rows.z), "r"(rows.w), "r"(device::ptx::to_shared(bar)) : "memory");
}

SGL_DEVICE void affine(uint16_t* dst, const CUtensorMap* map, int x, int first, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2, %3}], [%4];" ::
          "r"(device::ptx::to_shared(dst)), "l"(map), "r"(x), "r"(first),
          "r"(device::ptx::to_shared(bar)) : "memory");
}

template <int Width>
SGL_DEVICE void bulk_row(uint16_t* dst, const bf16_t* src, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::
          "r"(device::ptx::to_shared(dst)), "l"(src), "n"(Width * sizeof(bf16_t)),
          "r"(device::ptx::to_shared(bar)) : "memory");
}

template <int Mode, int Stages, int Pack>
SGL_DEVICE void produce(const Params& p, const TensorMaps& maps, Shared<Stages, Pack>& s, const int32_t* slots,
                        int kv_head, int begin_tile, int end_tile, int length) {
  const int lane = device::get_lane_id();
  constexpr int rows_per_tile = Tile<Pack>::rows, width = Tile<Pack>::width;
  for (int tile = begin_tile; tile < end_tile; ++tile) {
    const int step = tile - begin_tile;
    const int stage = step % Stages;
    const int pos = tile * rows_per_tile + lane % rows_per_tile;
    // Only live slots are ever fetched, including for lanes of a ragged tail.
    const int row = slots[min(pos, length - 1)];
    if (static_cast<uint32_t>(row) >= static_cast<uint32_t>(p.slots)) __trap();
    if (step >= Stages) device::ptx::mbar_wait_parity(&s.empty[stage], (step / Stages - 1) & 1);
    if (lane == 0) {
      device::ptx::mbar_arrive_expect_tx(&s.full[stage], 2 * rows_per_tile * width * sizeof(bf16_t));
    }
    __syncwarp();
    if constexpr (Mode == Bulk) {
      if (lane < rows_per_tile) {
        const int64_t offset = (static_cast<int64_t>(row) * p.kv_heads + kv_head) * kDim;
        bulk_row<width>(s.k[stage][lane], p.k + offset, &s.full[stage]);
        bulk_row<width>(s.v[stage][lane], p.v + offset, &s.full[stage]);
      }
    } else {
      if constexpr (Mode == Adaptive) {
        const int first = __shfl_sync(kMask, row, 0);
        if (__all_sync(kMask, pos < length && row - lane % rows_per_tile == first)) {
          if (lane == 0) {
            affine(s.k[stage][0], &maps.affine_k, kv_head * kDim, first, &s.full[stage]);
            affine(s.v[stage][0], &maps.affine_v, kv_head * kDim, first, &s.full[stage]);
          }
          continue;
        }
      }
      const int base = lane & ~3;
      int4 rows = make_int4(__shfl_sync(kMask, row, base), __shfl_sync(kMask, row, base + 1),
                            __shfl_sync(kMask, row, base + 2), __shfl_sync(kMask, row, base + 3));
      if (lane < rows_per_tile && (lane & 3) == 0) {
        gather4(s.k[stage][lane], &maps.gather_k, kv_head * kDim, rows, &s.full[stage]);
        gather4(s.v[stage][lane], &maps.gather_v, kv_head * kDim, rows, &s.full[stage]);
      }
    }
  }
}

template <bool Transpose>
SGL_DEVICE uint2 load_matrix(const uint16_t* row) {
  uint2 b;
  const uint32_t addr = device::ptx::to_shared(row);
  if constexpr (Transpose) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.x), "=r"(b.y) : "r"(addr) : "memory");
  } else {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b.x), "=r"(b.y) : "r"(addr) : "memory");
  }
  return b;
}

// One warp handles up to eight query heads of one GQA group. In both the QK
// and PV MMA the unused upper eight rows of the m16n8 accumulator are zero.
SGL_DEVICE float2 mma(uint2 a, uint2 b, float2 c) {
  float2 d;
  asm volatile(
      "{ .reg .f32 u, v;\n"
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,u,v}, {%2,%8,%3,%8}, {%4,%5}, {%6,%7,%9,%9}; }"
      : "=f"(d.x), "=f"(d.y)
      : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y), "f"(c.x), "f"(c.y), "r"(0u), "f"(0.0f));
  return d;
}

SGL_DEVICE uint32_t pack_bf16(float2 p) {
  uint32_t packed;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(p.x), "f"(p.y));
  return packed;
}

SGL_DEVICE float scaled_logit(float dot, float scale, float cap) {
  const float x = dot * scale;
  return (cap > 0 ? cap * tanhf(x / cap) : x) * kLog2E;
}

template <bool Precise, int Stages, int Pack>
SGL_DEVICE void consume(const Params& p, Shared<Stages, Pack>& s, int consumer, int64_t base_head, int heads,
                        int begin_tile, int end_tile, int length, int live_splits) {
  const int lane = device::get_lane_id();
  const int head = lane / 4, pair = 2 * (lane & 3);
  const bf16_t* q = p.q + base_head * kDim;
  uint2 q_frag[kDim / 16];
#pragma unroll
  for (int k = 0; k < kDim / 16; ++k) {
    const auto* src = q + min(head, heads - 1) * kDim + 16 * k + pair;
    q_frag[k] = make_uint2(*reinterpret_cast<const uint32_t*>(src), *reinterpret_cast<const uint32_t*>(src + 8));
  }
  float maximum = -CUDART_INF_F, sum = 0.0f;
  float2 acc[kDim / 8] = {};
  for (int tile = begin_tile; tile < end_tile; ++tile) {
    const int step = tile - begin_tile, stage = step % Stages;
    device::ptx::mbar_wait_parity(&s.full[stage], (step / Stages) & 1);
    const int local = Pack == 1 ? consumer * 16 : 0;
    const int col = Pack == 2 ? consumer * kDim : 0;
    const int pos = tile * Tile<Pack>::rows + local;
    if (pos < length) {
      float2 scores[2] = {};
#pragma unroll
      for (int k = 0; k < kDim / 16; ++k) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const auto* row = &s.k[stage][local + n * 8 + (lane & 7)][col + k * 16 + (lane & 8)];
          scores[n] = mma(q_frag[k], load_matrix<false>(row), scores[n]);
        }
      }
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const int token = pos + n * 8 + pair;
        scores[n].x = token < length ? scaled_logit(scores[n].x, p.scale, p.soft_cap) : -CUDART_INF_F;
        scores[n].y = token + 1 < length ? scaled_logit(scores[n].y, p.scale, p.soft_cap) : -CUDART_INF_F;
      }
      float m = fmaxf(fmaxf(scores[0].x, scores[0].y), fmaxf(scores[1].x, scores[1].y));
      m = fmaxf(m, __shfl_xor_sync(kMask, m, 1));
      m = fmaxf(m, __shfl_xor_sync(kMask, m, 2));
      m = fmaxf(m, maximum);
      const float rescale = exp2f(maximum - m);
      maximum = m;
      float mass = 0.0f;
      uint2 probs, residual;
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const float2 v = make_float2(exp2f(scores[n].x - m), exp2f(scores[n].y - m));
        mass += v.x + v.y;
        const uint32_t hi = pack_bf16(v);
        (n == 0 ? probs.x : probs.y) = hi;
        if constexpr (Precise) {
          // BF16 and FP32 share the exponent. Recover each rounded operand
          // exactly, then preserve its residual in a second BF16 MMA.
          const auto lo = make_float2(v.x - __uint_as_float(hi << 16), v.y - __uint_as_float(hi & 0xffff0000u));
          (n == 0 ? residual.x : residual.y) = pack_bf16(lo);
        }
      }
      mass += __shfl_xor_sync(kMask, mass, 1);
      mass += __shfl_xor_sync(kMask, mass, 2);
      sum = sum * rescale + mass;
#pragma unroll
      for (int n = 0; n < kDim / 8; ++n) {
        const auto* row = &s.v[stage][local + (lane & 15)][col + n * 8];
        const float2 prev = make_float2(acc[n].x * rescale, acc[n].y * rescale);
        const uint2 values = load_matrix<true>(row);
        acc[n] = mma(probs, values, prev);
        if constexpr (Precise) acc[n] = mma(residual, values, acc[n]);
      }
    }
    __syncwarp();
    if (lane == 0) device::ptx::mbar_arrive(&s.empty[stage]);
  }
  if constexpr (Pack == 1) {
    if (pair == 0) {
      s.partials.maximum[consumer][head] = maximum;
      s.partials.sum[consumer][head] = sum;
    }
#pragma unroll
    for (int n = 0; n < kDim / 8; ++n) {
      *reinterpret_cast<float2*>(&s.partials.acc[consumer][head][n * 8 + pair]) = acc[n];
    }
  } else if (head < heads) {
    // Both heads' consumers have seen every token in their split. Each
    // warp can publish the result without a CTA barrier or shared scratch.
    const int64_t h = base_head + head, part = h * p.splits + blockIdx.y;
    if (live_splits > 1 && pair == 0) p.lse[part] = maximum + log2f(sum);
    const float inv = (live_splits == 1 ? p.v_scale : 1.0f) / sum;
#pragma unroll
    for (int n = 0; n < kDim / 8; ++n) {
      const int d = n * 8 + pair;
      const float2 val = make_float2(acc[n].x * inv, acc[n].y * inv);
      if (live_splits == 1) {
        *reinterpret_cast<uint32_t*>(p.out + h * kDim + d) = pack_bf16(val);
      } else {
        *reinterpret_cast<float2*>(p.partial + part * kDim + d) = val;
      }
    }
  }
}

SGL_DEVICE int64_t index_at(const void* ptr, bool is64, int i) {
  return is64 ? static_cast<const int64_t*>(ptr)[i] : static_cast<const int32_t*>(ptr)[i];
}

template <int Pack>
SGL_DEVICE int active_splits(int length, int capacity) {
  // A graph fixes the grid and workspace stride using a host upper bound.
  // Each request can use fewer CTAs as its actual length changes at replay.
  constexpr int grain = 2 * Tile<Pack>::rows;
  return min(capacity, max(1, (length + grain - 1) / grain));
}

template <int Mode, int Stages, int Pack, bool Precise>
__global__ __launch_bounds__(kThreads) void decode(const __grid_constant__ Params p,
                                                   const __grid_constant__ TensorMaps maps) {
  __shared__ Shared<Stages, Pack> s;
  const int batch = blockIdx.z, split = blockIdx.y;
  const int group = p.q_heads / p.kv_heads, q_tiles = (group + kQueryTile - 1) / kQueryTile;
  const int kv_head = (blockIdx.x / q_tiles) * Pack, within = (blockIdx.x % q_tiles) * kQueryTile;
  const int first_head = kv_head * group + within, heads = min(kQueryTile, group - within);
  const int64_t len = index_at(p.lengths, p.lengths64, batch);
  if (len < 0 || len > p.table_cols) __trap();
  const int length = static_cast<int>(len);
  const int live = active_splits<Pack>(length, p.splits);
  if (split >= live) return;
  const int64_t base_head = static_cast<int64_t>(batch) * p.q_heads + first_head;
  if (length == 0) {
    for (int i = threadIdx.x; i < Pack * heads * kDim; i += kThreads) {
      const int plane = i / (heads * kDim);
      p.out[(base_head + plane * group) * kDim + i % (heads * kDim)] = __float2bfloat16_rn(0.0f);
    }
    return;
  }
  const int64_t req = index_at(p.requests, p.requests64, batch);
  if (req < 0 || req >= p.table_rows) __trap();
  const int tiles = (length + Tile<Pack>::rows - 1) / Tile<Pack>::rows;
  const int chunk = tiles / live, extra = tiles % live;
  const int begin = split * chunk + min(split, extra);
  const int end = begin + chunk + (split < extra);

  if (threadIdx.x == 0) {
#pragma unroll
    for (int stage = 0; stage < Stages; ++stage) {
      device::ptx::mbar_init(&s.full[stage], 1);
      device::ptx::mbar_init(&s.empty[stage], kConsumers);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    produce<Mode>(p, maps, s, p.table + req * p.table_cols, kv_head, begin, end, length);
  } else {
    const int consumer = threadIdx.x / 32 - 1;
    consume<Precise>(p, s, consumer, base_head + (Pack == 2 ? consumer * group : 0),
            heads, begin, end, length, live);
  }
  if constexpr (Pack == 1) {
    __syncthreads();
    // Merge the consumer warps' independently accumulated softmaxes. No shared
    // K/V tile survives the block. Only normalized outputs and log-normalizers
    // cross a kernel boundary when a request is split among multiple CTAs.
    if (threadIdx.x < heads) {
      const int h = threadIdx.x;
      auto& state = s.partials;
      const float m = fmaxf(state.maximum[0][h], state.maximum[1][h]);
      const float w0 = state.sum[0][h] == 0 ? 0.0f : exp2f(state.maximum[0][h] - m);
      const float w1 = state.sum[1][h] == 0 ? 0.0f : exp2f(state.maximum[1][h] - m);
      const float denom = w0 * state.sum[0][h] + w1 * state.sum[1][h];
      const float inv = denom == 0 ? 0.0f : 1.0f / denom;
      state.sum[0][h] = w0 * inv;
      state.sum[1][h] = w1 * inv;
      if (live > 1) p.lse[(base_head + h) * p.splits + split] = denom == 0 ? -CUDART_INF_F : m + log2f(denom);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < heads * kDim; i += kThreads) {
      const int h = i / kDim, d = i % kDim;
      const auto& state = s.partials;
      const float value = state.acc[0][h][d] * state.sum[0][h] + state.acc[1][h][d] * state.sum[1][h];
      if (live == 1) {
        p.out[base_head * kDim + i] = __float2bfloat16_rn(value * p.v_scale);
      } else {
        p.partial[((base_head + h) * p.splits + split) * kDim + d] = value;
      }
    }
  }
}

template <int Pack>
__global__ void merge_splits(const __grid_constant__ Params p) {
  __shared__ float weights[64];
  const int head = blockIdx.x, tid = threadIdx.x;
  const int64_t base = static_cast<int64_t>(head) * p.splits;
  const int live = active_splits<Pack>(static_cast<int>(index_at(p.lengths, p.lengths64, head / p.q_heads)), p.splits);
  if (live == 1) return;  // The only live CTA already wrote p.out.
  if (tid < 32) {
    const float a = tid < live ? p.lse[base + tid] : -CUDART_INF_F;
    const float b = tid + 32 < live ? p.lse[base + tid + 32] : -CUDART_INF_F;
    float m = fmaxf(a, b);
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) m = fmaxf(m, __shfl_xor_sync(kMask, m, delta));
    const float wa = a == -CUDART_INF_F ? 0.0f : exp2f(a - m);
    const float wb = b == -CUDART_INF_F ? 0.0f : exp2f(b - m);
    float sum = wa + wb;
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) sum += __shfl_xor_sync(kMask, sum, delta);
    const float scale = sum == 0 ? 0.0f : p.v_scale / sum;
    weights[tid] = wa * scale;
    weights[tid + 32] = wb * scale;
  }
  __syncthreads();
  float acc = 0.0f;
  for (int part = 0; part < live; ++part) acc += weights[part] * p.partial[(base + part) * kDim + tid];
  p.out[static_cast<int64_t>(head) * kDim + tid] = __float2bfloat16_rn(acc);
}

// The cuda runtime resolves the driver entry point, so JIT loading does not
// rely on a link-time libcuda development symlink.
inline void encode(CUtensorMap& map, const void* src, int32_t slots, int32_t heads, uint32_t width, uint32_t rows) {
  static const auto encode_tiled = [] {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult status;
    CHECK_CUDA(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
    CHECK_HOST(status == cudaDriverEntryPointSuccess && fn);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
  }();
  const cuuint64_t dim[] = {static_cast<cuuint64_t>(heads) * kDim, static_cast<cuuint64_t>(slots)};
  const cuuint64_t stride[] = {dim[0] * sizeof(bf16_t)};
  const cuuint32_t box[] = {width, rows}, step[] = {1, 1};
  const CUresult result = encode_tiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(src),
                                      dim, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CHECK_HOST(result == CUDA_SUCCESS) << "cuTensorMapEncodeTiled failed with CUDA driver status " << int(result);
}

}  // namespace peer_decode

template <int Mode, int Stages, int Pack = 1, bool Precise = false>
struct PeerKVDecode {
  static_assert(Mode >= peer_decode::Adaptive && Mode <= peer_decode::Bulk);
  static_assert(Stages == 1 || Stages == 2);

  /// \brief Launch paged GQA decode and, for split requests, its FP32 merge.
  static void run(tvm::ffi::TensorView q, tvm::ffi::TensorView k, tvm::ffi::TensorView v, tvm::ffi::TensorView table,
                  tvm::ffi::TensorView requests, tvm::ffi::TensorView lengths, tvm::ffi::TensorView out,
                  int64_t max_seq_len, double scale, double cap, double v_scale) {
    using namespace host;
    using namespace peer_decode;
    auto b = SymbolicSize{"batch"}, hq = SymbolicSize{"query heads"}, hk = SymbolicSize{"KV heads"};
    auto slots = SymbolicSize{"slots"}, rq = SymbolicSize{"requests"}, ctx = SymbolicSize{"context"};
    auto dev = SymbolicDevice{};
    TensorMatcher({b, hq, kDim}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(4).verify(q).verify(out);
    TensorMatcher({slots, hk, kDim}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(16).verify(k).verify(v);
    TensorMatcher({rq, ctx}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(table);
    TensorMatcher({b}).with_dtype<int32_t, int64_t>().with_device<kDLCUDA>(dev).verify(requests);
    TensorMatcher({b}).with_dtype<int32_t, int64_t>().with_device<kDLCUDA>(dev).verify(lengths);
    const int64_t limit = std::numeric_limits<int32_t>::max();
    CHECK_HOST(b.unwrap() <= 65535 && hk.unwrap() > 0 && hk.unwrap() <= limit / kDim);
    CHECK_HOST(hq.unwrap() > 0 && hq.unwrap() <= limit / std::max<int64_t>(b.unwrap(), 1) && hq.unwrap() % hk.unwrap() == 0);
    CHECK_HOST(hk.unwrap() % Pack == 0 && hq.unwrap() / hk.unwrap() <= limit - kQueryTile);
    CHECK_HOST(rq.unwrap() <= limit && ctx.unwrap() <= limit - 2 * Tile<Pack>::rows && slots.unwrap() > 0 && slots.unwrap() <= limit);
    CHECK_HOST(max_seq_len >= 0 && std::isfinite(scale) && std::isfinite(cap) && cap >= 0 && std::isfinite(v_scale));
    if (b.unwrap() == 0) return;
    const auto device = dev.unwrap();
    const int32_t heads = static_cast<int32_t>(hq.unwrap()), kv_heads = static_cast<int32_t>(hk.unwrap());
    const int32_t groups = (kv_heads / Pack) * host::div_ceil(heads / kv_heads, kQueryTile);
    const int64_t target_ctas = 2 * runtime::get_sm_count(device.device_id);
    const int64_t max_tiles = host::div_ceil(std::min(max_seq_len, ctx.unwrap()), int64_t{2 * Tile<Pack>::rows});
    const int32_t splits = static_cast<int32_t>(std::clamp<int64_t>(
        host::div_ceil(target_ctas, b.unwrap() * groups), 1, std::clamp<int64_t>(max_tiles, 1, 64)));
    const size_t rows = splits > 1 ? static_cast<size_t>(b.unwrap()) * heads * splits : 0;
    auto workspace = ffi::alloc_workspace_tensor(rows * (kDim + 1) * sizeof(float), device);
    float* partial = rows ? static_cast<float*>(workspace.data_ptr()) : nullptr;
    const Params p{static_cast<const bf16_t*>(q.data_ptr()), static_cast<const bf16_t*>(k.data_ptr()),
                   static_cast<const bf16_t*>(v.data_ptr()), static_cast<const int32_t*>(table.data_ptr()),
                   requests.data_ptr(), lengths.data_ptr(), static_cast<bf16_t*>(out.data_ptr()), partial,
                   rows ? partial + rows * kDim : nullptr, static_cast<int32_t>(rq.unwrap()),
                   static_cast<int32_t>(ctx.unwrap()), static_cast<int32_t>(slots.unwrap()), heads, kv_heads, splits,
                   is_type<int64_t>(requests.dtype()), is_type<int64_t>(lengths.dtype()),
                   static_cast<float>(scale), static_cast<float>(cap), static_cast<float>(v_scale)};
    TensorMaps maps{};
    if constexpr (Mode != Bulk) {
      encode(maps.gather_k, p.k, p.slots, kv_heads, Tile<Pack>::width, 1);
      encode(maps.gather_v, p.v, p.slots, kv_heads, Tile<Pack>::width, 1);
    }
    if constexpr (Mode == Adaptive) {
      encode(maps.affine_k, p.k, p.slots, kv_heads, Tile<Pack>::width, Tile<Pack>::rows);
      encode(maps.affine_v, p.v, p.slots, kv_heads, Tile<Pack>::width, Tile<Pack>::rows);
    }
    const dim3 grid(groups, splits, static_cast<uint32_t>(b.unwrap()));
    LaunchKernel(grid, kThreads, device)(decode<Mode, Stages, Pack, Precise>, p, maps);
    if (splits > 1) LaunchKernel(b.unwrap() * heads, kDim, device)(merge_splits<Pack>, p);
  }
};

}  // namespace sglang
