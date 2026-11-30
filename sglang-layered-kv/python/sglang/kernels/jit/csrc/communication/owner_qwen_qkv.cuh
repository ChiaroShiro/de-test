/// \file owner_qwen_qkv.cuh
/// \brief BF16 Qwen3 decode Q/K normalization, NeoX rotation, KV append and optional Q ticket.
#pragma once

#include <sgl_kernel/impl/norm.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <limits>

namespace sglang {
namespace owner_qwen {

struct Params {
  const bf16_t* qkv;
  const bf16_t* qw;
  const bf16_t* kw;
  const float* trigonometry;
  const void* positions;
  const void* locations;
  bf16_t* q_out;
  bf16_t* cache_k;
  bf16_t* cache_v;
  uint32_t* flags;
  int64_t packed_pitch, output_pitch;
  int32_t qheads, kheads, slots, pos_cap, groups;
  float eps;
  bool pos64, loc64;
};

SGL_DEVICE int64_t index(const void* ptr, int32_t row, bool wide) {
  return wide ? static_cast<const int64_t*>(ptr)[row] : static_cast<const int32_t*>(ptr)[row];
}

template <bool Publish, bool DeviceCounter>
__global__ void qkv(const __grid_constant__ Params p) {
  constexpr int dim = 128, warps = 4;
  using namespace device;
  using Fragment = norm::StorageType<bf16_t, dim>;
  static_assert(sizeof(Fragment) == 8);
  const int token = blockIdx.x / p.groups;
  const int head = (blockIdx.x % p.groups) * warps + threadIdx.x / 32;
  const int lane = get_lane_id();
  if (head < p.qheads + p.kheads) {
    const int64_t pos = index(p.positions, token, p.pos64);
    if (pos < 0 || pos >= p.pos_cap) __trap();
    const bool query = head < p.qheads;
    const bf16_t* row = p.qkv + token * p.packed_pitch + head * dim;
    // Reuse the stock RMSNorm primitive, including the intermediate BF16
    // rounding. Its warp and half-warp implementations agree bit for bit.
    const auto normed = norm::apply_norm_warp<dim>(load_as<Fragment>(row,lane),
        load_as<Fragment>(query ? p.qw : p.kw,lane), p.eps);
    const float* angles = p.trigonometry + pos * dim + (lane % 16) * 4;
    Fragment rotated;
#pragma unroll
    for (int j=0;j<2;++j) {
      // NeoX partners are 64 features apart, in XOR-16 warp lanes.
      const auto word = __shfl_xor_sync(0xffffffffu, __builtin_bit_cast(uint32_t, __nv_bfloat162_raw(normed[j])), 16);
      const auto other = cast<fp32x2_t>(__nv_bfloat162(__builtin_bit_cast(__nv_bfloat162_raw,word)));
      const auto self = cast<fp32x2_t>(normed[j]);
      const auto c = *reinterpret_cast<const float2*>(angles + 2*j);
      const auto s = *reinterpret_cast<const float2*>(angles + dim/2 + 2*j);
      // Match the stock rope_rotate_head expression and FP32 FMA contract.
      if (lane < 16) rotated[j] = cast<bf16x2_t,fp32x2_t>({self.x*c.x-other.x*s.x,self.y*c.y-other.y*s.y});
      else rotated[j] = cast<bf16x2_t,fp32x2_t>({other.x*s.x+self.x*c.x,other.y*s.y+self.y*c.y});
    }
    if (query) {
      store_as<Fragment>(p.q_out + token*p.output_pitch + head*dim,rotated,lane);
    } else {
      const int64_t loc = index(p.locations,token,p.loc64);
      if (loc < 0 || loc >= p.slots) __trap();
      if (loc != 0) {
        const int64_t offset = (loc*p.kheads + head-p.qheads)*dim;
        store_as<Fragment>(p.cache_k+offset,rotated,lane);
        store_as<Fragment>(p.cache_v+offset,load_as<Fragment>(row+p.kheads*dim,lane),lane);
      }
    }
  }
  if constexpr (Publish) {
    __syncthreads();
    if (threadIdx.x == 0) {
      const uint32_t last = gridDim.x-1;
      uint32_t prior = 0;
      if (last) {
        // The completion word is exclusive to the CTAs of this submitting
        // grid. GPU-scope acq-rel RMWs form an observation chain on one
        // aligned word in one domain. Only the final ticket is read by
        // the other GPU. Its release must remain system-scoped.
        if constexpr (DeviceCounter)
          asm volatile("atom.global.acq_rel.gpu.inc.u32 %0,[%1],%2;" : "=r"(prior) : "l"(p.flags+16),"r"(last) : "memory");
        else
          asm volatile("atom.global.acq_rel.sys.inc.u32 %0,[%1],%2;" : "=r"(prior) : "l"(p.flags+16),"r"(last) : "memory");
      }
      if (prior == last) {
        uint32_t ticket;
        asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(ticket) : "l"(p.flags) : "memory");
        asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(p.flags),"r"(ticket+1) : "memory");
      }
    }
  }
}
}  // namespace owner_qwen

/// \brief Launch only for TP1 dense NeoX full-rotary BF16 Qwen3 decode.
template <bool DeviceCounter>
struct OwnerQwenQKV {
  using T = tvm::ffi::TensorView;
  static void run(T packed,T qw,T kw,T angles,T positions,T cache_k,T cache_v,T loc,T out,T flags,double eps,bool publish) {
    using namespace host;
    auto b=SymbolicSize{"batch"}, hq=SymbolicSize{"query heads"}, hk=SymbolicSize{"KV heads"};
    auto slots=SymbolicSize{"slots"}, pos=SymbolicSize{"cos/sin positions"}, qp=SymbolicSize{"query pitch"};
    auto dev=SymbolicDevice{};
    TensorMatcher({b,hq,128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).with_strides({qp,128,1}).ensure_alignment(8).verify(out);
    TensorMatcher({slots,hk,128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(8).verify(cache_k).verify(cache_v);
    TensorMatcher({b,hq.unwrap()+2*hk.unwrap(),128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(8).verify(packed);
    TensorMatcher({128}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(8).verify(qw).verify(kw);
    TensorMatcher({pos,128}).with_dtype<float>().with_device<kDLCUDA>(dev).ensure_alignment(8).verify(angles);
    TensorMatcher({b}).with_dtype<int32_t,int64_t>().with_device<kDLCUDA>(dev).verify(positions);
    TensorMatcher({b}).with_dtype<int32_t,int64_t>().with_device<kDLCUDA>(dev).verify(loc);
    TensorMatcher({64}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).ensure_alignment(128).verify(flags);
    constexpr int32_t limit=std::numeric_limits<int32_t>::max();
    CHECK_HOST(hq.unwrap()>0 && hk.unwrap()>0 && hq.unwrap()+2*hk.unwrap()<limit/128 && pos.unwrap()<=limit && slots.unwrap()<=limit);
    const int groups=static_cast<int>((hq.unwrap()+hk.unwrap()+3)/4);
    CHECK_HOST(b.unwrap()>0 && b.unwrap()<=limit/groups && eps>0);
    const owner_qwen::Params p{static_cast<const bf16_t*>(packed.data_ptr()),static_cast<const bf16_t*>(qw.data_ptr()),
        static_cast<const bf16_t*>(kw.data_ptr()),static_cast<const float*>(angles.data_ptr()),positions.data_ptr(),loc.data_ptr(),
        static_cast<bf16_t*>(out.data_ptr()),static_cast<bf16_t*>(cache_k.data_ptr()),static_cast<bf16_t*>(cache_v.data_ptr()),
        static_cast<uint32_t*>(flags.data_ptr()),packed.stride(0),out.stride(0),static_cast<int>(hq.unwrap()),static_cast<int>(hk.unwrap()),
        static_cast<int>(slots.unwrap()),static_cast<int>(pos.unwrap()),groups,static_cast<float>(eps),
        host::is_type<int64_t>(positions.dtype()),host::is_type<int64_t>(loc.dtype())};
    auto kernel=publish ? owner_qwen::qkv<true,DeviceCounter> : owner_qwen::qkv<false,DeviceCounter>;
    LaunchKernel(b.unwrap()*groups,128,dev.unwrap())(kernel,p);
  }
};
}  // namespace sglang
