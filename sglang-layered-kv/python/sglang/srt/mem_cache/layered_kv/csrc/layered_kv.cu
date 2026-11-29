// GB200 layer-owned KV: CUDA IPC allocation and genuine TMA peer reads.
// TMA has no global-to-global instruction. Each CTA stages a tile through
// its own shared memory, then writes local HBM for the existing attention API.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

struct Allocation {
  int64_t bytes;
  int device;
};

// Deliberately process-local: an IPC importer cannot export another owner's
// allocation, nor can an arbitrary allocator suballocation be exported.
std::mutex allocations_mutex;
std::unordered_map<void*, Allocation> allocations;

void check_device(int device) {
  int count = 0;
  C10_CUDA_CHECK(cudaGetDeviceCount(&count));
  TORCH_CHECK(device >= 0 && device < count, "Invalid CUDA device: ", device);
  cudaDeviceProp prop{};
  C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  TORCH_CHECK(prop.major == 10 && prop.minor == 0,
              "Layer-owned KV requires an SM100 GPU (GB200); got SM",
              prop.major, prop.minor);
  TORCH_CHECK(prop.unifiedAddressing, "CUDA unified addressing is required");
}

void release_memory(void* ptr, int device, bool imported) noexcept {
  int previous = -1;
  const bool have_previous = cudaGetDevice(&previous) == cudaSuccess;
  if (cudaSetDevice(device) == cudaSuccess) {
    // Deleters cannot throw, particularly during interpreter shutdown.
    if (imported) {
      cudaIpcCloseMemHandle(ptr);
    } else {
      cudaFree(ptr);
    }
  }
  if (have_previous && previous != device) {
    cudaSetDevice(previous);
  }
}

torch::Tensor allocate(int64_t bytes, int device) {
  TORCH_CHECK(bytes > 0, "Allocation size must be positive");
  check_device(device);
  const c10::cuda::CUDAGuard guard(device);
  void* ptr = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&ptr, static_cast<size_t>(bytes)));
  try {
    std::lock_guard<std::mutex> lock(allocations_mutex);
    allocations.emplace(ptr, Allocation{bytes, device});
  } catch (...) {
    cudaFree(ptr);
    throw;
  }
  auto ownership = std::shared_ptr<void>(
      ptr, [device](void* p) {
        {
          std::lock_guard<std::mutex> lock(allocations_mutex);
          allocations.erase(p);
        }
        release_memory(p, device, false);
      });
  return at::for_blob(ptr, {bytes})
      .deleter([ownership](void*) {})
      .options(torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device))
      .target_device(c10::Device(c10::kCUDA, device))
      .make_tensor();
}

pybind11::bytes export_handle(const torch::Tensor& tensor) {
  TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() && tensor.dim() == 1 &&
                  tensor.scalar_type() == torch::kUInt8,
              "Export requires a complete one-dimensional uint8 CUDA allocation");
  std::lock_guard<std::mutex> lock(allocations_mutex);
  const auto found = allocations.find(tensor.data_ptr());
  TORCH_CHECK(found != allocations.end() &&
                  found->second.bytes == tensor.numel() &&
                  found->second.device == tensor.get_device(),
              "Only a complete dedicated layer-owned allocation can be exported");
  const c10::cuda::CUDAGuard guard(tensor.device());
  cudaIpcMemHandle_t handle{};
  C10_CUDA_CHECK(cudaIpcGetMemHandle(&handle, tensor.data_ptr()));
  return pybind11::bytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
}

torch::Tensor import_handle(pybind11::bytes serialized, int64_t bytes, int device) {
  const std::string raw = serialized;
  TORCH_CHECK(raw.size() == sizeof(cudaIpcMemHandle_t), "Invalid CUDA IPC handle size");
  TORCH_CHECK(bytes > 0, "Imported allocation size must be positive");
  check_device(device);
  const c10::cuda::CUDAGuard guard(device);
  cudaIpcMemHandle_t handle{};
  std::memcpy(&handle, raw.data(), sizeof(handle));
  void* ptr = nullptr;
  C10_CUDA_CHECK(cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess));
  // The mapping belongs to this context. Its physical HBM belongs to a peer.
  auto ownership = std::shared_ptr<void>(
      ptr, [device](void* p) { release_memory(p, device, true); });
  // from_blob without target_device asks cudaPointerGetAttributes for the
  // physical owner and rejects the importing device in TensorOptions.
  return at::for_blob(ptr, {bytes})
      .deleter([ownership](void*) {})
      .options(torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, device))
      .target_device(c10::Device(c10::kCUDA, device))
      .make_tensor();
}

int64_t check_rows(const torch::Tensor& src, const torch::Tensor& dst) {
  TORCH_CHECK(src.is_cuda() && dst.is_cuda(), "Rows must be CUDA tensors");
  TORCH_CHECK(src.device() == dst.device(),
              "IPC mappings and local tensors must be tagged with the compute device");
  TORCH_CHECK(src.dim() == 3 && dst.dim() == 3,
              "Rows must have shape [slots, heads, head_dim]");
  TORCH_CHECK(src.is_contiguous() && dst.is_contiguous(), "Rows must be contiguous");
  TORCH_CHECK(src.scalar_type() == dst.scalar_type() && !src.is_quantized() &&
                  !dst.is_quantized(), "Source and destination dtypes must match");
  TORCH_CHECK(src.size(1) == dst.size(1) && src.size(2) == dst.size(2),
              "Source and destination row shapes must match");
  TORCH_CHECK(src.size(1) > 0 && src.size(2) > 0, "Row shape must be nonempty");
  TORCH_CHECK(src.size(1) <= std::numeric_limits<int64_t>::max() / src.size(2) /
                               static_cast<int64_t>(src.element_size()),
              "Row size overflow");
  const int64_t row_bytes = src.size(1) * src.size(2) * src.element_size();
  TORCH_CHECK(src.size(0) <= std::numeric_limits<int64_t>::max() / row_bytes &&
                  dst.size(0) <= std::numeric_limits<int64_t>::max() / row_bytes,
              "Tensor byte size overflow");
  TORCH_CHECK(row_bytes % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(src.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0,
              "Layer-owned KV requires 16-byte aligned pointers and row sizes");
  return row_bytes;
}

void check_indices(const torch::Tensor& indices, const torch::Tensor& rows) {
  TORCH_CHECK(indices.is_cuda() && indices.device() == rows.device() &&
                  indices.scalar_type() == torch::kInt64 && indices.dim() == 1 &&
                  indices.is_contiguous(),
              "Indices must be a contiguous int64 CUDA vector on the compute device");
}

constexpr int kTileBytes = 16 * 1024;

__device__ __forceinline__ void wait_barrier(uint32_t bar, uint32_t phase) {
  asm volatile(
      "{ .reg .pred done;\n"
      "wait_again:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
      "@!done bra wait_again;\n"
      "}\n"
      : : "r"(bar), "r"(phase) : "memory");
}

__global__ void tma_gather_kernel(
    const uint8_t* src, uint8_t* dst, const int64_t* indices,
    int64_t count, int64_t src_rows, int64_t dst_rows, int64_t row_bytes,
    int64_t tiles_per_row) {
  __shared__ __align__(16) uint8_t tile[kTileBytes];
  __shared__ __align__(8) uint64_t barrier;
  // A single issuer per CTA minimizes the SM resources spent on transport.
  if (threadIdx.x != 0) return;
  const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(&barrier));
  const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(tile));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" : : "r"(bar) : "memory");
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
  uint32_t phase = 0;
  for (int64_t work = blockIdx.x; work < count * tiles_per_row; work += gridDim.x) {
    const int64_t row = indices[work / tiles_per_row];
    // Device assertions avoid a host synchronization of the index vector.
    CUDA_KERNEL_ASSERT(row >= 0 && row < src_rows && row < dst_rows);
    const int64_t offset = (work % tiles_per_row) * kTileBytes;
    const uint32_t bytes = static_cast<uint32_t>(
        row_bytes - offset < kTileBytes ? row_bytes - offset : kTileBytes);
    const uint8_t* from = src + row * row_bytes + offset;
    uint8_t* to = dst + row * row_bytes + offset;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 : : "r"(bar), "r"(bytes) : "memory");
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        : : "r"(shared), "l"(from), "r"(bytes), "r"(bar) : "memory");
    wait_barrier(bar, phase);
    phase ^= 1;
    // Barrier completion orders the TMA write to shared before this TMA read.
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                 : : "l"(to), "r"(shared), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.commit_group;" : : : "memory");
    // Full wait, not .read: destination HBM must be ready for the consumer.
    asm volatile("cp.async.bulk.wait_group 0;" : : : "memory");
  }
  asm volatile("mbarrier.inval.shared::cta.b64 [%0];" : : "r"(bar) : "memory");
}

__global__ void copy_rows_kernel(
    const uint8_t* src, uint8_t* dst, const int64_t* src_indices,
    const int64_t* dst_indices, int64_t count, int64_t src_rows,
    int64_t dst_rows, int64_t row_bytes) {
  const int64_t vectors = row_bytes / sizeof(uint4);
  for (int64_t request = blockIdx.x; request < count; request += gridDim.x) {
    const int64_t from = src_indices[request];
    const int64_t to = dst_indices[request];
    CUDA_KERNEL_ASSERT(from >= 0 && from < src_rows && to >= 0 && to < dst_rows);
    const uint4* source = reinterpret_cast<const uint4*>(src + from * row_bytes);
    uint4* target = reinterpret_cast<uint4*>(dst + to * row_bytes);
    for (int64_t v = threadIdx.x; v < vectors; v += blockDim.x) {
      target[v] = source[v];
    }
  }
}

void tma_gather(const torch::Tensor& src, const torch::Tensor& dst,
                const torch::Tensor& indices, int blocks) {
  const int64_t row_bytes = check_rows(src, dst);
  check_indices(indices, dst);
  TORCH_CHECK(blocks >= 1 && blocks <= 256, "TMA block count must be in [1, 256]");
  if (indices.numel() == 0) return;
  TORCH_CHECK(src.data_ptr() != dst.data_ptr(), "TMA gather must use a distinct staging buffer");
  const int64_t tiles = (row_bytes - 1) / kTileBytes + 1;
  TORCH_CHECK(indices.numel() <= std::numeric_limits<int64_t>::max() / tiles,
              "TMA work size overflow");
  const c10::cuda::CUDAGuard guard(dst.device());
  tma_gather_kernel<<<static_cast<unsigned>(std::min<int64_t>(blocks, indices.numel() * tiles)),
                      32, 0, at::cuda::getCurrentCUDAStream(dst.get_device())>>>(
      static_cast<const uint8_t*>(src.data_ptr()), static_cast<uint8_t*>(dst.data_ptr()),
      indices.data_ptr<int64_t>(), indices.numel(), src.size(0), dst.size(0), row_bytes, tiles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void copy_rows(const torch::Tensor& src, const torch::Tensor& dst,
               const torch::Tensor& src_indices, const torch::Tensor& dst_indices) {
  const int64_t row_bytes = check_rows(src, dst);
  check_indices(src_indices, src);
  check_indices(dst_indices, dst);
  TORCH_CHECK(src_indices.numel() == dst_indices.numel(), "Index vector lengths must match");
  if (src_indices.numel() == 0) return;
  const c10::cuda::CUDAGuard guard(dst.device());
  copy_rows_kernel<<<static_cast<unsigned>(std::min<int64_t>(src_indices.numel(), 256)),
                     128, 0, at::cuda::getCurrentCUDAStream(dst.get_device())>>>(
      static_cast<const uint8_t*>(src.data_ptr()), static_cast<uint8_t*>(dst.data_ptr()),
      src_indices.data_ptr<int64_t>(), dst_indices.data_ptr<int64_t>(),
      src_indices.numel(), src.size(0), dst.size(0), row_bytes);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("allocate", &allocate);
  module.def("export_handle", &export_handle);
  module.def("import_handle", &import_handle);
  module.def("tma_gather", &tma_gather);
  module.def("copy_rows", &copy_rows);
}
