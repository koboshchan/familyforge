#include "ff_cuda.hpp"

#include <stdexcept>

namespace ff {

bool cuda_is_available_native() { return false; }

bool cuda_reset_device_native(int device_id) {
    (void)device_id;
    return false;
}

CudaGPUProfile detect_cuda_profile_native(int n, int device_id, int batch_override) {
    (void)n;
    (void)device_id;
    (void)batch_override;
    return CudaGPUProfile{};
}

Stage1CudaOutput relax_stage1_only_cuda(
    const std::vector<Layout>&,
    double,
    const CudaGPUProfile&,
    int,
    int,
    uint64_t,
    const std::vector<double>&) {
    throw std::runtime_error("Built without CUDA support (FF_ENABLE_CUDA=OFF)");
}

Stage2CudaOutput relax_stage2_only_cuda(
    const std::vector<Layout>&,
    double,
    const CudaGPUProfile&) {
    throw std::runtime_error("Built without CUDA support (FF_ENABLE_CUDA=OFF)");
}

}  // namespace ff
