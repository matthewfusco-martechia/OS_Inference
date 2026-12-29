
// Appended to the exact quantized.cpp owning the anonymous helper.
// No model, array, stream, compute encoder or speculative dispatch.
namespace mlx::core {
extern "C" MTL::ComputePipelineState* osc_first_build() noexcept {
  try {
    auto pool = metal::new_scoped_memory_pool();
    auto& d = metal::device(mlx::core::Device::gpu);
    const auto ty = get_type_string(bfloat16);
    if (ty != "bfloat16_t" || !metal::is_nax_available()) return nullptr;
    return get_qmm_nax_kernel_wrapped(
        d, "@KEY@", "qmm_t_nax", "affine", ty,
        64, 4, true, false, 32, 64, 64, 2, 2, false);
  } catch (...) {
    return nullptr;
  }
}
} // namespace mlx::core
