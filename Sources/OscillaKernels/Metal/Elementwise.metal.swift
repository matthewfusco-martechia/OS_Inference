// EXP-0031 kernel family: elementwise bf16 ops of the decode step: residual add and SwiGLU.
//
// add: T + T -> T, as MLX's binary Add on bf16.
// swiglu: mlx-lm's `swiglu(gate, x) = silu(gate) * x` (mlx_lm/models/activations.py, mx.compile'd), with
// silu(g) = g * sigmoid(g) and sigmoid written exactly as MLX's unary Sigmoid functor
// (mlx/backend/metal/kernels/unary_ops.h, MIT, Copyright Apple Inc.): y = 1 / (1 + precise::exp(|x|)), x < 0 ? y :
// 1 - y, every intermediate typed T (the compiled kernel keeps each op's result in the array dtype), with
// MLX's bfloat math overloads (kernels/bf16_math.h: compute in float, cast to bfloat).
extension KernelSource {
    static let elementwise = #"""
    template <typename T>
    [[kernel]] void add(
        const device T* a [[buffer(0)]],
        const device T* b [[buffer(1)]],
        device T* out [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
      out[i] = a[i] + b[i];
    }

    template <typename T>
    inline T oscilla_sigmoid(T x) {
      // Metal has no bfloat overloads of abs/exp; MLX's bf16_math.h supplies them as "compute in float, cast to
      // T", which is what these explicit casts do.
      T ax = static_cast<T>(metal::abs(static_cast<float>(x)));
      T e = static_cast<T>(metal::precise::exp(static_cast<float>(ax)));
      auto y = 1 / (1 + e);
      return (x < 0) ? y : 1 - y;
    }

    template <typename T>
    [[kernel]] void swiglu(
        const device T* gate [[buffer(0)]],
        const device T* up [[buffer(1)]],
        device T* out [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
      T g = gate[i];
      T s = oscilla_sigmoid<T>(g);
      T silu = g * s;
      out[i] = silu * up[i];
    }

    template [[host_name("add_bf16")]] [[kernel]] void add<bfloat16_t>(
        const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, uint);
    template [[host_name("swiglu_bf16")]] [[kernel]] void swiglu<bfloat16_t>(
        const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, uint);
    """#
}
