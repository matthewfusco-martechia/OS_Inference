#include "OscillaEngine.h"

#if defined(__APPLE__) && defined(__aarch64__)
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif

size_t osc_projection_columns(size_t tokens, size_t output, size_t input) {
#if defined(__APPLE__) && defined(__aarch64__)
    // These splits were measured on the 10-core GPU M4. The long reduction in
    // down_proj needs a smaller CPU share than gate_proj and up_proj.
    if (tokens < 1024 || tokens > 2048) return 0;
    if (input == 5120 && output == 17408) return 5376;
    if (input == 17408 && output == 5120) return 1408;
    if (input == 5120 && output == 5120) return 1536;
#endif
    return 0;
}

bool osc_project_columns(size_t tokens, size_t output, size_t input,
                         OscBuffer activations, OscBuffer weights, OscBuffer result) {
#if defined(__APPLE__) && defined(__aarch64__)
    const size_t columns = osc_projection_columns(tokens, output, input);
    if (!columns) return false;
    // All three sizes are bounded by the shape check above.
    auto valid = [](OscBuffer b, size_t count) {
        return b.data && reinterpret_cast<uintptr_t>(b.data) % alignof(float) == 0
            && b.bytes == count * sizeof(float);
    };
    if (!valid(activations, tokens * input) || !valid(weights, columns * input)
        || !valid(result, tokens * columns)) return false;
    auto overlaps = [](OscBuffer a, OscBuffer b) {
        auto x = reinterpret_cast<uintptr_t>(a.data), y = reinterpret_cast<uintptr_t>(b.data);
        return x <= y ? y - x < a.bytes : x - y < b.bytes;
    };
    if (overlaps(result, activations) || overlaps(result, weights) || overlaps(activations, weights))
        return false;
    // Partition output columns only. Never combine partial inner products.
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(tokens), int(columns), int(input),
                1.0f, static_cast<const float *>(activations.data), int(input),
                static_cast<const float *>(weights.data), int(input), 0.0f,
                static_cast<float *>(result.data), int(columns));
    return true;
#else
    return false;
#endif
}
