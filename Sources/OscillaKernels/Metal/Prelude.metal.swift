// EXP-0031: shared prelude prepended once to the concatenated kernel sources (runtime compile, DESIGN.md s6).
extension KernelSource {
    static let prelude = #"""
    #include <metal_stdlib>
    #include <metal_simdgroup>
    using namespace metal;
    typedef bfloat bfloat16_t;
    """#
}
