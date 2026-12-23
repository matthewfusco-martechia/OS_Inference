// Reproduce the second group's two attention cuts without model weights.
import Foundation
import MLX
MLXRandom.seed(1901)
let width = 2044
let q = MLXRandom.normal([1,40,width,128]).asType(.bfloat16)
let k = MLXRandom.normal([1,8,6*width,128]).asType(.bfloat16)
let v = MLXRandom.normal([1,8,6*width,128]).asType(.bfloat16)
eval(q,k,v)
func attention(_ r: Range<Int>) -> MLXArray {
    let hi = 5 * width + r.upperBound
    return MLXFast.scaledDotProductAttention(
        queries:q[0...,0...,r,0...], keys:k[0...,0...,..<hi,0...],
        values:v[0...,0...,..<hi,0...],scale:pow(Float(128),-0.5),mask:.causal)
}
let full = attention(0..<width)
eval(full)
for length in [4, 8, 16, 32, 128, 252, 516, 772] {
    let same = concatenated([attention(0..<length), attention(length..<width)],axis:2)
    let diff = (same .!= full).asType(.int32)
    eval(diff)
    let before = sum(diff[0...,0...,..<length,0...]).item(Int.self)
    let after = sum(diff[0...,0...,length...,0...]).item(Int.self)
    print("query split",length,"unequal BF16 values",before,after)
    if length >= 128 { precondition(before == 0 && after == 0) }
}
