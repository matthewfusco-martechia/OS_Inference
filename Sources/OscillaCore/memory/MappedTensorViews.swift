// EXP-0048 / EXP-0062: how another runtime (MLX) can see a SafeTensorsFile's tensors WITHOUT a copy: one 32-bit-word
// array over the whole page-aligned mapping, one view per tensor. This file is the MLX-free part (planning and checks);
// the MLX calls are in Apps/BaselineBench/Sources/BaselineBench/NativeMode.swift ("single weight copy" block).
//
// Why words and why these rules (pinned MLX, see experiments/EXP-0048/PLAN.md):
// - MLX wraps external memory without a copy only for a page-aligned pointer (newBuffer(bytesNoCopy:)); otherwise its
//   array constructor silently copies. So: ONE whole-file array at the mapping base, views for tensors.
// - Shape dims are int32: a byte array would cap the file at 2 GiB (Qwen3-4B 4-bit is 2.26 GB); 32-bit words cap it
//   at 8 GiB.
// - A view from words to a dtype shares storage only if the byte offset is a multiple of the dtype size, and a word
//   slice needs a 4-byte-aligned start: tensors at other offsets cannot alias. They are reported as rejected and the
//   caller keeps MLX's own copy of them (the unaligned-file fallback: correct, but that tensor is held twice).
import Foundation

public struct MappedTensorView: Sendable, Equatable {
    public let name: String
    /// safetensors dtype string ("U32", "BF16", ...).
    public let dtype: String
    public let shape: [Int]
    public let elementBytes: Int
    public let elementCount: Int
    /// First word of the tensor in the whole-file word array and the number of words that cover it (the last word may
    /// extend past the tensor when its byte count is not a multiple of 4; the caller then trims in elements).
    public let wordStart: Int
    public let wordCount: Int
    public let fileOffset: Int
    public let byteCount: Int
}

public enum MappedTensorViewError: Error, CustomStringConvertible, Equatable {
    case lengthNotWordMultiple(Int)
    case tooManyWords(Int)
    public var description: String {
        switch self {
        case .lengthNotWordMultiple(let n): "mapping length \(n) is not a multiple of 4"
        case .tooManyWords(let n): "mapping of \(n) words exceeds the int32 shape limit \(Int32.max) (file > 8 GiB)"
        }
    }
}

public struct MappedTensorViewPlan: Sendable {
    /// Number of 32-bit words of the whole-file array (= mapping length / 4).
    public let wholeWords: Int
    public let views: [String: MappedTensorView]
    /// Tensors that cannot be a no-copy view, with the reason.
    public let rejected: [String: String]

    public static func elementBytes(_ dtype: String) -> Int? {
        switch dtype {
        case "U8", "I8", "BOOL": 1
        case "U16", "I16", "F16", "BF16": 2
        case "U32", "I32", "F32": 4
        case "U64", "I64", "F64": 8
        default: nil
        }
    }

    public init(tensors: [String: TensorInfo], mappingLength: Int) throws {
        guard mappingLength % 4 == 0 else { throw MappedTensorViewError.lengthNotWordMultiple(mappingLength) }
        let words = mappingLength / 4
        guard words <= Int(Int32.max) else { throw MappedTensorViewError.tooManyWords(words) }
        wholeWords = words
        var v: [String: MappedTensorView] = [:], r: [String: String] = [:]
        for (name, t) in tensors {
            guard let eb = Self.elementBytes(t.dtype) else { r[name] = "dtype \(t.dtype) not supported"; continue }
            let n = t.shape.reduce(1, *)
            guard t.shape.allSatisfy({ $0 >= 0 }), n * eb == t.byteCount else {
                r[name] = "byte count \(t.byteCount) != \(n) x \(eb)"
                continue
            }
            guard t.fileOffset >= 0, t.byteCount <= mappingLength - t.fileOffset else {
                r[name] = "extent [\(t.fileOffset), +\(t.byteCount)) outside the mapping"
                continue
            }
            guard t.fileOffset % 4 == 0, t.fileOffset % eb == 0 else {
                r[name] = "file offset \(t.fileOffset) not aligned to max(4, \(eb))"
                continue
            }
            guard n > 0 else { r[name] = "empty tensor"; continue }
            v[name] = MappedTensorView(
                name: name, dtype: t.dtype, shape: t.shape, elementBytes: eb, elementCount: n,
                wordStart: t.fileOffset / 4, wordCount: (t.byteCount + 3) / 4, fileOffset: t.fileOffset,
                byteCount: t.byteCount)
        }
        views = v
        rejected = r
    }

    /// Bytes of the tensors that can alias.
    public var viewBytes: Int { views.values.reduce(0) { $0 + $1.byteCount } }

    /// Histogram of the largest power-of-two alignment (capped at 4096) of the aliasable tensors' file offsets.
    public var offsetAlignmentHistogram: [Int: Int] {
        var h: [Int: Int] = [:]
        for t in views.values {
            var a = 1
            while a < 4096 && t.fileOffset % (a * 2) == 0 { a *= 2 }
            h[a, default: 0] += 1
        }
        return h
    }
}
