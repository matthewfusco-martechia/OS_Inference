import Foundation
import XCTest
import OscillaEngine

final class CheckpointTests: XCTestCase {
    private func rejected(_ expected: String, index: String? = nil, tensor: String? = nil,
                          configOverride: [String: Any] = [:]) throws {
        let fm = FileManager.default
        let folder = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: folder) }
        var config: [String: Any] = [
            "model_type": "qwen3", "hidden_act": "silu", "quantization": ["bits": 4, "group_size": 64],
            "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 40,
            "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 151936, "max_position_embeddings": 40960, "rms_norm_eps": 1e-6,
            "rope_theta": 1000000, "tie_word_embeddings": false,
        ]
        config.merge(configOverride, uniquingKeysWith: { _, new in new })
        try JSONSerialization.data(withJSONObject: config).write(to: folder.appendingPathComponent("config.json"))
        if let index {
            try Data(index.utf8).write(to: folder.appendingPathComponent("model.safetensors.index.json"))
        }
        if let tensor {
            var size = UInt64(tensor.utf8.count).littleEndian
            var data = withUnsafeBytes(of: &size) { Data($0) }
            data.append(Data(tensor.utf8))
            data.append(Data(count: 8))
            try data.write(to: folder.appendingPathComponent("model.safetensors"))
        }
        let handle = osc_open(folder.path, "")
        defer { if let handle { osc_close(handle) } }
        XCTAssertNil(handle)
        XCTAssertTrue(String(cString: osc_error()).contains(expected), String(cString: osc_error()))
    }

    func testRejectsUnsupportedHeadLayoutBeforeGPU() throws {
        try rejected("dimensions", configOverride: ["num_attention_heads": 39])
    }

    func testRejectsUnexpectedArchitecture() throws {
        try rejected("dense Qwen3", configOverride: ["model_type": "qwen3_moe"])
    }

    func testRejectsParentPathInIndex() throws {
        try rejected("filename", index: #"{"weight_map":{"t":"../outside.safetensors"}}"#)
    }

    func testRejectsTensorThatExtendsPastMapping() throws {
        try rejected("integer", tensor: #"{"t":{"dtype":"U32","shape":[2,2],"data_offsets":[0,16]}}"#)
    }

    func testRejectsTruncatedShape() throws {
        try rejected("shape", tensor: #"{"t":{"dtype":"U32","shape":[2,2],"data_offsets":[0,8]}}"#)
    }

    func testRejectsUnalignedShard() throws {
        var h = #"{"t":{"dtype":"U32","shape":[2],"data_offsets":[0,8]}}"#
        if h.utf8.count % 4 == 0 { h.append(" ") }
        try rejected("alignment", tensor: h)
    }
}
