import Foundation
import Metal

/// Compile the runtime Metal library and optionally exercise the model loader.
/// This is a small integration check. No tokenizer, MLX or XCTest is required.
@main
struct NativeSmoke {
    struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    static func main() throws {
        let context = try MetalContext()
        for name in MetalContext.kernelNames {
            _ = context.pipeline(name)
        }
        print("PASS Metal pipelines", MetalContext.kernelNames.count, context.device.name)

        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        if let unexpected = osc_open(missing.path, KernelSource.all) {
            osc_close(unexpected)
            throw Failure("Opened a nonexistent model")
        }
        guard !String(cString: osc_error()).isEmpty else { throw Failure("Missing loader diagnostic") }
        print("PASS C++ error propagation")

        guard let directory = ProcessInfo.processInfo.environment["OSCILLA_MODEL_DIR"],
              !directory.isEmpty else {
            print("NOT RUN checkpoint load (set OSCILLA_MODEL_DIR)")
            return
        }
        guard let model = osc_open(directory, KernelSource.all) else {
            throw Failure(String(cString: osc_error()))
        }
        defer { osc_close(model) }
        let config = osc_config(model)
        let files = osc_shard_count(model)
        let tensors = osc_tensor_count(model)
        guard config.layers > 0, config.context > 0, files > 0, tensors > 0 else {
            throw Failure("Empty checkpoint")
        }
        for i in 0..<files {
            let shard = osc_shard(model, i)
            guard shard.data != nil, shard.bytes > 0 else { throw Failure("Unmapped shard") }
        }
        print("PASS checkpoint", config.layers, "layers", config.context, "context",
              files, "shards", tensors, "tensors")
    }
}
