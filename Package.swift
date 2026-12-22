// swift-tools-version: 6.2
// Oscilla root package (EXP-0017 B1, ADR 0003).
//   OscillaRuntime: token ledger, reuse planner, turn ordering; pure Swift, package-internal (not a
//                   product), so `swift build --target OscillaRuntime` needs no MLX.
//   OscillaSDK:     OscillaSession actor on the public mlx-swift-lm API.
//   OscillaKernels: native Metal kernels (source compiled at runtime) and encode helpers; no MLX (EXP-0031).
//   OscillaCore:    native Qwen3 decode step on OscillaKernels: safetensors mmap, KV cache, step (EXP-0031).
//   oscilla-native: CLI over OscillaCore (token-id files in, token ids / logits out) (EXP-0031).
// Apps/BaselineBench depends on this package by path; see docs/models/swift-baseline.md for how the
// baseline and patched-variant builds substitute their local mlx-swift-lm copy.
import Foundation
import PackageDescription

// EXP-0019: OSCILLA_MLX_SWIFT_LM=<dir> builds this package (and its tests) against a local mlx-swift-lm
// tree instead of the pinned URL revision, e.g. third_party/mlx-swift-lm (0e4e170) or
// third_party/mlx-swift-lm-1ca761b. Relative paths are resolved against this package's directory.
let lmOverride = Context.environment["OSCILLA_MLX_SWIFT_LM"].flatMap { $0.isEmpty ? nil : $0 }
let lmDependency: Package.Dependency =
    lmOverride.map { .package(path: $0) }
    ?? .package(
        url: "https://github.com/ml-explore/mlx-swift-lm",
        revision: "f7184693987515412daf57f0fc2f4e2066a57524")
// A path package's identity is its directory name.
let lmPackage = lmOverride.map {
    URL(fileURLWithPath: $0, relativeTo: URL(fileURLWithPath: Context.packageDirectory + "/"))
        .standardizedFileURL.lastPathComponent.lowercased()
} ?? "mlx-swift-lm"

let package = Package(
    name: "Oscilla",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "OscillaEngine", targets: ["OscillaEngine"]),
        .library(name: "OscillaSDK", targets: ["OscillaSDK"]),
        // EXP-0031: for Apps/NativeParityMac (Mac pin check of MLX prefill + native decode).
        .library(name: "OscillaCore", targets: ["OscillaCore"]),
        .library(name: "OscillaKernels", targets: ["OscillaKernels"]),
    ],
    dependencies: [
        // Pinned revision (third_party/PINS.md). A clean checkout builds from this URL. The benchmark
        // runner overrides it with a local path (third_party/ or a patched copy): a path dependency of
        // the build root takes precedence over this one (docs/models/swift-baseline.md).
        lmDependency,
        // Same requirement as third_party/mlx-swift-lm/Package.swift:67.
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.0")),
    ],
    targets: [
        .target(name: "OscillaEngine", linkerSettings: [
            .linkedFramework("Metal"), .linkedFramework("Foundation"), .linkedFramework("Accelerate")
        ]),
        .target(
            name: "OscillaRuntime",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .target(
            name: "OscillaSDK",
            dependencies: [
                "OscillaRuntime",
                .product(name: "MLXLMCommon", package: lmPackage),
                // LLMModel's default prepare, used by the bench-only tracing wrapper (BenchSupport.swift).
                .product(name: "MLXLLM", package: lmPackage),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .target(
            name: "OscillaKernels",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .target(
            name: "OscillaCore",
            dependencies: ["OscillaKernels"],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .executableTarget(
            name: "oscilla-native",
            dependencies: ["OscillaCore"],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .testTarget(name: "OscillaEngineTests", dependencies: ["OscillaEngine"], path: "tests/OscillaEngineTests"),
        .testTarget(
            name: "OscillaKernelsTests",
            dependencies: ["OscillaKernels", "OscillaCore"],
            path: "tests/OscillaKernelsTests",
            resources: [.copy("Fixtures")],
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .testTarget(
            name: "OscillaSDKTests",
            dependencies: [
                "OscillaSDK",
                .product(name: "MLXLMCommon", package: lmPackage),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            // Stub model, processor and tokenizer: no weights and no forward pass. One test creates a
            // 3-element MLXArray and reads it back.
            path: "tests/OscillaSDKTests",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .testTarget(
            name: "OscillaRuntimeTests",
            dependencies: ["OscillaRuntime"],
            // The repo's test tree is `tests/` (lowercase, shared with tests/correctness); explicit so
            // case-sensitive file systems find it.
            path: "tests/OscillaRuntimeTests",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
    ],
    cxxLanguageStandard: .cxx17
)
