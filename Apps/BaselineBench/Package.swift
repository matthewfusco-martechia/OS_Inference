// swift-tools-version: 6.2
// BaselineBench: measures the pinned mlx-swift-lm baseline (third_party/mlx-swift-lm @ 1ca761b7).
import Foundation
import PackageDescription

// The Oscilla root package (OscillaSDK, EXP-0017 B1). Normally ../.. ; when this manifest is a copy in
// the patched-variant scratch dir (scripts/build_swift_patched.sh puts it under
// Apps/BaselineBench/.build/<scratch>/BaselineBench), point back at the repo root. See
// docs/models/swift-baseline.md ("Oscilla root package").
let oscillaRoot: String = {
    let dir = Context.packageDirectory
    if let r = dir.range(of: "/Apps/BaselineBench/.build/") { return String(dir[..<r.lowerBound]) }
    return "../.."
}()
// SwiftPM names a path package after its directory, so a git worktree (e.g. oscilla-os-interference-repin)
// has a different package identity than the main checkout.
let oscillaPackage: String = {
    let abs = oscillaRoot.hasPrefix("/") ? oscillaRoot : Context.packageDirectory + "/" + oscillaRoot
    return URL(fileURLWithPath: abs).standardizedFileURL.lastPathComponent.lowercased()
}()

let package = Package(
    name: "BaselineBench",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "OscillaSessionKit", targets: ["OscillaSessionKit"]),
        .executable(name: "oscilla", targets: ["oscilla"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", revision: "f7184693987515412daf57f0fc2f4e2066a57524"),
        .package(path: oscillaRoot),
        // Same requirement as third_party/mlx-swift-lm/Package.swift:67; exact SHA is in Package.resolved.
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.0")),
        // T-0008 --api generate: real tokenizer. Requirement from third_party/mlx-swift-lm
        // README.md:73 (IntegrationTesting pbxproj uses upToNextMajor 1.3.0). Pin exact SHA in
        // Package.resolved after the first resolve.
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        .target(name: "OscillaSessionKit", dependencies: [
            .product(name: "OscillaEngine", package: oscillaPackage),
            .product(name: "OscillaKernels", package: oscillaPackage),
            .product(name: "MLXLLM", package: "mlx-swift-lm"),
            .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            .product(name: "Tokenizers", package: "swift-transformers"),
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXNN", package: "mlx-swift"),
        ]),
        .executableTarget(name: "oscilla", dependencies: [
            "OscillaSessionKit", .product(name: "OscillaCore", package: oscillaPackage),
        ]),
        .executableTarget(
            name: "BaselineBench",
            dependencies: [
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "BenchmarkHelpers", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "OscillaSDK", package: oscillaPackage),
                // EXP-0031 --api native
                .product(name: "OscillaCore", package: oscillaPackage),
                .product(name: "OscillaKernels", package: oscillaPackage),
            ]
        )
    ]
)
