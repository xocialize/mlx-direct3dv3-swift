// swift-tools-version: 6.2
// mlx-direct3dv3-swift: Swift/MLX port of Direct3D-V3 (DreamTech / NJU, MIT), the latent-free sparse SDF voxel
// refiner: picture + aligned coarse mesh -> detailed mesh. WIP for AB-T-0756 P2. The file layout under
// Sources/Direct3DV3 mirrors upstream's `direct3d/` package (models/, schedulers/, utils/) so the two diff 1:1.

import PackageDescription

let package = Package(
    name: "Direct3DV3",
    platforms: [.macOS(.v26)],
    products: [
        .library(name: "Direct3DV3", targets: ["Direct3DV3"]),
        .executable(name: "d3d-gate", targets: ["d3d-gate"]),
    ],
    dependencies: [
        // The fleet's mlx-swift fork (AB-D-0208), the URL mlx-trellis2-swift and mlx-engine-swift declare, so this
        // package can later share a graph with them (P4) without an identity clash.
        .package(url: "https://github.com/xocialize/mlx-swift", from: "0.32.4"),
    ],
    targets: [
        .target(
            name: "Direct3DV3",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/Direct3DV3",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .executableTarget(
            name: "d3d-gate",
            dependencies: [
                "Direct3DV3",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Sources/d3d-gate",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
