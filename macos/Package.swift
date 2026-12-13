// swift-tools-version: 5.10
import PackageDescription

var coreDeps: [Target.Dependency] = []
var packageTargets: [Target] = []

#if os(Linux)
packageTargets.append(
    .systemLibrary(
        name: "CSQLite3",
        path: "Sources/CSQLite3",
        pkgConfig: "sqlite3"
    )
)
coreDeps.append("CSQLite3")
#endif

packageTargets.append(contentsOf: [
    .target(
        name: "MixedCore",
        dependencies: coreDeps,
        path: "Sources/MixedCore",
        linkerSettings: [
            .linkedLibrary("sqlite3")
        ]
    ),
    .executableTarget(
        name: "MixedBenchCLI",
        dependencies: ["MixedCore"],
        path: "Sources/MixedBenchCLI"
    ),
    .executableTarget(
        name: "MixedEngineControl",
        dependencies: ["MixedCore"],
        path: "Sources/MixedEngineControl"
    ),
    .testTarget(
        name: "MixedCoreTests",
        dependencies: ["MixedCore"],
        path: "Tests/MixedCoreTests"
    ),
])

let package = Package(
    name: "MixedInput",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "MixedCore", targets: ["MixedCore"]),
        .executable(name: "mixed-bench", targets: ["MixedBenchCLI"]),
        .executable(name: "mixed-engine-control", targets: ["MixedEngineControl"]),
    ],
    dependencies: [],
    targets: packageTargets
)
