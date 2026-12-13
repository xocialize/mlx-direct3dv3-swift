import Foundation
import MLXToolKit

/// Foreground matting for an input with no usable alpha, injected by the app (the TRELLIS.2 package's
/// `Trellis2Matting` shape): the app composes the shipped BiRefNet `matting` package through the engine, so
/// this package never constructs another one (C13). Upstream Direct3D-V3 runs BiRefNet itself.
public typealias Direct3DV3Matting = @Sendable (Image) async throws -> Matte

// MARK: - Configuration (C9)

/// Init-time configuration for the Direct3D-V3 refiner.
///
/// A registration is a LANE pinned to one tier (`tierCeiling`, default res1024): `load()` keeps DINOv3 and
/// the denoisers of every stage up to that tier resident, and `run()` refuses a higher `mode`. The weights
/// come from the engine's model store (`modelsRootDirectory`, stamped by the engine) unless the explicit
/// `weightsDir` / `dinoDir` paths are set; those never touch the network.
public struct Direct3DV3Configuration: PackageConfiguration, ModelStorable, QuantConfigured, WeightSourcing,
                                       FootprintConfigured {
    /// The compute and resident dtype. bf16 is the gated configuration (AB-R-1275); fp32 is the parity dtype.
    public var quant: Quant
    /// The tier a request without `mode` runs.
    public var defaultMode: Mode
    /// The lane's tier: its footprint is charged for this tier, and a request above it is refused. nil means
    /// `defaultMode`.
    public var tierCeiling: Mode?
    /// Upstream's `max_tokens` per stage: the coarse mesh is shrunk until its patches fit. It bounds the
    /// activation, so the footprint is declared at this ceiling.
    public var maxTokens: Int
    /// The default seed (a request's `metaData["seed"]` overrides it).
    public var seed: Int
    /// The default face budget of upstream's export_mesh (`metaData["targetFaces"]` overrides it; 0 keeps every face).
    public var targetFaces: Int

    public var modelsRootDirectory: URL?
    /// Explicit Direct3D-V3-1.1 snapshot (`shape_transformers_<res>/{config.json, model.safetensors}`).
    public var weightsDir: URL?
    /// Explicit `facebook/dinov3-vith16plus-pretrain-lvd1689m` snapshot (`model.safetensors`).
    public var dinoDir: URL?
    /// Optional matting for opaque inputs. Not Codable (decodes to nil).
    public var matting: Direct3DV3Matting?

    public init(quant: Quant = .bf16, defaultMode: Mode = ImageTo3DContract.res1024, tierCeiling: Mode? = nil,
                maxTokens: Int = 180_000, seed: Int = 2026, targetFaces: Int = 4_000_000,
                modelsRootDirectory: URL? = nil, weightsDir: URL? = nil, dinoDir: URL? = nil,
                matting: Direct3DV3Matting? = nil) {
        self.quant = quant
        self.defaultMode = defaultMode
        self.tierCeiling = tierCeiling
        self.maxTokens = maxTokens
        self.seed = seed
        self.targetFaces = targetFaces
        self.modelsRootDirectory = modelsRootDirectory
        self.weightsDir = weightsDir
        self.dinoDir = dinoDir
        self.matting = matting
    }

    /// A lane pinned to `tier`: the shape a host that schedules against one memory budget registers.
    public static func lane(_ tier: Mode, modelsRootDirectory: URL? = nil, weightsDir: URL? = nil,
                            dinoDir: URL? = nil, matting: Direct3DV3Matting? = nil) -> Direct3DV3Configuration {
        Direct3DV3Configuration(defaultMode: tier, tierCeiling: tier, modelsRootDirectory: modelsRootDirectory,
                                weightsDir: weightsDir, dinoDir: dinoDir, matting: matting)
    }

    private enum CodingKeys: String, CodingKey {
        case quant, defaultMode, tierCeiling, maxTokens, seed, targetFaces, modelsRootDirectory, weightsDir, dinoDir
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.init(quant: try c.decodeIfPresent(Quant.self, forKey: .quant) ?? .bf16,
                  defaultMode: try c.decodeIfPresent(Mode.self, forKey: .defaultMode) ?? ImageTo3DContract.res1024,
                  tierCeiling: try c.decodeIfPresent(Mode.self, forKey: .tierCeiling),
                  maxTokens: try c.decodeIfPresent(Int.self, forKey: .maxTokens) ?? 180_000,
                  seed: try c.decodeIfPresent(Int.self, forKey: .seed) ?? 2026,
                  targetFaces: try c.decodeIfPresent(Int.self, forKey: .targetFaces) ?? 4_000_000,
                  modelsRootDirectory: try c.decodeIfPresent(URL.self, forKey: .modelsRootDirectory),
                  weightsDir: try c.decodeIfPresent(URL.self, forKey: .weightsDir),
                  dinoDir: try c.decodeIfPresent(URL.self, forKey: .dinoDir))
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(quant, forKey: .quant)
        try c.encode(defaultMode, forKey: .defaultMode)
        try c.encodeIfPresent(tierCeiling, forKey: .tierCeiling)
        try c.encode(maxTokens, forKey: .maxTokens)
        try c.encode(seed, forKey: .seed)
        try c.encode(targetFaces, forKey: .targetFaces)
        try c.encodeIfPresent(modelsRootDirectory, forKey: .modelsRootDirectory)
        try c.encodeIfPresent(weightsDir, forKey: .weightsDir)
        try c.encodeIfPresent(dinoDir, forKey: .dinoDir)
    }

    /// The tier this registration is charged for.
    public var chargedTier: Direct3DV3Tier { Direct3DV3Tier(mode: tierCeiling ?? defaultMode) ?? .res1024 }

    // MARK: Weights (contract 1.24: the engine materializes the declared sources before load())

    /// Upstream's weights (MIT, public). Pinned to the snapshot the CUDA oracle and every gate used.
    public static let denoiserRepo = "wushuang98/Direct3D-V3-1.1"
    public static let denoiserRevision = "3df0baaf29128ec512e878e4d630489aec72a85d"
    /// The image conditioner (DINOv3 License; gated on the Hub: the store must hold an accepted copy, or the
    /// engine's materializer needs a token whose account accepted the licence).
    public static let dinoRepo = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    public static let dinoRevision = "c807c9eeea853df70aec4069e6f56b28ddc82acc"

    public var weightSources: [WeightSource] {
        [WeightSource(role: "denoisers", repo: Self.denoiserRepo, revision: Self.denoiserRevision,
                      matching: chargedTier.stages.flatMap { ["shape_transformers_\($0)/config.json",
                                                             "shape_transformers_\($0)/model.safetensors"] }),
         WeightSource(role: "dinov3", repo: Self.dinoRepo, revision: Self.dinoRevision,
                      matching: ["model.safetensors"])]
    }

    /// Explicit paths first (both satisfy everything), then the store.
    public func missingWeightSources(storeRoot: URL?) -> [WeightSource] {
        var missing = defaultMissingWeightSources(storeRoot: storeRoot)
        if weightsDir != nil { missing.removeAll { $0.repo == Self.denoiserRepo } }
        if dinoDir != nil { missing.removeAll { $0.repo == Self.dinoRepo } }
        return missing
    }

    /// Where the snapshots are: the explicit paths, else the store's snapshot or flat layout.
    func resolvedDirectories() throws -> (weights: URL, dino: URL) {
        let store = ModelStore(root: modelsRootDirectory)
        func find(_ repo: String, _ revision: String) -> URL? {
            store.snapshotDirectory(for: repo, revision: revision) ?? store.directory(for: repo)
        }
        guard let w = weightsDir ?? find(Self.denoiserRepo, Self.denoiserRevision) else {
            throw Direct3DV3PackageError.weightsNotFound(Self.denoiserRepo)
        }
        guard let d = dinoDir ?? find(Self.dinoRepo, Self.dinoRevision) else {
            throw Direct3DV3PackageError.weightsNotFound(Self.dinoRepo)
        }
        return (w, d)
    }

    // MARK: Footprint (per lane)

    public var residentBytesHint: UInt64? { Direct3DV3Footprint.resident(chargedTier) }
    public var peakActivationBytesHint: UInt64? { Direct3DV3Footprint.activation(chargedTier, maxTokens: maxTokens) }
}

/// The voxel-grid tiers: a tier runs every upstream stage up to its resolution (512 → 1024 → 1536).
public enum Direct3DV3Tier: Int, Sendable, CaseIterable {
    case res512 = 512, res1024 = 1024, res1536 = 1536

    public init?(mode: Mode) {
        switch mode {
        case ImageTo3DContract.res512: self = .res512
        case ImageTo3DContract.res1024: self = .res1024
        case ImageTo3DContract.res1536: self = .res1536
        default: return nil
        }
    }

    public var mode: Mode {
        switch self {
        case .res512: return ImageTo3DContract.res512
        case .res1024: return ImageTo3DContract.res1024
        case .res1536: return ImageTo3DContract.res1536
        }
    }

    /// The upstream stages this tier runs.
    public var stages: [Int] { Direct3DV3Tier.allCases.map(\.rawValue).filter { $0 <= rawValue } }
}

/// Per-lane footprints, bf16 (the gated dtype), measured through MLXServeEngine (phys_footprint, P4).
///
/// Resident: DINOv3 ViT-H+/16 (0.84 B parameters, 1.7 GB in bf16) plus one 1.52 B-parameter denoiser per stage
/// (3.0 GB each in bf16), kept resident by the lane. Measured after prepare: 4.36 / 7.41 / 10.45 GB.
///
/// Activation: the same for every tier, because each stage is capped at `maxTokens` (180,000) and the stages run
/// one after another. The peak is the denoiser's first CFG step at the cap: MLX peaked at 23.9 GB with 175,616
/// tokens (resident included), while the CPU mesh stage stayed at 1.3 GB of heap. Measured at the ceiling, phys
/// rose 25.16 GB above prepare (res512, a 40-shell guide mesh at 175,616 tokens), 25.73 GB (res1024, the same
/// guide) and 25.97 GB (res1536, the TRELLIS.2 dress at 178,750 tokens at 1536). Declared 27 GB.
///
/// After evict, MLX active and cache return to 0 and the package holds nothing, but the process can keep
/// 13-20 GB resident: libmalloc's large-allocation cache keeps the blocks the CPU mesh stage freed (not Metal;
/// AB-R-1277). A host can turn that cache off with MallocLargeCache=0 in its environment.
public enum Direct3DV3Footprint {
    static let dino: UInt64 = 1_700_000_000
    static let denoiser: UInt64 = 3_050_000_000
    static let overhead: UInt64 = 1_000_000_000
    static let ceilingActivation: UInt64 = 27_000_000_000

    public static func resident(_ tier: Direct3DV3Tier) -> UInt64 {
        dino + denoiser * UInt64(tier.stages.count) + overhead
    }

    /// Phys above resident at the `maxTokens` ceiling; tier-independent (see above). Measured at the default
    /// 180,000 tokens; a configuration that raises the cap scales it linearly (unmeasured), one that lowers it
    /// keeps the measured figure.
    public static func activation(_ tier: Direct3DV3Tier, maxTokens: Int = 180_000) -> UInt64 {
        guard maxTokens > 180_000 else { return ceilingActivation }
        return UInt64((Double(ceilingActivation) * Double(maxTokens) / 180_000).rounded(.up))
    }

    /// The manifest's footprint: the res1536 lane, so a host's largest-footprint fallback holds.
    public static var worstLane: QuantFootprint {
        QuantFootprint(quant: .bf16, residentBytes: resident(.res1536), peakActivationBytes: activation(.res1536))
    }
}

public enum Direct3DV3PackageError: Error, CustomStringConvertible, Sendable {
    case weightsNotFound(String)
    case imageDecodeFailed(String)
    case guideMeshDecodeFailed(String)

    public var description: String {
        switch self {
        case let .weightsNotFound(repo): return "Direct3D-V3 weights not found: \(repo) is not in the model store"
        case let .imageDecodeFailed(why): return "image could not be decoded: \(why)"
        case let .guideMeshDecodeFailed(why): return "guide mesh could not be read: \(why)"
        }
    }
}
