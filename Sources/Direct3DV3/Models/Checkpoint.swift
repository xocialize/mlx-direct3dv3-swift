// Port of upstream direct3d/models/checkpoint.py (load_denoiser) plus the stage config.json reader from pipeline.py.
// Loads a stage's model.safetensors (fp32 as released) strictly: every module parameter must be present and every
// checkpoint key used. Two renames map torch nn.Sequential indices onto named Swift modules:
//   *.adaLN_modulation.1.*  -> *.adaLN_modulation.*   (index 0 is the parameterless SiLU)
//   t_embedder.mlp.0.* / .2.* -> t_embedder.mlp_0.* / mlp_2.*

import Foundation
import MLX
import MLXNN

public struct StageConfig: Codable, Sendable {
    public struct Sampling: Codable, Sendable {
        public var clamp_range: [Float]
        public var steps: Int
        public var guidance_scale: Float
        public var cfg_interval: [Float]
    }
    public var resolution: Int
    public var mc_threshold: Float
    public var image_size: Int
    public var denoiser: SparseDiTConfig
    public var sampling: Sampling
}

public enum CheckpointError: Error, CustomStringConvertible {
    case mismatch(missing: [String], unused: [String])
    public var description: String {
        switch self {
        case let .mismatch(missing, unused):
            return "checkpoint does not match SparseDiT: missing \(missing.prefix(8)), unused \(unused.prefix(8))"
        }
    }
}

public func sanitizeDenoiserKey(_ key: String) -> String {
    var k = key.replacingOccurrences(of: ".adaLN_modulation.1.", with: ".adaLN_modulation.")
    k = k.replacingOccurrences(of: "t_embedder.mlp.0.", with: "t_embedder.mlp_0.")
    k = k.replacingOccurrences(of: "t_embedder.mlp.2.", with: "t_embedder.mlp_2.")
    return k
}

/// Reads `<stageDir>/config.json` and `<stageDir>/model.safetensors`; returns the config and the loaded model in `dtype`.
public func loadDenoiser(stageDir: URL, dtype: DType = .float32) throws -> (StageConfig, SparseDiT) {
    let config = try JSONDecoder().decode(StageConfig.self, from: Data(contentsOf: stageDir.appending(path: "config.json")))
    if let cam = config.denoiser.cam_channels, cam != 0 {
        // A training-era checkpoint may carry the camera head; it is not ported, so refuse it instead of trapping.
        throw CheckpointError.mismatch(missing: [], unused: ["cam_channels = \(cam): the camera head is not ported"])
    }
    let model = SparseDiT(config.denoiser)
    let raw = try loadArrays(url: stageDir.appending(path: "model.safetensors"))
    var weights: [String: MLXArray] = [:]
    for (k, v) in raw { weights[sanitizeDenoiserKey(k)] = v.asType(dtype) }
    let expected = Set(model.parameters().flattened().map(\.0))
    let given = Set(weights.keys)
    if expected != given {
        throw CheckpointError.mismatch(missing: expected.subtracting(given).sorted(),
                                       unused: given.subtracting(expected).sorted())
    }
    model.update(parameters: ModuleParameters.unflattened(weights))
    eval(model.parameters())
    return (config, model)
}
