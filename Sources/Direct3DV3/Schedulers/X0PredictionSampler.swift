// Port of upstream direct3d/schedulers/x0_prediction_sampler.py (sample_x0).
// Upstream draws fresh noise every step from one torch generator, which MLX cannot reproduce, so the noise source is
// injectable: `NoiseSource.golden` replays the oracle's dumped draws ([steps + 1, N, p^3], index 0 = the initial
// latents), `NoiseSource.seeded` uses MLX's own RNG. Upstream computes the unconditional pass at every step and
// discards it outside cfg_interval (scale 1.0 -> output = x_cond exactly); `skipUnusedUncond` skips that wasted pass.

import Foundation
import MLX
import MLXRandom

public enum NoiseSource {
    case golden(MLXArray)               // [steps + 1, N, D], any float dtype
    case seeded(UInt64)
}

public struct SamplerOptions {
    public var steps: Int
    public var guidanceScale: Float
    public var cfgInterval: (Float, Float)
    public var clampRange: (Float, Float)
    public var skipUnusedUncond = true
    public init(_ s: StageConfig.Sampling) {
        steps = s.steps
        guidanceScale = s.guidance_scale
        cfgInterval = (s.cfg_interval[0], s.cfg_interval[1])
        clampRange = (s.clamp_range[0], s.clamp_range[1])
    }
}

/// Per-step callback: (step index, x_t, x_cond, x_uncond or nil, output). For the gate's step comparisons.
public typealias SamplingStepTap = (Int, MLXArray, MLXArray, MLXArray?, MLXArray) -> Void

public func sampleX0(
    model: SparseDiT, latentsIndex: MLXArray, cond: MLXArray, noise: NoiseSource, options: SamplerOptions,
    onStep: SamplingStepTap? = nil, isCancelled: (() -> Bool)? = nil, progress: ((Int, Int) -> Void)? = nil
) throws -> MLXArray {
    let n = latentsIndex.dim(0)
    let d = model.config.patch_size * model.config.patch_size * model.config.patch_size * model.outChannels
    var key: MLXArray?
    func draw(_ i: Int) -> MLXArray {
        switch noise {
        case let .golden(all): return all[i].asType(.float32)
        case let .seeded(seed):
            if key == nil { key = MLXRandom.key(seed) }
            let parts = MLXRandom.split(key: key!)
            key = parts.0
            return MLXRandom.normal([n, d], key: parts.1)
        }
    }
    var latents = draw(0)
    let uncond: MLXArray? = options.guidanceScale > 1 ? MLX.zeros(like: cond) : nil
    let windows = SparseDiT.partitions(index: latentsIndex, config: model.config)
    let steps = options.steps
    for i in 0 ..< steps {
        if isCancelled?() == true { throw CancellationError() }   // one check per step (engine CAN cadence)
        let t = Float(i) / Float(steps)                    // torch.linspace(0, 1, steps + 1)
        let tNext = Float(i + 1) / Float(steps)
        let timestep = MLXArray([t])
        let xCond = model(latents, index: latentsIndex, t: timestep, cond: cond, windows: windows)
        eval(xCond)
        var xUncond: MLXArray?
        var output = xCond
        if let uncond {
            let (low, high) = options.cfgInterval
            let inInterval = t < high && (low == 0 || t > low)
            if inInterval || !options.skipUnusedUncond {
                let xu = model(latents, index: latentsIndex, t: timestep, cond: uncond, windows: windows)
                eval(xu)
                xUncond = xu
                let scale: Float = inInterval ? options.guidanceScale : 1.0
                output = xu + scale * (xCond - xu)
            }
        }
        output = clip(output, min: options.clampRange.0, max: options.clampRange.1)
        onStep?(i, latents, xCond, xUncond, output)
        let nz = draw(i + 1)
        latents = output * tNext + (1 - tNext) * nz
        eval(latents)
        progress?(i + 1, steps)
    }
    return latents
}
