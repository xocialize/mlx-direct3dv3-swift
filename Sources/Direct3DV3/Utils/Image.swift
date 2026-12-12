// Port of upstream direct3d/utils/image.py (prepare_image) and the resize + normalise at the top of
// DINOv3FeatureExtractor.forward (models/image_encoder.py). Both resizes are reproduced exactly:
//   - prepare_image: torchvision Resize((1536, 1536)) on a PIL RGB image = Pillow's BILINEAR ImagingResample on
//     8-bit data (support scaled by the downscale factor, 22-bit fixed-point coefficients, horizontal pass first,
//     8-bit intermediate);
//   - the encoder: F.interpolate(mode="bicubic", align_corners=False, antialias=True) in fp32 (Keys a = -0.5, the
//     same separable antialias filter), then ImageNet mean / std.
// Background removal (upstream BiRefNet) is not ported: the pipeline takes an RGBA cutout, as upstream does with
// background_removed=True.

import Foundation
import ImageIO
import MLX

public struct RGBAImage {
    public var width: Int
    public var height: Int
    public var pixels: [UInt8]           // row-major RGBA, straight (not premultiplied) alpha
    public init(width: Int, height: Int, pixels: [UInt8]) { self.width = width; self.height = height; self.pixels = pixels }
}

public enum ImageError: Error, CustomStringConvertible {
    case unreadable(String), unsupported(String)
    public var description: String {
        switch self {
        case let .unreadable(p): return "cannot decode image \(p)"
        case let .unsupported(s): return "unsupported image layout: \(s)"
        }
    }
}

/// Decodes an 8-bit PNG (gray, gray + alpha, RGB or RGBA) to straight RGBA bytes without colour management.
public func loadRGBA(_ url: URL) throws -> RGBAImage {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { throw ImageError.unreadable(url.path) }
    return try decodeRGBA(src, label: url.path)
}

/// `loadRGBA` from encoded bytes (PNG or JPEG).
public func loadRGBA(data: Data) throws -> RGBAImage {
    guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { throw ImageError.unreadable("image bytes") }
    return try decodeRGBA(src, label: "image bytes")
}

private func decodeRGBA(_ src: CGImageSource, label: String) throws -> RGBAImage {
    guard let img = CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCache: false] as CFDictionary),
          let data = img.dataProvider?.data
    else { throw ImageError.unreadable(label) }
    let w = img.width, h = img.height, bpr = img.bytesPerRow
    guard img.bitsPerComponent == 8 else { throw ImageError.unsupported("\(img.bitsPerComponent) bits per component") }
    let channels = img.bitsPerPixel / 8
    let alpha = img.alphaInfo
    if alpha == .premultipliedLast || alpha == .premultipliedFirst {
        throw ImageError.unsupported("premultiplied alpha")
    }
    let alphaFirst = alpha == .first || alpha == .noneSkipFirst
    let hasAlpha = alpha == .last || alpha == .first
    let bytes = CFDataGetBytePtr(data)!
    var out = [UInt8](repeating: 255, count: w * h * 4)
    for y in 0 ..< h {
        for x in 0 ..< w {
            let p = y * bpr + x * channels, o = (y * w + x) * 4
            switch channels {
            case 1: out[o] = bytes[p]; out[o + 1] = bytes[p]; out[o + 2] = bytes[p]
            case 2: out[o] = bytes[p]; out[o + 1] = bytes[p]; out[o + 2] = bytes[p]; out[o + 3] = bytes[p + 1]
            case 3: out[o] = bytes[p]; out[o + 1] = bytes[p + 1]; out[o + 2] = bytes[p + 2]
            case 4:
                let c = alphaFirst ? p + 1 : p
                out[o] = bytes[c]; out[o + 1] = bytes[c + 1]; out[o + 2] = bytes[c + 2]
                if hasAlpha { out[o + 3] = bytes[alphaFirst ? p : p + 3] }
            default: throw ImageError.unsupported("\(channels) channels")
            }
        }
    }
    return RGBAImage(width: w, height: h, pixels: out)
}

// MARK: - Pillow ImagingResample (8-bit)

private let PRECISION_BITS = 32 - 8 - 2

/// Pillow precompute_coeffs: per output pixel, the first source index and its normalised weights.
private func pillowCoeffs(inSize: Int, outSize: Int, support filterSupport: Double,
                          filter: (Double) -> Double) -> (bounds: [(Int, Int)], weights: [[Double]]) {
    let scale = Double(inSize) / Double(outSize)
    let filterscale = max(scale, 1.0)
    let support = filterSupport * filterscale
    let ss = 1.0 / filterscale
    var bounds: [(Int, Int)] = [], weights: [[Double]] = []
    for xx in 0 ..< outSize {
        let center = (Double(xx) + 0.5) * scale
        var xmin = Int(center - support + 0.5)          // C truncation
        if xmin < 0 { xmin = 0 }
        var xmax = Int(center + support + 0.5)
        if xmax > inSize { xmax = inSize }
        xmax -= xmin
        var k = [Double](repeating: 0, count: xmax)
        var ww = 0.0
        for x in 0 ..< xmax {
            let w = filter((Double(x + xmin) - center + 0.5) * ss)
            k[x] = w; ww += w
        }
        if ww != 0 { for x in 0 ..< xmax { k[x] /= ww } }
        bounds.append((xmin, xmax)); weights.append(k)
    }
    return (bounds, weights)
}

private func fixedPoint(_ k: [Double]) -> [Int32] {
    k.map { v in Int32(v < 0 ? (-0.5 + v * Double(1 << PRECISION_BITS)) : (0.5 + v * Double(1 << PRECISION_BITS))) }
}

@inline(__always) private func clip8(_ v: Int64) -> UInt8 {
    if v >= Int64(1) << (PRECISION_BITS + 8) { return 255 }
    if v <= 0 { return 0 }
    return UInt8(truncatingIfNeeded: v >> PRECISION_BITS)
}

/// Pillow Image.resize(size, Image.BILINEAR) for a 3-channel 8-bit image (interleaved RGB).
func pillowResizeBilinearRGB(_ src: [UInt8], width: Int, height: Int, outWidth: Int, outHeight: Int) -> [UInt8] {
    if width == outWidth && height == outHeight { return src }
    let bilinear: (Double) -> Double = { x in let a = abs(x); return a < 1 ? 1 - a : 0 }
    var cur = src, cw = width
    if outWidth != width {
        let (b, w) = pillowCoeffs(inSize: width, outSize: outWidth, support: 1, filter: bilinear)
        let kk = w.map(fixedPoint)
        var tmp = [UInt8](repeating: 0, count: outWidth * height * 3)
        DispatchQueue.concurrentPerform(iterations: height) { y in
            for xx in 0 ..< outWidth {
                let (xmin, n) = b[xx]
                for c in 0 ..< 3 {
                    var ss = Int64(1) << (PRECISION_BITS - 1)
                    for x in 0 ..< n { ss += Int64(cur[(y * width + xmin + x) * 3 + c]) * Int64(kk[xx][x]) }
                    tmp[(y * outWidth + xx) * 3 + c] = clip8(ss)
                }
            }
        }
        cur = tmp; cw = outWidth
    }
    if outHeight != height {
        let (b, w) = pillowCoeffs(inSize: height, outSize: outHeight, support: 1, filter: bilinear)
        let kk = w.map(fixedPoint)
        var out = [UInt8](repeating: 0, count: cw * outHeight * 3)
        let input = cur
        DispatchQueue.concurrentPerform(iterations: outHeight) { yy in
            let (ymin, n) = b[yy]
            for x in 0 ..< cw {
                for c in 0 ..< 3 {
                    var ss = Int64(1) << (PRECISION_BITS - 1)
                    for y in 0 ..< n { ss += Int64(input[((ymin + y) * cw + x) * 3 + c]) * Int64(kk[yy][y]) }
                    out[(yy * cw + x) * 3 + c] = clip8(ss)
                }
            }
        }
        cur = out
    }
    return cur
}

/// Upstream prepare_image: crop to the alpha box (if at least 0.1% is foreground), composite on grey 127, flip to
/// BGR, pad square with 255, resize to 1536 (Pillow bilinear), ToTensor. Returns [1, 3, 1536, 1536] fp32 in [0, 1].
public func prepareImage(_ image: RGBAImage) -> MLXArray {
    var x0 = 0, y0 = 0, x1 = image.width - 1, y1 = image.height - 1
    var fg = 0, minX = Int.max, minY = Int.max, maxX = -1, maxY = -1
    for y in 0 ..< image.height {
        for x in 0 ..< image.width where image.pixels[(y * image.width + x) * 4 + 3] > 0 {
            fg += 1; minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
        }
    }
    if Double(fg) / Double(image.width * image.height) >= 0.001 { x0 = minX; x1 = maxX; y0 = minY; y1 = maxY }
    let w = x1 - x0 + 1, h = y1 - y0 + 1
    let side = max(w, h)
    let left = (side - w) / 2, top = (side - h) / 2
    var padded = [UInt8](repeating: 255, count: side * side * 3)
    for y in 0 ..< h {
        for x in 0 ..< w {
            let p = ((y + y0) * image.width + (x + x0)) * 4
            let alpha = Double(image.pixels[p + 3]) / 255.0
            let o = ((y + top) * side + (x + left)) * 3
            for c in 0 ..< 3 {
                // numpy: (127 * (1 - alpha) + rgb * alpha).astype(uint8), in float64; then channels reversed.
                let v = 127 * (1 - alpha) + Double(image.pixels[p + c]) * alpha
                padded[o + (2 - c)] = UInt8(v)
            }
        }
    }
    let resized = pillowResizeBilinearRGB(padded, width: side, height: side, outWidth: 1536, outHeight: 1536)
    let hwc = MLXArray(resized, [1536, 1536, 3]).asType(.float32) / 255
    return hwc.transposed(2, 0, 1).expandedDimensions(axis: 0)
}

// MARK: - torch antialiased bicubic

private func aaWeights(inSize: Int, outSize: Int) -> [(Int, [Float])] {
    let scale = Float(inSize) / Float(outSize)
    let support: Float = scale >= 1 ? 2 * scale : 2
    let invscale: Float = scale >= 1 ? 1 / scale : 1
    func cubic(_ x: Float) -> Float {
        let a: Float = -0.5, t = abs(x)
        if t < 1 { return ((a + 2) * t - (a + 3)) * t * t + 1 }
        if t < 2 { return (((t - 5) * t + 8) * t - 4) * a }
        return 0
    }
    return (0 ..< outSize).map { i in
        let center = scale * (Float(i) + 0.5)
        let xmin = max(Int(center - support + 0.5), 0)
        let xsize = min(Int(center + support + 0.5), inSize) - xmin
        var w = (0 ..< xsize).map { j in cubic((Float(j + xmin) - center + 0.5) * invscale) }
        let total = w.reduce(0, +)
        if total != 0 { w = w.map { $0 / total } }
        return (xmin, w)
    }
}

/// F.interpolate(image, size, mode="bicubic", align_corners=False, antialias=True) then ImageNet normalisation.
/// image: [1, 3, H, W] fp32. Returns [1, 3, size, size].
public func encoderInput(_ image: MLXArray, size: Int) -> MLXArray {
    let h = image.dim(2), w = image.dim(3)
    var x = image
    if h != size || w != size {
        func matrix(_ inSize: Int) -> MLXArray {
            var m = [Float](repeating: 0, count: size * inSize)
            for (i, (xmin, wts)) in aaWeights(inSize: inSize, outSize: size).enumerated() {
                for (j, v) in wts.enumerated() { m[i * inSize + xmin + j] = v }
            }
            return MLXArray(m, [size, inSize])
        }
        let wy = matrix(h), wx = matrix(w)
        x = matmul(matmul(wy, image[0]), wx.transposed()).expandedDimensions(axis: 0)   // [1, 3, size, size]
    }
    let mean = MLXArray([0.485, 0.456, 0.406] as [Float]).reshaped([1, 3, 1, 1])
    let std = MLXArray([0.229, 0.224, 0.225] as [Float]).reshaped([1, 3, 1, 1])
    return (x - mean) / std
}
