// d3d-engine-gate — the engine lane for Direct3DV3Package (AB-T-0756 P4).
//
//   swift run -c release d3d-engine-gate
//       Offline conformance: C0–C13 static, the guide-mesh declaration and the engine's refusals (contract 1.71.0),
//       MAT-1..5, CAN-1..3. No MLX kernels, no weights. Exits nonzero on any failure.
//
//   d3d-engine-gate e2e --image <png> --guide <glb> [--guide-frame yUpFront] [--mode res1024] [--seed N]
//                       [--models-root <dir>] [--weights-dir <dir>] [--dino-dir <dir>] [--target-faces N]
//                       [--out <glb>] [--compare <glb>] [--json <path>] [--max-gb 40]
//       Engine-driven run: register (licence gate) → prepare (timed) → run (timed) → write the GLB → evict,
//       sampling phys_footprint every 200 ms (the admission basis). --compare checks the mesh against another
//       GLB (e.g. the direct d3d-gate run with the same seed: the wrapper must not change the result).

import Foundation
import MLXToolKit
import MLXServeCore
import MLXServeConformance
import Direct3DV3
import Direct3DV3Kit
import MLX
import Darwin

/// Where process memory sits: MLX active / cached / peak, and the malloc heap (in use, free but kept).
func memBreakdown() -> String {
    let m = mstats()
    return String(format: "MLX active %.2f GB, cache %.2f GB, peak %.2f GB | malloc in use %.2f GB, free-kept %.2f GB",
                  Double(MLX.Memory.activeMemory) / 1e9, Double(MLX.Memory.cacheMemory) / 1e9, Double(MLX.Memory.peakMemory) / 1e9,
                  Double(m.bytes_used) / 1e9, Double(m.bytes_free) / 1e9)
}

var failures = 0
func check(_ name: String, _ passed: Bool, _ note: String = "") {
    print("\(passed ? "✅" : "❌") \(name)\(note.isEmpty ? "" : " — \(note)")")
    if !passed { failures += 1 }
}
func section(_ s: String) { print("\n=== \(s) ===") }
func gb(_ bytes: UInt64) -> String { String(format: "%.2f GB", Double(bytes) / 1e9) }

let args = Array(CommandLine.arguments.dropFirst())
func arg(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

// MARK: - Offline conformance

func offline() async {
    let manifest = Direct3DV3Package.manifest
    section("C0–C13 static conformance")
    check("C0 contract version", manifest.contractVersion == ContractVersion.current,
          "declares \(manifest.contractVersion), engine current \(ContractVersion.current)")
    check("C1 capability surface", manifest.capabilities == [.imageTo3D], "\(manifest.surfaces.map(\.name))")
    if let surf = manifest.surfaces.first {
        check("C2/C11 descriptor well-formed",
              surf.capability == .imageTo3D && !surf.summary.isEmpty
                && surf.parameters.contains { $0.name == "image" && $0.required }
                && Set(surf.supportedModes) == [ImageTo3DContract.res512, ImageTo3DContract.res1024, ImageTo3DContract.res1536],
              "\(surf.parameters.map(\.name)), modes=\(surf.supportedModes.map(\.rawValue))")
        check("C11 guide-mesh declaration on the surface", surf.imageTo3DControls == Direct3DV3Package.controls)
    } else {
        check("C2/C11 descriptor well-formed", false, "no surface")
    }
    let gate = LicensePolicy.permissiveOnly.evaluate(manifest.license)
    check("C7 weight license (permissiveOnly)", gate.isAdmitted, "weight=\(manifest.license.weightLicense) → \(gate)")
    check("C8 port-code license", LicensePolicy.permissiveOnly.admits(manifest.license.portCodeLicense),
          "portCode=\(manifest.license.portCodeLicense)")
    let reqs = manifest.requirements
    let fp = reqs.footprints.first
    check("C10 footprint split declared", (fp?.residentBytes ?? 0) > 0 && (fp?.peakActivationBytes ?? 0) > 0,
          fp.map { "resident \(gb($0.residentBytes)) + activation \(gb($0.peakActivationBytes))" } ?? "none")
    check("C10 backend / chip / OS", reqs.requiredBackends.contains(.metalGPU) && reqs.chipFloor != nil
          && reqs.os.minMacOS != nil)
    check("C6 specialty", manifest.specialties.contains { $0.specialty == Specialty(rawValue: "3d-generation") })
    check("provenance", manifest.provenance.tier == 3 && manifest.provenance.sourceRepo == Direct3DV3Configuration.denoiserRepo,
          "\(manifest.provenance.sourceRepo) @ \(manifest.provenance.revision ?? "nil") tier \(manifest.provenance.tier)")
    check("C13 registration (IoC)", Direct3DV3Package.registration.manifest.capabilities == [.imageTo3D])

    section("Lanes")
    for tier in Direct3DV3Tier.allCases {
        let c = Direct3DV3Configuration.lane(tier.mode)
        print("  \(tier.mode.rawValue): resident \(gb(c.residentBytesHint ?? 0)) + activation "
              + "\(gb(c.peakActivationBytesHint ?? 0)); sources \(c.weightSources.map { "\($0.role):\($0.matching ?? [])" })")
    }
    check("the res1536 lane is the manifest's footprint",
          fp?.residentBytes == Direct3DV3Configuration.lane(ImageTo3DContract.res1536).residentBytesHint
          && fp?.peakActivationBytes == Direct3DV3Configuration.lane(ImageTo3DContract.res1536).peakActivationBytesHint)
    check("a res512 lane fetches only the 512 denoiser",
          Direct3DV3Configuration.lane(ImageTo3DContract.res512).weightSources[0].matching
            == ["shape_transformers_512/config.json", "shape_transformers_512/model.safetensors"])

    section("Guide-mesh declaration and refusals (contract 1.71.0)")
    let controls = Direct3DV3Package.controls
    check("declaration coherent", controls.declarationProblems.isEmpty, "\(controls.declarationProblems)")
    let image = Image(format: .png, data: Data([0x89]))
    let glb = Mesh(format: .glb, data: Data([0x67, 0x6C, 0x54, 0x46]))
    func refusal(_ r: ImageTo3DRequest) -> String? { ImageTo3DControls.refusal(for: r, declared: controls) }
    let none = refusal(ImageTo3DRequest(image: image))
    check("refused: no guide mesh (required)", none != nil, none ?? "")
    let front = refusal(ImageTo3DRequest(image: image, guideMesh: ImageTo3DGuideMesh(mesh: glb, frame: .front)))
    check("refused: a guide mesh in .front", front != nil, front ?? "")
    let cams = refusal(ImageTo3DRequest(image: image, cameras: [ImageTo3DCamera(fovXDegrees: 30)],
                                        guideMesh: ImageTo3DGuideMesh(mesh: glb, frame: .yUpFront)))
    check("refused: cameras", cams != nil, cams ?? "")
    check("admitted: guide mesh in .yUpFront",
          refusal(ImageTo3DRequest(image: image, guideMesh: ImageTo3DGuideMesh(mesh: glb, frame: .yUpFront))) == nil)
    check("admitted: guide mesh in .yUpFront, frame .yUpFront asked",
          refusal(ImageTo3DRequest(image: image, frame: .yUpFront,
                                   guideMesh: ImageTo3DGuideMesh(mesh: glb, frame: .yUpFront))) == nil)

    // The engine refuses before admission: an unloadable configuration (no store, no paths) proves the
    // package never loads, because a load would throw weightsNotFound instead of the refusal.
    let engine = MLXServeEngine()
    do {
        let id = try await engine.register(Direct3DV3Package.registration,
                                           configuration: Direct3DV3Configuration.lane(ImageTo3DContract.res1024),
                                           id: PackageID(Direct3DV3Package.suggestedID))
        do {
            _ = try await engine.run(ImageTo3DRequest(image: image), package: id)
            check("engine refuses a request without a guide mesh", false, "it ran")
        } catch PackageError.unsupportedRequestFeature(let why) {
            check("engine refuses a request without a guide mesh, before load", true, why)
        } catch {
            check("engine refuses a request without a guide mesh, before load", false, "\(error)")
        }
        do {
            _ = try await engine.run(ImageTo3DRequest(image: image,
                                                      guideMesh: ImageTo3DGuideMesh(mesh: glb, frame: .front)), package: id)
            check("engine refuses a .front guide mesh", false, "it ran")
        } catch PackageError.unsupportedRequestFeature(let why) {
            check("engine refuses a .front guide mesh, before load", true, why)
        } catch {
            check("engine refuses a .front guide mesh, before load", false, "\(error)")
        }
    } catch {
        check("engine registration", false, "\(error)")
    }

    section("Guide-mesh bytes are caller input: malformed GLB throws, never traps")
    do {
        // A small valid GLB: two triangles. Every truncation and a byte flip at every offset must throw or load,
        // never trap (a trap here kills the gate, which is the failure).
        let good = glbData(TriangleMesh(vertices: [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0], faces: [0, 1, 2, 1, 3, 2]))
        check("the valid GLB loads", (try? loadCoarse(data: good))?.faceCount == 2)
        var truncThrew = 0
        for cut in 0 ..< good.count where (try? loadCoarse(data: good.prefix(cut))) == nil { truncThrew += 1 }
        check("every truncation throws", truncThrew == good.count, "\(truncThrew)/\(good.count)")
        var flipped = 0
        for o in 0 ..< good.count {
            var d = good; d[o] ^= 0xFF
            _ = try? loadCoarse(data: d); flipped += 1
        }
        check("a byte flip at every offset returns or throws", flipped == good.count, "\(flipped) variants")
        // Hand-made hostile JSON: index past the vertices, accessor past the binary, a node cycle, a bad chunk length.
        func glb(json: String, bin: [UInt8]) -> Data {
            var j = Array(json.utf8); while j.count % 4 != 0 { j.append(0x20) }
            var b = bin; while b.count % 4 != 0 { b.append(0) }
            func le(_ v: Int) -> [UInt8] { [UInt8(v & 255), UInt8(v >> 8 & 255), UInt8(v >> 16 & 255), UInt8(v >> 24 & 255)] }
            return Data([0x67, 0x6C, 0x54, 0x46] + le(2) + le(12 + 8 + j.count + 8 + b.count)
                        + le(j.count) + le(0x4E4F_534A) + j + le(b.count) + le(0x004E_4942) + b)
        }
        let tri: [UInt8] = [Float](arrayLiteral: 0, 0, 0, 1, 0, 0, 0, 1, 0).withUnsafeBytes { Array($0) }
        let idx9: [UInt8] = [UInt32](arrayLiteral: 0, 1, 9).withUnsafeBytes { Array($0) }
        let base = #""bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12}],"#
        let hostile: [(String, Data)] = [
            ("index past the vertex count", glb(json: "{" + base + #""accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},{"bufferView":1,"componentType":5125,"count":3,"type":"SCALAR"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}]}"#, bin: tri + idx9)),
            ("accessor past the binary chunk", glb(json: "{" + base + #""accessors":[{"bufferView":0,"componentType":5126,"count":300,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#, bin: tri)),
            ("node cycle", glb(json: "{" + base + #""accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"nodes":[{"mesh":0,"children":[1]},{"children":[0]}],"scenes":[{"nodes":[0]}]}"#, bin: tri)),
            ("accessor index out of range", glb(json: "{" + base + #""accessors":[],"meshes":[{"primitives":[{"attributes":{"POSITION":7}}]}]}"#, bin: tri)),
            ("wrong-typed count", glb(json: "{" + base + #""accessors":[{"bufferView":0,"componentType":5126,"count":"3","type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#, bin: tri)),
        ]
        for (name, d) in hostile {
            var why = "loaded"
            do { _ = try loadCoarse(data: d) } catch { why = "\(error)" }
            check("refuses: \(name)", why != "loaded", why)
        }
        var badLen = good; badLen[12] = 0xFF; badLen[13] = 0xFF; badLen[14] = 0xFF
        check("refuses a chunk length past the file", (try? loadCoarse(data: badLen)) == nil)
    }

    section("MAT-1..5 (MaterializationConformance, offline)")
    do {
        let root = FileManager.default.temporaryDirectory.appending(path: "d3d-mat-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let w = root.appending(path: "weights"), d = root.appending(path: "dino")
        for s in [512, 1024, 1536] {
            let dir = w.appending(path: "shape_transformers_\(s)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            for f in ["config.json", "model.safetensors"] {
                FileManager.default.createFile(atPath: dir.appending(path: f).path, contents: Data("probe".utf8))
            }
        }
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: d.appending(path: "model.safetensors").path, contents: Data("probe".utf8))
        let report = MaterializationConformance.check(
            freshConfiguration: Direct3DV3Configuration.lane(ImageTo3DContract.res1024),
            satisfiedConfiguration: Direct3DV3Configuration.lane(ImageTo3DContract.res1024, weightsDir: w, dinoDir: d))
        print(report.summary)
        check("MAT gate (MAT-1..5)", report.passed)
        let half = Direct3DV3Configuration.lane(ImageTo3DContract.res1024, weightsDir: w)
        check("denoisers alone leave DINOv3 missing",
              half.missingWeightSources(storeRoot: nil).map(\.repo) == [Direct3DV3Configuration.dinoRepo])
    } catch {
        check("MAT gate (MAT-1..5)", false, "\(error)")
    }

    section("CAN-1..3 (CancellationConformance, offline)")
    let package = await Direct3DV3Package(configuration: Direct3DV3Configuration())
    let can = await CancellationConformance.checkRun(package: package, request: ImageTo3DRequest(image: image))
    print(can.summary)
    check("CAN-1/2 pre-cancelled run()", can.passed)
    check("CAN-3 long-run implied", CancellationConformance.longRunImplied(by: manifest))
    let cadence = CancellationConformance.checkCadence(
        manifest: manifest,
        posture: .cadence([
            // The x0 sampler polls Task.isCancelled before every step of every stage. The pipeline also checks
            // at each stage seam, after the SDF and before the mesh reduction; those are not a per-unit cadence,
            // so they are not declared.
            .init(phase: .denoise, unit: .step),
        ]))
    print(cadence.summary)
    check("CAN-3 checkpoint cadence", cadence.passed)
}

// MARK: - Engine-driven e2e

func physFootprint() -> UInt64 { HostMemory.physFootprint() ?? 0 }
final class PeakSampler: @unchecked Sendable {
    private let lock = NSLock()
    private var peak: UInt64 = 0
    private let timer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "phys"))
    init() {
        timer.schedule(deadline: .now(), repeating: .milliseconds(200))
        timer.setEventHandler { [weak self] in self?.sample() }
        timer.resume()
    }
    func sample() { let p = physFootprint(); lock.lock(); peak = max(peak, p); lock.unlock() }
    func reset() { lock.lock(); peak = physFootprint(); lock.unlock() }
    var value: UInt64 { lock.lock(); defer { lock.unlock() }; return peak }
}

func e2e() async throws {
    guard let imagePath = arg("--image"), let guidePath = arg("--guide") else {
        print("usage: d3d-engine-gate e2e --image <png> --guide <glb> …"); exit(2)
    }
    let mode = Mode(rawValue: arg("--mode") ?? "res1024")
    let frame = ImageTo3DFrame(rawValue: arg("--guide-frame") ?? "yUpFront")
    // Shared Mac (AB-L-0342): refuse to start without headroom, and stop the process past the MLX cap.
    let capGB = Double(arg("--max-gb") ?? "40")!
    D3DMemory.guardProcess(capGB: capGB, label: "d3d-engine-gate")
    let sampler = PeakSampler()
    var record: [String: Any] = ["mode": mode.rawValue, "image": imagePath, "guide": guidePath]

    print("================ Direct3D-V3 refine · ENGINE-DRIVEN e2e ================")
    print("Built with DINOv3.")
    let engine = MLXServeEngine()
    if let root = arg("--models-root") { await engine.useModelStore(ModelStore(root: URL(fileURLWithPath: root))) }
    print("[engine] budget \(gb(await engine.memory.budgetBytes)) | available \(gb(await engine.memory.availableBytes)) | phys \(gb(physFootprint()))")
    record["phys_start_bytes"] = physFootprint()

    var config = Direct3DV3Configuration.lane(mode)
    config.weightsDir = arg("--weights-dir").map { URL(fileURLWithPath: $0) }
    config.dinoDir = arg("--dino-dir").map { URL(fileURLWithPath: $0) }
    let id = try await engine.register(Direct3DV3Package.registration, configuration: config,
                                       id: PackageID(Direct3DV3Package.suggestedID))
    print("[engine] registered \(id.rawValue): declared resident \(gb(config.residentBytesHint ?? 0)) + activation \(gb(config.peakActivationBytesHint ?? 0))")

    sampler.reset()
    let tLoad = Date()
    _ = try await engine.prepare(.imageTo3D, package: id)
    let loadS = -tLoad.timeIntervalSinceNow
    let afterLoad = physFootprint()
    print(String(format: "[engine] prepare OK in %.1f s | charged %@ | phys after prepare %@ | peak %@", loadS,
                 gb(await engine.memory.residents[.imageTo3D] ?? 0), gb(afterLoad), gb(sampler.value)))
    record["prepare_s"] = loadS; record["phys_after_prepare_bytes"] = afterLoad; record["phys_peak_prepare_bytes"] = sampler.value

    var meta: MetaData = [:]
    if let s = arg("--seed").flatMap(Int.init) { meta["seed"] = .int(s) }
    if let f = arg("--target-faces").flatMap(Int.init) { meta["targetFaces"] = .int(f) }
    let request = ImageTo3DRequest(
        image: Image(format: .png, data: try Data(contentsOf: URL(fileURLWithPath: imagePath))),
        mode: mode, frame: .yUpFront,
        guideMesh: ImageTo3DGuideMesh(mesh: Mesh(format: .glb, data: try Data(contentsOf: URL(fileURLWithPath: guidePath))),
                                      frame: frame),
        metaData: meta)
    sampler.reset()
    let tRun = Date()
    let response = try await engine.run(request, package: id)
    let runS = -tRun.timeIntervalSinceNow
    sampler.sample()
    guard let r = response as? ImageTo3DResponse else { fatalError("unexpected response \(type(of: response))") }
    print(String(format: "[engine] run OK in %.1f s | phys peak during run %@ (= %@ above prepare) | frame %@ | %d vertices, %d faces, %.1f MB",
                 runS, gb(sampler.value), gb(sampler.value > afterLoad ? sampler.value - afterLoad : 0),
                 r.frame?.rawValue ?? "nil", r.mesh.vertexCount ?? -1, r.mesh.faceCount ?? -1, Double(r.mesh.data.count) / 1e6))
    record["run_s"] = runS; record["phys_peak_run_bytes"] = sampler.value
    record["faces"] = r.mesh.faceCount ?? -1; record["vertices"] = r.mesh.vertexCount ?? -1
    record["frame"] = r.frame?.rawValue ?? "nil"
    print("[mem] after run: \(memBreakdown())"); record["mem_after_run"] = memBreakdown()
    if let out = arg("--out") { try r.mesh.data.write(to: URL(fileURLWithPath: out)); print("[engine] wrote \(out)") }

    if let other = arg("--compare") {
        let a = try loadCoarse(data: r.mesh.data), b = try loadCoarse(URL(fileURLWithPath: other))
        let identical = a.vertices == b.vertices && a.faces == b.faces
        let m = meshAgreement(a, b, tau: 0.002)
        print(String(format: "[compare] vs %@: identical=%@  F(τ 0.002)=%.4f  chamfer=%.5f", other, identical ? "yes" : "no", m.fscore, m.chamfer))
        record["compare_identical"] = identical; record["compare_f_0002"] = m.fscore
    }

    await engine.evict(.imageTo3D, package: id)
    print("[engine] evicted; charged now \(gb(await engine.memory.residentBytes)) | phys \(gb(physFootprint()))")
    record["phys_after_evict_bytes"] = physFootprint()
    print("[mem] after evict: \(memBreakdown())"); record["mem_after_evict"] = memBreakdown()
    if let j = arg("--json") {
        try JSONSerialization.data(withJSONObject: record, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: j))
    }
}

// MARK: - main

if args.first == "e2e" {
    do { try await e2e() } catch { print("❌ e2e failed: \(error)"); exit(1) }
} else {
    await offline()
    print("\n\(failures == 0 ? "✅ all checks pass" : "❌ \(failures) check(s) failed")")
    exit(failures == 0 ? 0 : 1)
}
