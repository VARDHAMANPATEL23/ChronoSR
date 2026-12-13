import AVFoundation
import CoreMedia
import CoreVideo
import Dispatch
import Foundation
import VideoToolbox

private final class ErrorBox: @unchecked Sendable {
    var error: Error?
}

private struct CLIOptions {
    var inputPath: String = ""
    var outputPath: String? = nil
    var outFPS: Int = 60
    var srcFPS: Int = 30
    var bitrateMbps: Double = 18.0
    var highQuality: Bool = true
    var pixFmtMode: String = "auto" // auto | 420v | bgra
    var startSec: Double = 0.0
    var limitSec: Double? = nil
    var stepOverride: Int? = nil
}

private func fourCC(_ t: OSType) -> String {
    let bytes: [UInt8] = [
        UInt8((t >> 24) & 0xff),
        UInt8((t >> 16) & 0xff),
        UInt8((t >> 8) & 0xff),
        UInt8(t & 0xff),
    ]
    return String(bytes: bytes, encoding: .ascii) ?? String(format: "0x%08x", t)
}

private func printUsageAndExit(_ code: Int32 = 2) -> Never {
    let msg = """
    mac_vt - Native macOS VideoToolbox (Neural Engine + GPU) Frame Interpolation CLI

    Usage:
      mac_vt -i <input.mp4> [-o <output.mp4>] [options]

    Options:
      -i FILE             Input video file
      -o FILE             Output video file (default: <input>_vt60.mp4)
      --fps N             Target output framerate (default: 60)
      --src-fps N         Expected true unique FPS in capture; 0 = keep every frame (default: 30)
      --step N            Override decimation step manually (e.g. 2 keeps every 2nd frame)
      --bitrate-mbps N    Target H.264 VideoToolbox bitrate in Mbps (default: 18)
      --pixfmt MODE       auto | 420v | bgra (default: auto)
      --quality           Use .quality prioritization (default)
      --fast              Use .normal prioritization
      --start SECS        Start time offset in seconds (default: 0)
      --limit SECS        Duration limit in seconds (for testing)
    """
    FileHandle.standardError.write(Data(msg.utf8))
    exit(code)
}

private func parseArgs() -> CLIOptions {
    var opts = CLIOptions()
    let args = Array(CommandLine.arguments.dropFirst())
    var i = 0
    func nextVal(_ flag: String) -> String {
        guard i + 1 < args.count else {
            FileHandle.standardError.write(Data("Missing value for \(flag)\n".utf8))
            printUsageAndExit(2)
        }
        i += 1
        return args[i]
    }
    while i < args.count {
        switch args[i] {
        case "-h", "--help":
            printUsageAndExit(0)
        case "-i":
            opts.inputPath = nextVal("-i")
        case "-o":
            opts.outputPath = nextVal("-o")
        case "--fps":
            opts.outFPS = max(1, Int(nextVal("--fps")) ?? 60)
        case "--src-fps":
            opts.srcFPS = max(0, Int(nextVal("--src-fps")) ?? 30)
        case "--step":
            opts.stepOverride = max(1, Int(nextVal("--step")) ?? 1)
        case "--bitrate-mbps":
            opts.bitrateMbps = max(1.0, Double(nextVal("--bitrate-mbps")) ?? 18.0)
        case "--pixfmt":
            opts.pixFmtMode = nextVal("--pixfmt").lowercased()
        case "--quality":
            opts.highQuality = true
        case "--fast":
            opts.highQuality = false
        case "--start":
            opts.startSec = max(0.0, Double(nextVal("--start")) ?? 0.0)
        case "--limit":
            opts.limitSec = max(0.1, Double(nextVal("--limit")) ?? 0.1)
        default:
            FileHandle.standardError.write(Data("Unknown argument: \(args[i])\n".utf8))
            printUsageAndExit(2)
        }
        i += 1
    }
    if opts.inputPath.isEmpty {
        printUsageAndExit(2)
    }
    return opts
}

private func fmtHMS(_ sec: Double) -> String {
    let s = max(0, Int(sec.rounded(.down)))
    return String(format: "%d:%02d:%02d", s / 3600, (s % 3600) / 60, s % 60)
}

private final class PixelTransferPool {
    private var pool: CVPixelBufferPool?
    private var session: VTPixelTransferSession?

    init(attributes: [String: Any]) throws {
        var transfer: VTPixelTransferSession?
        let tStatus = VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &transfer)
        guard tStatus == noErr, let s = transfer else {
            throw NSError(domain: "mac_vt", code: Int(tStatus), userInfo: [NSLocalizedDescriptionKey: "Failed to create VTPixelTransferSession (\(tStatus))"])
        }
        session = s

        let poolAttrs: [CFString: Any] = [kCVPixelBufferPoolMinimumBufferCountKey: 4]
        var createdPool: CVPixelBufferPool?
        let pStatus = CVPixelBufferPoolCreate(kCFAllocatorDefault, poolAttrs as NSDictionary, attributes as NSDictionary, &createdPool)
        guard pStatus == kCVReturnSuccess, let p = createdPool else {
            throw NSError(domain: "mac_vt", code: Int(pStatus), userInfo: [NSLocalizedDescriptionKey: "Failed to create CVPixelBufferPool (\(pStatus))"])
        }
        pool = p
    }

    deinit {
        if let s = session {
            VTPixelTransferSessionInvalidate(s)
        }
    }

    func convert(_ src: CVPixelBuffer, propagateFrom attachSrc: CVPixelBuffer? = nil) throws -> CVPixelBuffer {
        guard let pool = pool, let session = session else {
            throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "PixelTransferPool uninitialized"])
        }
        var outBuf: CVPixelBuffer?
        let cStatus = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outBuf)
        guard cStatus == kCVReturnSuccess, let dst = outBuf else {
            throw NSError(domain: "mac_vt", code: Int(cStatus), userInfo: [NSLocalizedDescriptionKey: "CVPixelBufferPoolCreatePixelBuffer failed (\(cStatus))"])
        }
        if let srcAttach = attachSrc {
            CVBufferPropagateAttachments(srcAttach, dst)
        }
        let xStatus = VTPixelTransferSessionTransferImage(session, from: src, to: dst)
        guard xStatus == noErr else {
            throw NSError(domain: "mac_vt", code: Int(xStatus), userInfo: [NSLocalizedDescriptionKey: "VTPixelTransferSessionTransferImage failed (\(xStatus))"])
        }
        return dst
    }
}

private func extractPixelFormats(from attrs: [String: Any]) -> [OSType] {
    guard let val = attrs[kCVPixelBufferPixelFormatTypeKey as String] else { return [] }
    if let num = val as? NSNumber {
        return [OSType(num.uint32Value)]
    }
    if let arr = val as? [NSNumber] {
        return arr.map { OSType($0.uint32Value) }
    }
    return []
}

@available(macOS 15.4, *)
private func runPipeline(
    inputURL: URL,
    outputURL: URL,
    asset: AVURLAsset,
    videoTrack: AVAssetTrack,
    audioTrack: AVAssetTrack?,
    audioFormatHint: CMFormatDescription?,
    width: Int,
    height: Int,
    preferredTransform: CGAffineTransform,
    nominalFPS: Double,
    totalDuration: Double,
    opts: CLIOptions
) throws {
    guard VTFrameRateConversionConfiguration.isSupported else {
        throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "VTFrameRateConversionConfiguration is not supported on this Mac/macOS."])
    }

    let prio: VTFrameRateConversionConfiguration.QualityPrioritization = opts.highQuality ? .quality : .normal
    guard let frcConfig = VTFrameRateConversionConfiguration(
        frameWidth: width,
        frameHeight: height,
        usePrecomputedFlow: false,
        qualityPrioritization: prio,
        revision: VTFrameRateConversionConfiguration.defaultRevision
    ) else {
        throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to create VTFrameRateConversionConfiguration for \(width)x\(height)."])
    }

    let step: Int = {
        if let override = opts.stepOverride { return override }
        if opts.srcFPS > 0 && nominalFPS > Double(opts.srcFPS) * 1.4 {
            return max(1, Int((nominalFPS / Double(opts.srcFPS)).rounded()))
        }
        return 1
    }()
    let baseFPSDouble = nominalFPS / Double(step)
    let baseFPSInt = max(1, Int(baseFPSDouble.rounded()))
    let ratio = max(1, Int((Double(opts.outFPS) / Double(baseFPSInt)).rounded()))
    let actualOutFPS = baseFPSInt * ratio
    let subFrames = max(0, ratio - 1)
    let phases: [Float] = subFrames > 0 ? (1..<ratio).map { Float($0) / Float(ratio) } : []

    let clipDuration = min(opts.limitSec ?? totalDuration, max(0.0, totalDuration - opts.startSec))
    let expectedBaseFrames = max(1, Int((clipDuration * Double(baseFPSInt)).rounded()))

    let srcAttrs = frcConfig.sourcePixelBufferAttributes as [String: Any]
    let dstAttrs = frcConfig.destinationPixelBufferAttributes as [String: Any]
    let supportedFmts = frcConfig.supportedPixelFormats
    let srcAttrFmts = extractPixelFormats(from: srcAttrs)
    let dstAttrFmts = extractPixelFormats(from: dstAttrs)

    let allowedProcFmts: [OSType] = !srcAttrFmts.isEmpty ? srcAttrFmts : supportedFmts
    let chosenReaderPixFmt: OSType = {
        switch opts.pixFmtMode {
        case "bgra":
            return kCVPixelFormatType_32BGRA
        case "420v":
            return kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        default:
            if allowedProcFmts.contains(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) {
                return kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            }
            if allowedProcFmts.contains(kCVPixelFormatType_32BGRA) {
                return kCVPixelFormatType_32BGRA
            }
            return allowedProcFmts.first ?? kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        }
    }()

    print(
        String(
            format: "Apple VTFrameProcessor (ANE+GPU) | %dx%d | in=%.2ffps step=%d -> base=%dfps -> out=%dfps | dur=%@ | mode=%@ | bitrate=%.1fMbps",
            width, height, nominalFPS, step, baseFPSInt, actualOutFPS,
            fmtHMS(clipDuration), opts.highQuality ? "quality" : "fast", opts.bitrateMbps
        )
    )
    print(
        "Formats | supported=\(supportedFmts.map(fourCC)) srcAttr=\(srcAttrFmts.map(fourCC)) dstAttr=\(dstAttrFmts.map(fourCC)) reader=\(fourCC(chosenReaderPixFmt))"
    )
    fflush(stdout)

    let processor = VTFrameProcessor()
    try processor.startSession(configuration: frcConfig)
    defer { processor.endSession() }

    var destPool: CVPixelBufferPool?
    let destPoolMeta: [CFString: Any] = [kCVPixelBufferPoolMinimumBufferCountKey: max(4, subFrames + 2)]
    let destStatus = CVPixelBufferPoolCreate(
        kCFAllocatorDefault,
        destPoolMeta as NSDictionary,
        dstAttrs as NSDictionary,
        &destPool
    )
    guard destStatus == kCVReturnSuccess, let dstPool = destPool else {
        throw NSError(domain: "mac_vt", code: Int(destStatus), userInfo: [NSLocalizedDescriptionKey: "Failed to create destination CVPixelBufferPool (\(destStatus))"])
    }

    // Writer normalizer: keep every buffer fed to AVAssetWriter in clean 420v NV12 with bt709 attachments
    let writerPixFmt: OSType = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
    let writerPoolAttrs: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: NSNumber(value: writerPixFmt),
        kCVPixelBufferWidthKey as String: width,
        kCVPixelBufferHeightKey as String: height,
        kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
    ]
    let writerNormPool = try PixelTransferPool(attributes: writerPoolAttrs)

    let reader = try AVAssetReader(asset: asset)
    let startCM = CMTime(seconds: opts.startSec, preferredTimescale: 60000)
    if opts.startSec > 0 || opts.limitSec != nil {
        let durCM = CMTime(seconds: clipDuration, preferredTimescale: 60000)
        reader.timeRange = CMTimeRange(start: startCM, duration: durCM)
    }

    let readerVideoSettings: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: NSNumber(value: chosenReaderPixFmt),
        kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
    ]
    let videoOut = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: readerVideoSettings)
    videoOut.alwaysCopiesSampleData = false
    guard reader.canAdd(videoOut) else {
        throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cannot add AVAssetReader video output"])
    }
    reader.add(videoOut)

    var audioOut: AVAssetReaderTrackOutput? = nil
    if let aTrack = audioTrack {
        let aOut = AVAssetReaderTrackOutput(track: aTrack, outputSettings: nil)
        aOut.alwaysCopiesSampleData = false
        if reader.canAdd(aOut) {
            reader.add(aOut)
            audioOut = aOut
        }
    }

    if FileManager.default.fileExists(atPath: outputURL.path) {
        try FileManager.default.removeItem(at: outputURL)
    }
    let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
    let videoSettings: [String: Any] = [
        AVVideoCodecKey: AVVideoCodecType.h264,
        AVVideoWidthKey: width,
        AVVideoHeightKey: height,
        AVVideoColorPropertiesKey: [
            AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
        ],
        AVVideoCompressionPropertiesKey: [
            AVVideoAverageBitRateKey: Int(opts.bitrateMbps * 1_000_000.0),
            AVVideoMaxKeyFrameIntervalKey: actualOutFPS * 2,
            AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        ],
    ]
    let videoIn = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
    videoIn.expectsMediaDataInRealTime = false
    videoIn.transform = preferredTransform
    guard writer.canAdd(videoIn) else {
        throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "Cannot add AVAssetWriter video input"])
    }
    writer.add(videoIn)

    let adaptor = AVAssetWriterInputPixelBufferAdaptor(
        assetWriterInput: videoIn,
        sourcePixelBufferAttributes: writerPoolAttrs
    )

    var audioIn: AVAssetWriterInput? = nil
    if audioOut != nil {
        let aIn = AVAssetWriterInput(mediaType: .audio, outputSettings: nil, sourceFormatHint: audioFormatHint)
        aIn.expectsMediaDataInRealTime = false
        if writer.canAdd(aIn) {
            writer.add(aIn)
            audioIn = aIn
        } else {
            print("WARNING: writer.canAdd(audioIn) returned false; audio omitted.")
            audioOut = nil
        }
    }

    guard reader.startReading() else {
        throw reader.error ?? NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "AVAssetReader failed to start"])
    }
    guard writer.startWriting() else {
        throw writer.error ?? NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "AVAssetWriter failed to start"])
    }
    writer.startSession(atSourceTime: startCM)

    var srcTransferFallback: PixelTransferPool? = nil
    func ensureCompatibleFrame(_ rawBuf: CVPixelBuffer, pts: CMTime) throws -> (CVPixelBuffer, VTFrameProcessorFrame) {
        if let helper = srcTransferFallback {
            let copied = try helper.convert(rawBuf, propagateFrom: rawBuf)
            guard let f = VTFrameProcessorFrame(buffer: copied, presentationTimeStamp: pts) else {
                throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "VTFrameProcessorFrame failed even after transfer pool copy"])
            }
            return (copied, f)
        }
        let rawFmt = CVPixelBufferGetPixelFormatType(rawBuf)
        let formatAllowed = allowedProcFmts.isEmpty || allowedProcFmts.contains(rawFmt)
        if formatAllowed, let f = VTFrameProcessorFrame(buffer: rawBuf, presentationTimeStamp: pts) {
            return (rawBuf, f)
        }
        // Build source pool matching VTFrameRateConversionConfiguration's required attributes
        var poolAttrs = srcAttrs
        if poolAttrs[kCVPixelBufferWidthKey as String] == nil { poolAttrs[kCVPixelBufferWidthKey as String] = width }
        if poolAttrs[kCVPixelBufferHeightKey as String] == nil { poolAttrs[kCVPixelBufferHeightKey as String] = height }
        let helper = try PixelTransferPool(attributes: poolAttrs)
        srcTransferFallback = helper
        let copied = try helper.convert(rawBuf, propagateFrom: rawBuf)
        guard let f = VTFrameProcessorFrame(buffer: copied, presentationTimeStamp: pts) else {
            throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "VTFrameProcessorFrame failed on converted buffer"])
        }
        return (copied, f)
    }

    var rawIdx = 0
    func nextKeptVideoSample() -> (CMSampleBuffer, CVPixelBuffer)? {
        while let sample = videoOut.copyNextSampleBuffer() {
            let idx = rawIdx
            rawIdx += 1
            if idx % step == 0, let buf = CMSampleBufferGetImageBuffer(sample) {
                return (sample, buf)
            }
        }
        return nil
    }

    var pendingAudio: CMSampleBuffer? = nil
    var audioWritten: Int64 = 0
    func pumpAudio(upTo targetPTS: CMTime?) {
        guard let aOut = audioOut, let aIn = audioIn else { return }
        while aIn.isReadyForMoreMediaData {
            if pendingAudio == nil {
                pendingAudio = aOut.copyNextSampleBuffer()
            }
            guard let aSample = pendingAudio else {
                break
            }
            if let limit = targetPTS {
                let pts = CMSampleBufferGetPresentationTimeStamp(aSample)
                if CMTimeCompare(pts, limit) > 0 {
                    break
                }
            }
            if aIn.append(aSample) {
                audioWritten += 1
            } else if writer.status == .failed {
                break
            }
            pendingAudio = nil
        }
    }

    func normalizeForWriter(_ buf: CVPixelBuffer, attachFrom src: CVPixelBuffer) throws -> CVPixelBuffer {
        if CVPixelBufferGetPixelFormatType(buf) == writerPixFmt {
            CVBufferPropagateAttachments(src, buf)
            return buf
        }
        return try writerNormPool.convert(buf, propagateFrom: src)
    }

    func appendVideoBuffer(_ buf: CVPixelBuffer, attachFrom src: CVPixelBuffer, at pts: CMTime) throws {
        let readyBuf = try normalizeForWriter(buf, attachFrom: src)
        while !videoIn.isReadyForMoreMediaData {
            if writer.status == .failed {
                throw writer.error ?? NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "AVAssetWriter failed while writing video"])
            }
            Thread.sleep(forTimeInterval: 0.001)
        }
        guard adaptor.append(readyBuf, withPresentationTime: pts) else {
            throw writer.error ?? NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "PixelBufferAdaptor.append failed at \(CMTimeGetSeconds(pts))s"])
        }
    }

    let tStart = CFAbsoluteTimeGetCurrent()
    var lastLog = tStart
    var basePairIdx: Int64 = 0
    var outFrameIdx: Int64 = 0
    var loggedActualBuffers = false

    guard var cur = nextKeptVideoSample() else {
        throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "Input video produced 0 frames"])
    }

    while let nxt = nextKeptVideoSample() {
        let curOutPTS = CMTimeAdd(startCM, CMTime(value: outFrameIdx, timescale: CMTimeScale(actualOutFPS)))
        try appendVideoBuffer(cur.1, attachFrom: cur.1, at: curOutPTS)
        outFrameIdx += 1

        if subFrames > 0 {
            let srcPTS = CMTimeAdd(startCM, CMTime(value: basePairIdx * Int64(ratio), timescale: CMTimeScale(actualOutFPS)))
            let nxtPTS = CMTimeAdd(startCM, CMTime(value: (basePairIdx + 1) * Int64(ratio), timescale: CMTimeScale(actualOutFPS)))
            let (procSrcBuf, srcFrame) = try ensureCompatibleFrame(cur.1, pts: srcPTS)
            let (_, nxtFrame) = try ensureCompatibleFrame(nxt.1, pts: nxtPTS)

            var dstBufs: [CVPixelBuffer] = []
            var dstFrames: [VTFrameProcessorFrame] = []
            dstBufs.reserveCapacity(subFrames)
            dstFrames.reserveCapacity(subFrames)

            for k in 0..<subFrames {
                var dBufOpt: CVPixelBuffer?
                let st = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, dstPool, &dBufOpt)
                guard st == kCVReturnSuccess, let dBuf = dBufOpt else {
                    throw NSError(domain: "mac_vt", code: Int(st), userInfo: [NSLocalizedDescriptionKey: "Failed to pull dest CVPixelBuffer (\(st))"])
                }
                CVBufferPropagateAttachments(cur.1, dBuf)
                let phasePTS = CMTimeAdd(startCM, CMTime(value: outFrameIdx + Int64(k), timescale: CMTimeScale(actualOutFPS)))
                guard let dFrame = VTFrameProcessorFrame(buffer: dBuf, presentationTimeStamp: phasePTS) else {
                    throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to wrap destination VTFrameProcessorFrame"])
                }
                dstBufs.append(dBuf)
                dstFrames.append(dFrame)
            }

            if !loggedActualBuffers {
                loggedActualBuffers = true
                let inFmt = fourCC(CVPixelBufferGetPixelFormatType(procSrcBuf))
                let outFmt = dstBufs.first.map { fourCC(CVPixelBufferGetPixelFormatType($0)) } ?? "none"
                print("Pipeline | procIn=\(inFmt) procOut=\(outFmt) writer=\(fourCC(writerPixFmt))")
                fflush(stdout)
            }

            guard let params = VTFrameRateConversionParameters(
                sourceFrame: srcFrame,
                nextFrame: nxtFrame,
                opticalFlow: nil,
                interpolationPhase: phases,
                submissionMode: .sequential,
                destinationFrames: dstFrames
            ) else {
                throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "Failed to create VTFrameRateConversionParameters"])
            }

            let errBox = ErrorBox()
            let sem = DispatchSemaphore(value: 0)
            processor.process(parameters: params) { _, err in
                errBox.error = err
                sem.signal()
            }
            sem.wait()
            if let err = errBox.error {
                throw err
            }

            for dBuf in dstBufs {
                let midPTS = CMTimeAdd(startCM, CMTime(value: outFrameIdx, timescale: CMTimeScale(actualOutFPS)))
                try appendVideoBuffer(dBuf, attachFrom: cur.1, at: midPTS)
                outFrameIdx += 1
            }
        }

        pumpAudio(upTo: curOutPTS)
        cur = nxt
        basePairIdx += 1

        let now = CFAbsoluteTimeGetCurrent()
        if now - lastLog >= 2.0 {
            let elapsed = now - tStart
            let doneBase = Int(basePairIdx)
            let pct = min(99.9, Double(doneBase) * 100.0 / Double(expectedBaseFrames))
            let rtSpeed = (Double(doneBase) / Double(baseFPSInt)) / max(elapsed, 1e-6)
            let eta = rtSpeed > 0 ? max(0.0, (clipDuration - Double(doneBase) / Double(baseFPSInt)) / rtSpeed) : 0.0
            print(
                String(
                    format: "[%@] frames=%lld/%d out=%lld (%.2fx rt) | %5.1f%% | ETA %@",
                    fmtHMS(elapsed), basePairIdx, expectedBaseFrames, outFrameIdx, rtSpeed, pct, fmtHMS(eta)
                )
            )
            fflush(stdout)
            lastLog = now
        }
    }

    for _ in 0..<ratio {
        let tailPTS = CMTimeAdd(startCM, CMTime(value: outFrameIdx, timescale: CMTimeScale(actualOutFPS)))
        try appendVideoBuffer(cur.1, attachFrom: cur.1, at: tailPTS)
        outFrameIdx += 1
    }

    if let aOut = audioOut, let aIn = audioIn {
        while true {
            if pendingAudio == nil {
                pendingAudio = aOut.copyNextSampleBuffer()
            }
            guard let aSample = pendingAudio else { break }
            while !aIn.isReadyForMoreMediaData {
                if writer.status == .failed { break }
                Thread.sleep(forTimeInterval: 0.001)
            }
            if writer.status == .failed { break }
            if aIn.append(aSample) {
                audioWritten += 1
            }
            pendingAudio = nil
        }
        aIn.markAsFinished()
    }
    videoIn.markAsFinished()

    if reader.status == .failed {
        throw reader.error ?? NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "AVAssetReader failed"])
    }

    let finishSem = DispatchSemaphore(value: 0)
    writer.finishWriting {
        finishSem.signal()
    }
    finishSem.wait()

    if writer.status != .completed {
        throw writer.error ?? NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "AVAssetWriter did not complete"])
    }

    let totalElapsed = CFAbsoluteTimeGetCurrent() - tStart
    let finalRt = (Double(outFrameIdx) / Double(actualOutFPS)) / max(totalElapsed, 1e-6)
    print(
        String(
            format: "[%@] DONE -> %@ | out_frames=%lld audio_pkts=%lld (%.2fx realtime)",
            fmtHMS(totalElapsed), outputURL.path, outFrameIdx, audioWritten, finalRt
        )
    )
}

@main
private struct MacVTMain {
    static func main() async throws {
        let opts = parseArgs()
        let inputURL = URL(fileURLWithPath: opts.inputPath).standardizedFileURL
        guard FileManager.default.fileExists(atPath: inputURL.path) else {
            throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "Missing input file: \(inputURL.path)"])
        }

        let outputURL: URL = {
            if let explicit = opts.outputPath {
                return URL(fileURLWithPath: explicit).standardizedFileURL
            }
            let dir = inputURL.deletingLastPathComponent()
            let stem = inputURL.deletingPathExtension().lastPathComponent
            return dir.appendingPathComponent("\(stem)_vt\(opts.outFPS).mp4")
        }()

        let outParent = outputURL.deletingLastPathComponent()
        guard FileManager.default.fileExists(atPath: outParent.path) else {
            throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "Output directory does not exist: \(outParent.path)"])
        }

        guard #available(macOS 15.4, *) else {
            throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "macOS 15.4 or newer is required for VTFrameProcessor."])
        }

        let asset = AVURLAsset(url: inputURL)
        let videoTracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = videoTracks.first else {
            throw NSError(domain: "mac_vt", code: -1, userInfo: [NSLocalizedDescriptionKey: "No video track found in \(inputURL.path)"])
        }
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        var audioFormatHint: CMFormatDescription? = nil
        if let aTrack = audioTracks.first {
            audioFormatHint = (try await aTrack.load(.formatDescriptions)).first
        }
        let naturalSize = try await videoTrack.load(.naturalSize)
        let preferredTransform = try await videoTrack.load(.preferredTransform)
        let nominalFPS = Double(try await videoTrack.load(.nominalFrameRate))
        let totalDuration = CMTimeGetSeconds(try await asset.load(.duration))

        let width = Int(abs(naturalSize.width).rounded())
        let height = Int(abs(naturalSize.height).rounded())

        try runPipeline(
            inputURL: inputURL,
            outputURL: outputURL,
            asset: asset,
            videoTrack: videoTrack,
            audioTrack: audioTracks.first,
            audioFormatHint: audioFormatHint,
            width: width,
            height: height,
            preferredTransform: preferredTransform,
            nominalFPS: nominalFPS,
            totalDuration: totalDuration,
            opts: opts
        )
    }
}
