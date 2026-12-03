import AudioToolbox
import AVFoundation
import Foundation

struct Job: Decodable {
    let id: String
    let settings: [String: Float]
    let midi: Bool
}

struct RenderError: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func fourCC(_ value: String) -> UInt32 {
    value.utf8.reduce(0) { ($0 << 8) | UInt32($1) }
}

func loadMantra() throws -> AVAudioUnit {
    let description = AudioComponentDescription(
        componentType: fourCC("aumf"), componentSubType: fourCC("NVOX"),
        componentManufacturer: fourCC("NDSP"), componentFlags: 0, componentFlagsMask: 0
    )
    var plugin: AVAudioUnit?
    var failure: Error?
    AVAudioUnit.instantiate(with: description, options: [.loadInProcess]) { unit, error in
        plugin = unit
        failure = error
    }
    let limit = Date().addingTimeInterval(20)
    while plugin == nil && failure == nil && Date() < limit {
        RunLoop.current.run(until: Date().addingTimeInterval(0.02))
    }
    guard let plugin else { throw RenderError("Could not load Mantra: \(String(describing: failure))") }
    return plugin
}

func render(_ job: Job, _ source: AVAudioPCMBuffer, _ destination: URL) throws {
    let unit = try loadMantra()
    let engine = AVAudioEngine()
    let player = AVAudioPlayerNode()
    let outputFormat = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
    let block: AVAudioFrameCount = 512
    engine.attach(player)
    engine.attach(unit)
    engine.connect(player, to: unit, format: source.format)
    engine.connect(unit, to: engine.mainMixerNode, format: outputFormat)
    try engine.enableManualRenderingMode(.offline, format: outputFormat, maximumFrameCount: block)
    try engine.start()
    defer { engine.stop() }
    let au = unit.auAudioUnit
    guard let tree = au.parameterTree else { throw RenderError("Missing parameter tree") }
    let parameters = Dictionary(uniqueKeysWithValues: tree.allParameters.map { ($0.displayName, $0) })
    let primary = ["Correction Section Active", "Post FX Section Active", "Harmonies Section Active",
                   "Delay Type", "Reverb Type", "Modulation Type", "Scale", "Key Root Note",
                   "Link Voice Pair 1", "Harmonies MIDI Mode", "Harmonies MIDI Unison Mode"]
    let keys = primary.filter { job.settings[$0] != nil } + job.settings.keys.sorted().filter { !primary.contains($0) }
    for key in keys {
        guard let param = parameters[key], let value = job.settings[key],
              value >= param.minValue, value <= param.maxValue else { throw RenderError("Unknown or out-of-range: \(key)") }
        param.value = value
    }
    au.shouldBypassEffect = false
    player.scheduleBuffer(source)
    player.play()
    let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: block)!
    var pcm = Data()
    let frames = Int(source.frameLength)
    for offset in stride(from: 0, to: frames, by: Int(block)) {
        if job.midi {
            let events = [(48, 0x90, 64), (94, 0x90, 67), (141, 0x80, 64),
                          (141, 0x80, 67), (164, 0x90, 69), (206, 0x80, 69)]
            for event in events where event.0 == offset / Int(block) {
                let code = MusicDeviceMIDIEvent(unit.audioUnit, UInt32(event.1), UInt32(event.2), 96, 0)
                guard code == noErr else { throw RenderError("MIDI status \(code)") }
            }
        }
        let status = try engine.renderOffline(block, to: output)
        guard status == .success, output.frameLength == block else { throw RenderError("Incomplete audio block") }
        for channel in 0..<2 {
            pcm.append(Data(bytes: output.floatChannelData![channel], count: Int(block) * 4))
        }
    }
    var actual = [String: Float]()
    for key in keys { actual[key] = parameters[key]!.value }
    try JSONEncoder().encode(actual).write(to: destination.appendingPathComponent(job.id + ".json"))
    try pcm.write(to: destination.appendingPathComponent(job.id + ".f32"))
}

struct LabelRequest: Codable {
    let control: String
    let value: Float
}

if CommandLine.arguments.count == 3 && CommandLine.arguments[1] == "--labels" {
    let inputURL = URL(fileURLWithPath: CommandLine.arguments[2])
    let requests = try JSONDecoder().decode([LabelRequest].self, from: Data(contentsOf: inputURL))
    // Release the Audio Unit before exit runs the plugin's static destructors.
    let labels = try autoreleasepool {
        let plugin = try loadMantra()
        guard let tree = plugin.auAudioUnit.parameterTree else { throw RenderError("Missing parameter tree") }
        let parameters = Dictionary(uniqueKeysWithValues: tree.allParameters.map { ($0.displayName, $0) })
        return try requests.map { request -> String in
            guard let parameter = parameters[request.control] else { throw RenderError(request.control) }
            var value = request.value
            return parameter.string(fromValue: &value)
        }
    }
    FileHandle.standardOutput.write(try JSONEncoder().encode(labels))
    exit(0)
}

guard CommandLine.arguments.count == 4 else { throw RenderError("Expected mono input, jobs file, output directory") }
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let input = try Data(contentsOf: url)
let format = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
let length = AVAudioFrameCount(input.count / 4)
let source = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: length)!
source.frameLength = length
input.withUnsafeBytes { bytes in
    source.floatChannelData![0].update(from: bytes.bindMemory(to: Float.self).baseAddress!, count: Int(length))
}
let jobsURL = URL(fileURLWithPath: CommandLine.arguments[2])
let jobs = try JSONDecoder().decode([Job].self, from: Data(contentsOf: jobsURL))
let destination = URL(fileURLWithPath: CommandLine.arguments[3])
for job in jobs {
    try autoreleasepool { try render(job, source, destination) }
}
