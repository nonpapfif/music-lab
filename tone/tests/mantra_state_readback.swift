import AudioToolbox
import AVFoundation
import Foundation

struct ProbeError: Error {
    let message: String
}

struct Case: Decodable {
    let id: String
    let state: String
}

func fourCC(_ value: String) -> UInt32 {
    value.utf8.reduce(0) { ($0 << 8) | UInt32($1) }
}

func probe(_ statePath: String?, _ dump: String?) throws -> [String: Float] {
    let description = AudioComponentDescription(
        componentType: fourCC("aumf"), componentSubType: fourCC("NVOX"),
        componentManufacturer: fourCC("NDSP"), componentFlags: 0, componentFlagsMask: 0
    )
    var instance: AVAudioUnit?
    var failure: Error?
    AVAudioUnit.instantiate(with: description, options: [.loadInProcess]) { unit, error in
        instance = unit
        failure = error
    }
    let deadline = Date().addingTimeInterval(20)
    while instance == nil && failure == nil && Date() < deadline {
        RunLoop.current.run(until: Date().addingTimeInterval(0.02))
    }
    guard let unit = instance else { throw ProbeError(message: "Mantra AU unavailable") }
    let engine = AVAudioEngine()
    let player = AVAudioPlayerNode()
    let mono = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
    let stereo = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
    engine.attach(player)
    engine.attach(unit)
    engine.connect(player, to: unit, format: mono)
    engine.connect(unit, to: engine.mainMixerNode, format: stereo)
    try engine.enableManualRenderingMode(.offline, format: stereo, maximumFrameCount: 512)
    try engine.start()
    defer { engine.stop() }
    let au = unit.auAudioUnit
    if let path = statePath {
        guard var state = au.fullState else { throw ProbeError(message: "Missing AU state") }
        state["jucePluginState"] = try Data(contentsOf: URL(fileURLWithPath: path))
        state.removeValue(forKey: "data")
        au.fullState = state
        RunLoop.current.run(until: Date().addingTimeInterval(0.4))
    }
    let input = AVAudioPCMBuffer(pcmFormat: mono, frameCapacity: 4096)!
    input.frameLength = 4096
    input.floatChannelData![0].initialize(repeating: 0, count: 4096)
    player.scheduleBuffer(input)
    player.play()
    let output = AVAudioPCMBuffer(pcmFormat: stereo, frameCapacity: 512)!
    for _ in 0..<8 {
        let status = try engine.renderOffline(512, to: output)
        guard status == .success else { throw ProbeError(message: "Offline render failed") }
    }
    RunLoop.current.run(until: Date().addingTimeInterval(0.4))
    if let path = dump {
        guard let data = au.fullState?["jucePluginState"] as? Data else {
            throw ProbeError(message: "Missing JUCE state")
        }
        try data.write(to: URL(fileURLWithPath: path))
    }
    guard let tree = au.parameterTree else { throw ProbeError(message: "Missing AU parameters") }
    return Dictionary(uniqueKeysWithValues: tree.allParameters.map { ($0.displayName, $0.value) })
}

let args = CommandLine.arguments
guard args.count == 3 else { throw ProbeError(message: "Expected dump or readback manifest") }
if args[1] == "--dump" {
    _ = try probe(nil, args[2])
} else if args[1] == "--readback" {
    let cases = try JSONDecoder().decode([Case].self, from: Data(contentsOf: URL(fileURLWithPath: args[2])))
    var result: [String: [String: Float]] = [:]
    for item in cases {
        result[item.id] = try autoreleasepool { try probe(item.state, nil) }
    }
    FileHandle.standardOutput.write(try JSONEncoder().encode(result))
} else {
    throw ProbeError(message: "Unknown command")
}
