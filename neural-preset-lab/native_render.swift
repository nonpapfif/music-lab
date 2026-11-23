import AVFoundation
import AudioToolbox
import Darwin
import Foundation

struct Failure: Error { let reason: String }
func four(_ s: String) -> UInt32 { s.utf8.reduce(0) { ($0 << 8) | UInt32($1) } }
let args = CommandLine.arguments
guard args.count == 6 else { exit(64) }
let format = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
let desc = AudioComponentDescription(componentType:four("aumf"),componentSubType:four(args[1]),
        componentManufacturer:four("NDSP"),componentFlags:0,componentFlagsMask:0)
let engine = AVAudioEngine()
let player = AVAudioPlayerNode()

func dumpState(_ unit: AVAudioUnit) throws {
    guard let state = unit.auAudioUnit.fullState else { throw Failure(reason:"No state") }
    let data = try PropertyListSerialization.data(fromPropertyList:state,format:.binary,options:0)
    try data.write(to:URL(fileURLWithPath:args[3]),options:.atomic)
}

func render(_ unit: AVAudioUnit) throws {
    if args[4] == "-" { try dumpState(unit); return }
    let fin = try AVAudioFile(forReading:URL(fileURLWithPath:args[4]))
    guard fin.processingFormat.sampleRate == 48000 && fin.processingFormat.channelCount == 2 else {
        throw Failure(reason:"Expected 48 kHz stereo")
    }
    let input = AVAudioPCMBuffer(pcmFormat:fin.processingFormat,frameCapacity:AVAudioFrameCount(fin.length))!
    try fin.read(into:input)
    player.scheduleBuffer(input)
    player.play()
    let out = try AVAudioFile(forWriting:URL(fileURLWithPath:args[5]),settings:format.settings)
    let chunk = AVAudioPCMBuffer(pcmFormat:format,frameCapacity:256)!
    var pos = 0
    var stalls = 0
    while pos < Int(input.frameLength) {
        let count = AVAudioFrameCount(min(256,Int(input.frameLength)-pos))
        let status = try engine.renderOffline(count,to:chunk)
        guard status == .success && chunk.frameLength > 0 else {
            stalls += 1
            if stalls > 30 { throw Failure(reason:"Offline engine stalled") }
            continue
        }
        try out.write(from:chunk)
        pos += Int(chunk.frameLength)
    }
    try dumpState(unit)
    player.stop()
    engine.stop()
}
AVAudioUnit.instantiate(with:desc,options:.loadInProcess) { unit, error in
    guard let unit = unit else { print("AU load failed: \(String(describing:error))"); exit(2) }
    DispatchQueue.main.async {
        do {
            engine.attach(player); engine.attach(unit)
            engine.connect(player,to:unit,format:format)
            engine.connect(unit,to:engine.mainMixerNode,format:format)
            try engine.enableManualRenderingMode(.offline,format:format,maximumFrameCount:256)
            try engine.start()
        } catch { print(error); exit(3) }
        DispatchQueue.main.asyncAfter(deadline:.now()+0.4) {
            do {
                if args[2] != "-" {
                    let data = try Data(contentsOf:URL(fileURLWithPath:args[2]))
                    guard let state = try PropertyListSerialization.propertyList(from:data,options:[],format:nil) as? [String:Any] else {
                        throw Failure(reason:"Invalid AU state")
                    }
                    unit.auAudioUnit.fullState = state
                }
                DispatchQueue.main.asyncAfter(deadline:.now()+0.3) {
                    do { try render(unit); _exit(0) } catch { print(error);exit(4) }
                }
            } catch { print(error); exit(5) }
        }
    }
}
RunLoop.main.run()
