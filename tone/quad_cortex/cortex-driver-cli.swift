import AppKit
import ApplicationServices
import Foundation

@main
struct CortexDriver {
    @MainActor
    static func main() async {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            let usage = "Use --report FILE or --validate FILE with --safety-protocol vacancy-v1, --slot SLOT (repeat per recipe), --verify-via SLOT, and optional --allow-reference 7A, --allow-bank N (repeat per protected bank), --midi-uid UID; or --permissions, --request-permissions, --snapshot, --ocr, --preflight [--midi-uid UID], --calibrate OUTPUT_DIRECTORY."
            if arguments == ["--help"] {
                print(usage)
                return
            }
            if arguments.count >= 2, ["--report", "--validate"].contains(arguments[0]) {
                let target = try ApplyTarget(Array(arguments.dropFirst(2)))
                if arguments[0] == "--validate" {
                    guard target.reportLockFD == nil else {
                        throw DriverError("Report lock descriptor is only valid for --report.")
                    }
                    _ = try validatedReport(arguments[1], target: target, forApply: true)
                    print("Report and explicit slots validated.")
                    return
                }
                let result = await applyReport(arguments[1], target: target)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.sortedKeys]
                FileHandle.standardOutput.write(try encoder.encode(result))
                FileHandle.standardOutput.write(Data("\n".utf8))
                if result.status != "verified" { exit(EXIT_FAILURE) }
                return
            }
            if arguments == ["--permissions"] {
                print("Accessibility: \(AXIsProcessTrusted())")
                print("Screen Recording: \(CGPreflightScreenCaptureAccess())")
                print("Input Posting: \(CGPreflightPostEventAccess())")
                return
            }
            if arguments == ["--request-permissions"] {
                let options = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
                print("Accessibility: \(AXIsProcessTrustedWithOptions(options))")
                print("Screen Recording: \(CGRequestScreenCaptureAccess())")
                print("Input Posting: \(CGPreflightPostEventAccess())")
                return
            }
            if arguments.count == 2 && arguments[0] == "--calibrate" {
                guard AXIsProcessTrusted(), CGPreflightScreenCaptureAccess() else {
                    throw DriverError("Calibration requires Accessibility and Screen Recording access.")
                }
                let cortex = try CortexControl.running()
                try await cortex.calibrateSaveDialog(output: URL(fileURLWithPath: arguments[1]))
                return
            }
            let preflightUID = try preflightMIDIUID(arguments)
            if arguments == ["--snapshot"] || arguments == ["--ocr"] || preflightUID != nil {
                guard AXIsProcessTrusted() else {
                    throw DriverError("Grant Accessibility access before using the Cortex driver.")
                }
                let cortex = try CortexControl.running()
                if let uid = preflightUID {
                    cortex.midiUID = uid
                    guard CGPreflightScreenCaptureAccess() else {
                        throw DriverError("Grant Screen Recording access for Cortex Control model labels.")
                    }
                    guard CGPreflightPostEventAccess() else {
                        throw DriverError("Grant Accessibility permission for Cortex Control input.")
                    }
                    _ = try cortex.requireConnection()
                    try await cortex.requireCalibratedCapture()
                    print("Cortex Control is accessible and window text is readable.")
                } else if arguments == ["--ocr"] {
                    for line in try await cortex.lines() {
                        print("\(line.frame) \(line.text)")
                    }
                } else {
                    for element in try cortex.elements() {
                        print([
                            element.role, element.title, element.descriptionText, element.valueText,
                            element.frame.map { String(describing: $0) } ?? ""
                        ].joined(separator: "\t"))
                    }
                }
                return
            }
            throw DriverError(usage)
        } catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }
}
