import AppKit
import ApplicationServices
import Foundation

@main
struct CortexDriver {
    @MainActor
    static func main() async {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            let usage = "Use --report FILE or --validate FILE with --safety-protocol vacancy-v1, --slot SLOT (repeat per recipe), --verify-via SLOT, and optional --allow-reference 7A, --allow-bank N (repeat per protected bank), --midi-uid UID; or --permissions, --request-permissions, --snapshot, --ocr, --preflight [--midi-uid UID], --calibrate OUTPUT_DIRECTORY, --replay-calibration DIRECTORY."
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
            if arguments.count == 2 && arguments[0] == "--replay-calibration" {
                try replayCalibration(URL(fileURLWithPath: arguments[1]))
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

private struct CalibrationReceipt: Decodable {
    struct Element: Decodable {
        let role: String
        let title: String
        let value: String
        let frame: [CGFloat]?
    }

    let window: [CGFloat]
    let elements: [Element]
}

private func calibrationFrame(_ coordinates: [CGFloat]) throws -> CGRect {
    guard coordinates.count == 4, coordinates.allSatisfy(\.isFinite),
          coordinates[2] >= 0, coordinates[3] >= 0 else {
        throw DriverError("Invalid calibration frame.")
    }
    return CGRect(x: coordinates[0], y: coordinates[1],
                  width: coordinates[2], height: coordinates[3])
}

private func calibrationTree(_ file: URL) throws -> [SaveElementState] {
    let dump = try String(contentsOf: file, encoding: .utf8)
    let pattern = #"^\s*(\w+) \[(.*?)\] \[(.*?)\] (-?[0-9.]+) (-?[0-9.]+) ([0-9.]+) ([0-9.]+)(?: selected=\d+)?$"#
    let regex = try NSRegularExpression(pattern: pattern)
    return try dump.split(separator: "\n").map { line in
        let string = String(line) as NSString
        guard let match = regex.firstMatch(in: string as String,
                                           range: NSRange(location: 0, length: string.length))
        else { throw DriverError("Unrecognized calibration AX line: \(line)") }
        func field(_ index: Int) -> String { string.substring(with: match.range(at: index)) }
        let values = (4...7).compactMap { Double(field($0)).map(CGFloat.init) }
        return SaveElementState(frame: try calibrationFrame(values), role: field(1),
                                title: field(2), value: field(3))
    }
}

private func replayCalibration(_ directory: URL) throws {
    let receipt = try JSONDecoder().decode(
        CalibrationReceipt.self, from: Data(contentsOf: directory.appendingPathComponent("frames.json"))
    )
    let window = try calibrationFrame(receipt.window)
    let tree = try receipt.elements.map { element in
        SaveElementState(frame: try element.frame.map {
            try calibrationFrame($0).offsetBy(dx: window.minX, dy: window.minY)
        }, role: element.role, title: element.title, value: element.value)
    }
    let dialogDump = try calibrationTree(directory.appendingPathComponent("dialog-axdump.txt"))
    let browser = try calibrationTree(directory.appendingPathComponent("browser-axdump.txt"))
    func texts(_ states: [SaveElementState]) -> [SaveTextEvidence] {
        states.compactMap { state in
            guard state.role == "AXStaticText", let frame = state.frame else { return nil }
            return SaveTextEvidence(text: state.value,
                                    frame: frame.offsetBy(dx: -window.minX, dy: -window.minY))
        }
    }
    func banks(_ states: [SaveElementState]) -> [SaveElementState] {
        states.filter { $0.role == "AXButton" && Int($0.title) != nil }
    }
    func shot(_ name: String) throws -> CGImage {
        guard let bitmap = NSBitmapImageRep(data: try Data(contentsOf: directory.appendingPathComponent(name))),
              let image = bitmap.cgImage else {
            throw DriverError("Unreadable calibration image: \(name).")
        }
        return image
    }
    let checks = SaveChecks { name, passed in
        print("\(passed ? "PASS" : "FAIL") \(name)")
    }
    let dialog = try shot("dialog.png")
    let afterCancel = try shot("after-cancel.png")
    let bankStates = banks(tree)
    let decoded = SaveDialogImage(dialog, frame: window)
    let cancel = tree.filter { $0.role == "AXButton" && $0.title == "Cancel" }
    let fields = tree.filter { state in
        guard state.role == "AXTextArea", let frame = state.frame,
              let cancelFrame = cancel.first?.frame else { return false }
        return saveNameFieldMatches(frame, cancel: cancelFrame)
    }
    guard checks.check("receipt.dialogWindow", dialogDump.first?.frame == window),
          checks.check("receipt.browserWindow", browser.first?.frame == window),
          checks.check("receipt.dialogTextsMatch", texts(tree) == texts(dialogDump)),
          checks.check("receipt.dialogBanksMatch", bankStates == banks(dialogDump)),
          checks.check("save.cancelIdentity", cancel.count == 1 && cancel.first?.frame != nil),
          checks.check("save.nameFieldIdentity", fields.count == 1),
          savePanelLayout(outlines: tree.filter { $0.role == "AXOutline" }.compactMap(\.frame),
                          titles: bankStates.map(\.title), frames: bankStates.map(\.frame),
                          window: window, checks: checks),
          checks.check("save.imageFormat", decoded != nil), let image = decoded,
          let rows = saveRows(texts(tree), buttons: bankStates.map(\.title), image: image,
                              checks: checks),
          let _ = try saveSetlistEvidence(image: image, screenshot: (dialog, window), checks: checks),
          presetBrowserLayout(browser, window: window, checks: checks),
          checks.check("browser.imageFormat", SaveDialogImage(afterCancel, frame: window) != nil),
          try presetBrowserSidebarLabels(
            recognizedLines(
                in: presetBrowserSidebar.offsetBy(dx: window.minX, dy: window.minY),
                screenshot: (afterCancel, window)
            ).map(\.text), checks: checks)
    else {
        print("First failing check: \(checks.firstFailure ?? "unknown check")")
        throw checks.error
    }
    for row in rows {
        print("EVIDENCE \(row.slot): vacant=\(String(describing: row.vacant)), selected=\(String(describing: row.selected))")
    }
    print("First failing check: none")
    print("Offline only: live AX identity, focus, MIDI connection, capture freshness and input posting are untested.")
}
