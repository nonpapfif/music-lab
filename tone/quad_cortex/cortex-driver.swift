import AppKit
import ApplicationServices
import CoreMIDI
import Foundation
import ScreenCaptureKit
import Vision

// Accessibility has no public AX-window to CGWindowID conversion. The system
// framework exports this conversion; a failed or zero result is never usable.
@_silgen_name("_AXUIElementGetWindow")
private func axWindowID(_ element: AXUIElement, _ id: UnsafeMutablePointer<CGWindowID>) -> AXError

struct DriverError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

private func panelAXError(_ value: CFTypeRef) -> AXError? {
    guard CFGetTypeID(value) == AXValueGetTypeID(),
          AXValueGetType(value as! AXValue) == .axError else { return nil }
    var error = AXError.success
    return AXValueGetValue(value as! AXValue, .axError, &error) ? error : .failure
}

private func panelAttributeValue(_ value: CFTypeRef) throws -> CFTypeRef? {
    if CFGetTypeID(value) == CFNullGetTypeID() { return nil }
    if let error = panelAXError(value) {
        guard error == .attributeUnsupported || error == .noValue else {
            throw DriverError("A preset panel AX attribute could not be read.")
        }
        return nil
    }
    return value
}

private func panelText(_ value: CFTypeRef?) throws -> String? {
    guard let value else { return nil }
    guard CFGetTypeID(value) == CFStringGetTypeID(), let text = value as? String else {
        throw DriverError("Invalid preset panel AX text.")
    }
    return text
}

private func panelFrame(_ position: CFTypeRef?, _ size: CFTypeRef?) throws -> CGRect? {
    if position == nil && size == nil { return nil }
    guard let position, let size, CFGetTypeID(position) == AXValueGetTypeID(),
          CFGetTypeID(size) == AXValueGetTypeID() else {
        throw DriverError("Incomplete preset panel AX frame.")
    }
    var origin = CGPoint.zero
    var dimensions = CGSize.zero
    guard AXValueGetValue(position as! AXValue, .cgPoint, &origin),
          AXValueGetValue(size as! AXValue, .cgSize, &dimensions),
          origin.x.isFinite, origin.y.isFinite,
          dimensions.width.isFinite, dimensions.height.isFinite,
          dimensions.width >= 0, dimensions.height >= 0 else {
        throw DriverError("Invalid preset panel AX frame.")
    }
    return CGRect(origin: origin, size: dimensions)
}

private func panelElements(_ value: CFTypeRef?) throws -> [AXUIElement] {
    guard let value else { return [] }
    guard CFGetTypeID(value) == CFArrayGetTypeID(), let elements = value as? [Any] else {
        throw DriverError("Invalid preset panel AX children.")
    }
    return try elements.map {
        let element = $0 as CFTypeRef
        guard CFGetTypeID(element) == AXUIElementGetTypeID() else {
            throw DriverError("Invalid preset panel AX children.")
        }
        return (element as! AXUIElement)
    }
}

extension AXUIElement {
    // The ordinary UI helpers are unsuitable for safety decisions: an AX error
    // must never be treated as the absence of an attribute.
    fileprivate func panelAttribute(_ key: String) throws -> CFTypeRef? {
        var value: CFTypeRef?
        let error = AXUIElementCopyAttributeValue(self, key as CFString, &value)
        if error == .attributeUnsupported || error == .noValue { return nil }
        guard error == .success, let value else {
            throw DriverError("Preset panel AX attribute \(key) could not be read (\(error.rawValue)).")
        }
        return try panelAttributeValue(value)
    }

    fileprivate func panelElement(_ key: String) throws -> AXUIElement? {
        guard let value = try panelAttribute(key) else { return nil }
        guard CFGetTypeID(value) == AXUIElementGetTypeID() else {
            throw DriverError("Invalid preset panel AX element.")
        }
        return (value as! AXUIElement)
    }

    func attribute(_ key: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(self, key as CFString, &value) == .success else {
            return nil
        }
        return value
    }

    func string(_ key: String) -> String? {
        if let string = attribute(key) as? String { return string }
        return (attribute(key) as? NSNumber)?.stringValue
    }

    func element(_ key: String) -> AXUIElement? {
        guard let value = attribute(key), CFGetTypeID(value) == AXUIElementGetTypeID() else {
            return nil
        }
        return (value as! AXUIElement)
    }

    var children: [AXUIElement] { attribute(kAXChildrenAttribute) as? [AXUIElement] ?? [] }
    var role: String { string(kAXRoleAttribute) ?? "" }
    var title: String { string(kAXTitleAttribute) ?? "" }
    var descriptionText: String { string(kAXDescriptionAttribute) ?? "" }
    var valueText: String { string(kAXValueAttribute) ?? "" }

    var frame: CGRect? {
        guard let position = attribute(kAXPositionAttribute),
              let dimensions = attribute(kAXSizeAttribute),
              CFGetTypeID(position) == AXValueGetTypeID(),
              CFGetTypeID(dimensions) == AXValueGetTypeID()
        else { return nil }
        var origin = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(position as! AXValue, .cgPoint, &origin),
              AXValueGetValue(dimensions as! AXValue, .cgSize, &size),
              size.width > 0, size.height > 0
        else { return nil }
        return CGRect(origin: origin, size: size)
    }

    func descendants() -> [AXUIElement] { [self] + children.flatMap { $0.descendants() } }

    func set(_ key: String, _ value: CFTypeRef) throws {
        let code = AXUIElementSetAttributeValue(self, key as CFString, value)
        guard code == .success else {
            throw DriverError("Cortex Control refused to set \(key) (\(code.rawValue)).")
        }
    }
}

struct RecognizedLine {
    let text: String
    let frame: CGRect
}

extension CGRect {
    var center: CGPoint { CGPoint(x: midX, y: midY) }
}

@MainActor
final class CortexControl {
    let app: NSRunningApplication
    let ax: AXUIElement
    var midiUID: Int32 = 0
    private var capture: SCContentFilter?
    private var captureBinding: CaptureWindowBinding?
    private var captureAXWindow: AXUIElement?
    private static var screenInitialized = false
    private var mouseEventNumber: Int64 = 1_000

    private static let bundleID = "com.NeuralDSP.CortexControl"

    init(app: NSRunningApplication) {
        self.app = app
        self.ax = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetMessagingTimeout(ax, 1.5)
    }

    static func running() throws -> CortexControl {
        guard let app = NSRunningApplication.runningApplications(
            withBundleIdentifier: bundleID
        ).first else {
            throw DriverError("Open Cortex Control and connect the Quad Cortex.")
        }
        return CortexControl(app: app)
    }

    static func open() async throws -> CortexControl {
        if let running = try? running() { return running }
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundleID) else {
            throw DriverError("Cortex Control is not installed.")
        }
        let config = NSWorkspace.OpenConfiguration()
        config.activates = true
        let started = try await NSWorkspace.shared.openApplication(at: url, configuration: config)
        return CortexControl(app: started)
    }

    var window: AXUIElement? {
        ax.element(kAXFocusedWindowAttribute) ?? ax.element(kAXMainWindowAttribute)
            ?? (ax.attribute(kAXWindowsAttribute) as? [AXUIElement])?.first
    }

    func windowFrame() throws -> CGRect {
        guard let window = try panelWindow(), let frame = try elementFrame(window),
              !frame.isEmpty else {
            throw DriverError("Cortex Control has no available window.")
        }
        return frame
    }

    func elements() throws -> [AXUIElement] {
        guard let window else { throw DriverError("Cortex Control has no available window.") }
        return window.descendants()
    }

    static func initializeWindowServer() {
        if !screenInitialized {
            NSApplication.shared.setActivationPolicy(.prohibited)
            screenInitialized = true
        }
    }

    var isFrontmost: Bool {
        NSWorkspace.shared.frontmostApplication?.processIdentifier == app.processIdentifier
    }

    func activate() async throws {
        if !isFrontmost {
            guard let url = app.bundleURL else {
                throw DriverError("Cortex Control has no launchable application bundle.")
            }
            let config = NSWorkspace.OpenConfiguration()
            config.activates = true
            config.addsToRecentItems = false
            try await NSWorkspace.shared.openApplication(at: url, configuration: config)
        }
        if let window { AXUIElementPerformAction(window, kAXRaiseAction as CFString) }
        _ = try await wait("Cortex Control did not become the frontmost application.") {
            self.isFrontmost ? true : nil
        }
    }

    func assertFrontmost(_ action: String) throws {
        let front = NSWorkspace.shared.frontmostApplication
        guard front?.processIdentifier == app.processIdentifier else {
            let owner = front?.localizedName ?? "no application"
            throw DriverError("Cortex Control lost focus to \(owner) before \(action).")
        }
    }

    func wait<T>(
        _ message: String,
        seconds: Double = 4,
        _ condition: () async throws -> T?
    ) async throws -> T {
        let deadline = Date().addingTimeInterval(seconds)
        repeat {
            if let result = try await condition() { return result }
            try await pause(0.16)
        } while Date() < deadline
        throw DriverError(message)
    }

    func pause(_ seconds: Double = 0.13) async throws {
        try await Task.sleep(for: .seconds(seconds))
    }

    func key(_ code: CGKeyCode, flags: CGEventFlags = [], foreground: Bool = false) async throws {
        try assertFrontmost("sending key \(code)")
        for down in [true, false] {
            guard let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: down) else {
                throw DriverError("Could not create a keyboard event.")
            }
            event.flags = flags
            if foreground {
                event.post(tap: .cghidEventTap)
            } else {
                event.postToPid(app.processIdentifier)
            }
        }
        try await pause()
    }

    func type(_ text: String) async throws {
        try assertFrontmost("entering the preset name")
        let utf16 = Array(text.utf16)
        for down in [true, false] {
            guard let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down) else {
                throw DriverError("Could not create a text entry event.")
            }
            event.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: utf16)
            event.postToPid(app.processIdentifier)
        }
        try await pause()
    }

    @discardableResult
    func assertTarget(_ point: CGPoint) throws -> AXUIElement {
        guard try windowFrame().contains(point) else {
            throw DriverError("The target is outside Cortex Control.")
        }
        let system = AXUIElementCreateSystemWide()
        var element: AXUIElement?
        var owner: pid_t = 0
        let hit = AXUIElementCopyElementAtPosition(system, Float(point.x), Float(point.y), &element)
        guard hit == .success, let element, AXUIElementGetPid(element, &owner) == .success,
              owner == app.processIdentifier else {
            throw DriverError("Another window obscures Cortex Control at \(Int(point.x)), \(Int(point.y)).")
        }
        return element
    }

    func click(_ point: CGPoint, count: Int = 1) async throws {
        try await click(point, count: count, expected: nil)
    }

    private func click(
        _ point: CGPoint, count: Int, expected: AXUIElement?, rowGroupFrame: CGRect? = nil
    ) async throws {
        func matchesExpected(_ hit: AXUIElement, _ expected: AXUIElement) -> Bool {
            if CFEqual(hit, expected) { return true }
            guard let rowGroupFrame else { return false }
            return hit.role == "AXGroup" && hit.frame == rowGroupFrame
        }
        try assertFrontmost("clicking at \(Int(point.x)), \(Int(point.y))")
        let initialHit = try assertTarget(point)
        if let expected, !matchesExpected(initialHit, expected) {
            throw DriverError("The click did not hit the intended AX element.")
        }
        let source = CGEventSource(stateID: .privateState)
        guard CGWarpMouseCursorPosition(point) == .success else {
            throw DriverError("The pointer could not reach Cortex Control.")
        }
        for index in 1...count {
            mouseEventNumber += 1
            for kind in [CGEventType.mouseMoved, .leftMouseDown, .leftMouseUp] {
                if kind != .leftMouseUp {
                    try assertFrontmost("clicking at \(Int(point.x)), \(Int(point.y))")
                }
                if kind == .leftMouseDown, let expected {
                    guard matchesExpected(try assertTarget(point), expected) else {
                        throw DriverError("The click target changed after moving the pointer.")
                    }
                    try assertFrontmost("clicking the intended AX element")
                }
                guard let event = CGEvent(
                    mouseEventSource: source, mouseType: kind,
                    mouseCursorPosition: point, mouseButton: .left
                ) else { throw DriverError("Could not create a Cortex Control mouse event.") }
                event.setIntegerValueField(.mouseEventClickState, value: kind == .mouseMoved ? 0 : Int64(index))
                event.setIntegerValueField(.mouseEventNumber, value: mouseEventNumber)
                event.setDoubleValueField(.mouseEventPressure, value: kind == .leftMouseDown ? 1 : 0)
                event.post(tap: .cghidEventTap)
                if kind != .leftMouseUp { try await pause(0.10) }
            }
        }
        try await pause()
    }

    func drag(from start: CGPoint, to end: CGPoint) async throws {
        try assertFrontmost("dragging a stock block")
        try assertTarget(start)
        try assertTarget(end)
        guard CGWarpMouseCursorPosition(start) == .success else {
            throw DriverError("The pointer could not reach the model list.")
        }
        let source = CGEventSource(stateID: .privateState)
        mouseEventNumber += 1
        func post(_ kind: CGEventType, at point: CGPoint, toAppOnly: Bool = false) throws {
            guard let event = CGEvent(
                mouseEventSource: source, mouseType: kind,
                mouseCursorPosition: point, mouseButton: .left
            ) else { throw DriverError("Could not create a Cortex Control drag event.") }
            event.setIntegerValueField(.mouseEventClickState, value: kind == .mouseMoved ? 0 : 1)
            event.setIntegerValueField(.mouseEventNumber, value: mouseEventNumber)
            event.setDoubleValueField(
                .mouseEventPressure, value: kind == .leftMouseDown || kind == .leftMouseDragged ? 1 : 0
            )
            if toAppOnly {
                event.postToPid(app.processIdentifier)
            } else {
                event.post(tap: .cghidEventTap)
            }
        }
        try post(.mouseMoved, at: start)
        try await pause(0.10)
        try assertFrontmost("starting a stock block drag")
        try post(.leftMouseDown, at: start)
        do {
            try await pause(0.12)
            for fraction in [0.05, 0.15, 0.35, 0.60, 0.85, 1.0] {
                try assertFrontmost("placing the selected stock block")
                let pointer = CGPoint(
                    x: start.x + (end.x - start.x) * fraction,
                    y: start.y + (end.y - start.y) * fraction
                )
                try post(.leftMouseDragged, at: pointer)
                try await pause(0.055)
            }
            try assertFrontmost("dropping the selected stock block")
            try assertTarget(end)
            try post(.leftMouseUp, at: end)
        } catch {
            try? post(.leftMouseUp, at: start, toAppOnly: true)
            throw error
        }
        try await pause()
    }

    func click(_ element: AXUIElement, count: Int = 1) async throws {
        guard let frame = element.frame else {
            throw DriverError("A Cortex Control UI element has no frame.")
        }
        try await click(frame.center, count: count)
    }

    func windowID(_ element: AXUIElement) -> CGWindowID? {
        var id: CGWindowID = 0
        return axWindowID(element, &id) == .success && id != 0 ? id : nil
    }

    private func requireCaptureWindow(
        _ intended: AXUIElement, binding: CaptureWindowBinding
    ) throws {
        guard let current = try panelWindow(), CFEqual(current, intended),
              try elementFrame(current) == binding.frame, windowID(current) == binding.id,
              let info = CGWindowListCopyWindowInfo(
                  [.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID
              ) as? [[String: Any]] else {
            throw DriverError("The intended Cortex Control capture window changed.")
        }
        var candidates: [CaptureWindowBinding] = []
        for entry in info {
            guard let pid = entry[kCGWindowOwnerPID as String] as? pid_t,
                  pid == binding.pid else { continue }
            guard let id = entry[kCGWindowNumber as String] as? CGWindowID,
                  let bounds = entry[kCGWindowBounds as String] as? [String: Any],
                  let frame = CGRect(dictionaryRepresentation: bounds as CFDictionary) else {
                throw DriverError("Incomplete Cortex Control window identity.")
            }
            candidates.append(CaptureWindowBinding(id: id, pid: pid, frame: frame))
        }
        guard binding.uniquelyMatches(candidates) else {
            throw DriverError("The Cortex Control capture window is missing or ambiguous.")
        }
    }

    func screenshot(
        in intended: AXUIElement, frame: CGRect, windowID id: CGWindowID
    ) async throws -> (CGImage, CGRect, CGWindowID) {
        Self.initializeWindowServer()
        let binding = CaptureWindowBinding(id: id, pid: app.processIdentifier, frame: frame)
        try requireCaptureWindow(intended, binding: binding)
        if capture == nil || !binding.canReuse(
            captureBinding, sameAXWindow: captureAXWindow.map { CFEqual($0, intended) } == true
        ) {
            let content = try await SCShareableContent.excludingDesktopWindows(
                true, onScreenWindowsOnly: true
            )
            let candidates = content.windows.compactMap { candidate -> CaptureWindowBinding? in
                guard let pid = candidate.owningApplication?.processID else { return nil }
                return CaptureWindowBinding(
                    id: candidate.windowID, pid: pid, frame: candidate.frame
                )
            }
            guard binding.uniquelyMatches(candidates),
                  let window = content.windows.first(where: { $0.windowID == binding.id }) else {
                throw DriverError("Screen Recording could not uniquely identify the window.")
            }
            try requireCaptureWindow(intended, binding: binding)
            capture = SCContentFilter(desktopIndependentWindow: window)
            captureBinding = binding
            captureAXWindow = intended
        }
        guard let capture, let captureBinding, captureBinding == binding else {
            throw DriverError("Screen capture is unavailable.")
        }
        let configuration = SCStreamConfiguration()
        configuration.width = Int(frame.width * CGFloat(capture.pointPixelScale))
        configuration.height = Int(frame.height * CGFloat(capture.pointPixelScale))
        configuration.ignoreShadowsSingleWindow = true
        configuration.showsCursor = false
        let image = try await SCScreenshotManager.captureImage(
            contentFilter: capture, configuration: configuration
        )
        try requireCaptureWindow(intended, binding: binding)
        return (image, frame, captureBinding.id)
    }

    func screenshot() async throws -> (CGImage, CGRect) {
        guard let intended = try panelWindow(), let frame = try elementFrame(intended),
              !frame.isEmpty, let id = windowID(intended) else {
            throw DriverError("The Cortex Control capture window has no readable identity.")
        }
        let (image, capturedFrame, _) = try await screenshot(
            in: intended, frame: frame, windowID: id
        )
        return (image, capturedFrame)
    }

    func lines(in region: CGRect? = nil) async throws -> [RecognizedLine] {
        try recognizedLines(in: region, screenshot: await screenshot())
    }
}

func recognizedLines(in region: CGRect?, screenshot: (CGImage, CGRect)) throws -> [RecognizedLine] {
    let (image, frame) = screenshot
    let region = region ?? frame
    let clipped = frame.intersection(region)
    guard !clipped.isNull else { return [] }
    let scaleX = CGFloat(image.width) / frame.width
    let scaleY = CGFloat(image.height) / frame.height
    let pixelRect = CGRect(
        x: (clipped.minX - frame.minX) * scaleX, y: (clipped.minY - frame.minY) * scaleY,
        width: clipped.width * scaleX, height: clipped.height * scaleY
    )
    guard let cropped = image.cropping(to: pixelRect.integral) else { return [] }
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.recognitionLanguages = ["en-US"]
    request.usesLanguageCorrection = false
    try VNImageRequestHandler(cgImage: cropped).perform([request])
    return (request.results ?? []).compactMap { observation in
        guard let candidate = observation.topCandidates(1).first else { return nil }
        let bounds = observation.boundingBox
        let rect = CGRect(
            x: clipped.minX + bounds.minX * clipped.width,
            y: clipped.minY + (1 - bounds.maxY) * clipped.height,
            width: bounds.width * clipped.width,
            height: bounds.height * clipped.height
        )
        return RecognizedLine(text: candidate.string, frame: rect)
    }
}

struct RecipeReport: Decodable {
    let channel: String
    let assets: [Recipe]
}

struct Recipe: Decodable {
    let name: String
    let blocks: [RecipeBlock]
    let settings_scale: String
}

struct RecipeBlock: Decodable {
    let name: String
    let cortex_control_name: String?
    let settings: [String: Double]

    var category: String? {
        switch name {
        case "Green 808": return "OVERDRIVE"
        case "US DLX 65 Reissue", "Brit 2203", "CA Duo Ch3 Vintage", "CA Duo Ch3 Modern":
            return "AMP"
        case "112 US DLX Black C12K 00s", "212 Zila Fatboy V30 '02", "212 CA Recto V30 ’98":
            return "CAB"
        case "Digital Delay": return "DELAY"
        case "Room", "Hall": return "REVERB"
        default: return nil
        }
    }

    var label: String { cortex_control_name ?? name }
}

func editorLineName(_ line: String, block: RecipeBlock) -> String? {
    // Cortex Control 4.1.0 moves the cab list marker ahead of the model in the editor.
    if block.category == "CAB" {
        for marker in ["(M)", "(S)"] {
            let suffix = " " + marker
            if block.label.hasSuffix(suffix),
               line == "G Cab " + marker + " " + block.label.dropLast(suffix.count) {
                return block.label
            }
        }
    }
    let expected = normalized(block.label)
    let headings = [
        "Guitar Amplifier ", "Guitar Cabinet ", "Guitar Cab ", "Cabinet ", "Cab ",
        "Overdrive ", "Reverb ", "Delay ",
    ]
    if normalized(line) == expected { return line }
    for prefix in headings where line.hasPrefix(prefix) {
        let label = String(line.dropFirst(prefix.count))
        if normalized(label) == expected { return label }
    }
    return nil
}

struct AppliedBlock: Codable {
    let name: String
    let settings: [String: Double]
    let displayed_settings: [String: String]
}

struct AppliedPreset: Encodable {
    let requested_name: String
    let name: String
    let slot: String
    let setlist = "My Presets"
    let input = "In 1"
    let output = "Multi Out"
    var blocks: [AppliedBlock]
    var verified = false
}

struct DriverResult: Encodable {
    var status = "failed"
    var stage = "preflight"
    var presets: [AppliedPreset] = []
    var pending_preset: AppliedPreset?
    var error: String?
    var cortex_control_version: String?
}

struct PresetHeader: Equatable {
    let slot: String
    let name: String
    let dirty: Bool

    var isEmpty: Bool { ["unsaved", "empty"].contains(name.lowercased()) }
}

func normalized(_ name: String) -> String {
    name.precomposedStringWithCompatibilityMapping.lowercased().filter { $0.isLetter || $0.isNumber }
}

func numericValue(_ text: String) -> Double? {
    guard let range = text.range(
        of: #"^[-+−]?\d+(?:\.\d+)?$"#, options: .regularExpression
    ) else { return nil }
    return Double(text[range].replacingOccurrences(of: "−", with: "-"))
}

func knobWireValue(_ value: Double) -> String {
    String(format: "%.1f", value)
}

func devicePresetName(_ name: String) -> String {
    let latin = (name.applyingTransform(.toLatin, reverse: false) ?? name)
        .folding(options: .diacriticInsensitive, locale: Locale(identifier: "en_US_POSIX"))
    let cleaned = latin.replacingOccurrences(
        of: #"[^A-Za-z0-9 ._-]"#, with: " ", options: .regularExpression
    ).split(separator: " ").joined(separator: " ")
    let reserved = ["", "unsaved", "empty"]
    let base = reserved.contains(cleaned.lowercased()) ? "TD Tone" : cleaned
    return String(base.prefix(24)).trimmingCharacters(in: .whitespaces)
}

extension CortexControl {
    func connectionVersion() throws -> String? {
        let tree = try elements()
        guard let version = tree.first(where: {
            $0.valueText.hasPrefix("Cortex Control v")
        })?.valueText else { return nil }
        var error = [CChar](repeating: 0, count: 4096)
        let endpoint = error.withUnsafeMutableBufferPointer { buffer in
            var selection = QCRecallDestination(
                uid: midiUID, error: buffer.baseAddress, error_size: buffer.count
            )
            return find_quad_cortex(&selection)
        }
        guard endpoint != 0 else {
            let detail = error.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            throw DriverError(detail.isEmpty ? "Cannot identify the connected Quad Cortex." : detail)
        }
        return version
    }

    func requireConnection() throws -> String {
        guard let version = try connectionVersion() else {
            throw DriverError("Connect a Quad Cortex and wait for Cortex Control to finish syncing.")
        }
        return version
    }

    func isGrid() throws -> Bool {
        try elements().contains { $0.role == "AXRadioButton" && $0.title == "GRID" && $0.valueText == "1" }
    }

    func gridTab() throws -> CGRect {
        guard let frame = try elements().first(where: {
            $0.role == "AXRadioButton" && $0.title == "GRID"
        })?.frame else {
            throw DriverError("The Cortex Control Grid tab is unavailable.")
        }
        return frame
    }

    func presetHeader() async throws -> PresetHeader? {
        guard try isGrid() else { return nil }
        let window = try windowFrame()
        let tab = try gridTab()
        let region = CGRect(
            x: window.minX + window.width * 0.31, y: tab.maxY,
            width: window.width * 0.31, height: tab.height * 0.70
        )
        let title = try await lines(in: region).sorted { $0.frame.minX < $1.frame.minX }
            .map(\.text).joined(separator: " ").trimmingCharacters(in: .whitespaces)
        return Self.parseHeader(title)
    }

    static func parseHeader(_ title: String) -> PresetHeader? {
        guard let match = title.range(of: #"^(?:[1-9]|[12][0-9]|3[0-2])[A-H](?=\s)"#, options: .regularExpression) else {
            return nil
        }
        let slot = String(title[match])
        let name = title[match.upperBound...]
        let dirty = name.contains("*") || name.contains("∗")
        let clean = name.trimmingCharacters(in: CharacterSet(charactersIn: "*∗ "))
        guard !clean.isEmpty else { return nil }
        return PresetHeader(slot: slot, name: clean, dirty: dirty)
    }

    func showGrid() async throws {
        if try isGrid() { return }
        try await key(18, flags: .maskCommand)
        _ = try await wait("Cortex Control Grid could not be opened.") {
            try self.isGrid() ? true : nil
        }
    }

    func requireCalibratedCapture() async throws {
        guard SaveLayout(window: try windowFrame()) != nil else {
            throw DriverError("Save evidence check failed: save.windowSize.")
        }
        let tab = try gridTab()
        let labels = try await lines(in: tab)
        guard labels.contains(where: { normalized($0.text) == "grid" }) else {
            throw DriverError("Screen capture does not match Cortex Control's displayed coordinates.")
        }
    }

    func gridCells() throws -> [[CGRect]] {
        let tab = try gridTab()
        let tree = try elements()
        let candidates = tree.compactMap { element -> CGRect? in
            guard element.role == "AXGroup", let frame = element.frame,
                  frame.minY > tab.maxY, frame.minY < tab.maxY + tab.height * 9,
                  frame.width > tab.height * 1.52, frame.width < tab.height * 2.04,
                  abs(frame.width - frame.height) < 3
            else { return nil }
            return frame
        }
        let byRow = Dictionary(grouping: candidates, by: { Int($0.minY.rounded()) })
        let rows = byRow.sorted { $0.key < $1.key }.compactMap { _, row -> [CGRect]? in
            let unique = row.reduce(into: [CGRect]()) { result, frame in
                if !result.contains(frame) { result.append(frame) }
            }.sorted { $0.minX < $1.minX }
            guard unique.count == 8 else { return nil }
            return unique
        }
        guard rows.count >= 4 else {
            throw DriverError("The Quad Cortex Grid did not expose four rows of eight slots.")
        }
        // Eight 109-point grid cells have matching inner groups. Use the larger row for each.
        var result: [[CGRect]] = []
        for row in rows where result.last.map({
            row[0].minY - $0[0].minY > tab.height
        }) ?? true {
            result.append(row)
        }
        guard result.count == 4 else {
            throw DriverError("Could not identify all four Quad Cortex Grid rows.")
        }
        return result
    }

    func requireRoute(_ rows: [[CGRect]]) throws {
        let first = rows[0]
        let text = try elements().filter {
            guard let frame = $0.frame else { return false }
            return $0.role == "AXStaticText" &&
                (first[0].minY...first[0].maxY).contains(frame.midY)
        }
        func labels(_ test: (CGRect) -> Bool) -> [String] {
            text.compactMap { element -> (CGRect, String)? in
                guard let frame = element.frame, test(frame) else { return nil }
                return (frame, element.valueText)
            }.sorted { $0.0.minY < $1.0.minY }.map(\.1)
        }
        guard labels({ (first[0].minX - 40..<first[0].minX).contains($0.maxX) }) == ["In", "1"],
              labels({ (first[7].maxX..<first[7].maxX + 40).contains($0.minX) }) == ["Multi", "Out"] else {
            throw DriverError("The new Grid is not routed from In 1 to Multi Out.")
        }
    }

    func category(_ category: String) throws -> AXUIElement? {
        try categoryRow(category)?.text
    }

    private func categoryRow(_ category: String) throws -> (text: AXUIElement, preceding: AXUIElement?)? {
        let tree = try elements()
        guard let index = tree.firstIndex(where: {
            $0.role == "AXStaticText" && $0.valueText == category
        }) else { return nil }
        return (tree[index], index > 0 ? tree[index - 1] : nil)
    }

    func ensureCategories() async throws {
        if try category("AMP") != nil && category("CAB") != nil { return }
        try await key(47, flags: .maskCommand)
        _ = try await wait("The Cortex Control device category list could not be opened.") {
            try self.category("AMP") != nil && self.category("CAB") != nil ? true : nil
        }
    }

    func scroll(at point: CGPoint, pixels: Int32) async throws {
        try assertFrontmost("scrolling the model list")
        try assertTarget(point)
        guard CGWarpMouseCursorPosition(point) == .success,
              let event = CGEvent(
                scrollWheelEvent2Source: CGEventSource(stateID: .privateState),
                units: .pixel, wheelCount: 1, wheel1: pixels,
                wheel2: 0, wheel3: 0
              ) else { throw DriverError("Could not scroll the Cortex Control model list.") }
        event.location = point
        event.post(tap: .cghidEventTap)
        try await pause(0.24)
    }

    func selectModel(_ block: RecipeBlock, at cell: CGRect) async throws {
        guard let categoryName = block.category else {
            throw DriverError("Unsupported Cortex Control model \(block.name).")
        }
        try await click(cell.center)
        try await ensureCategories()
        var row = try await wait("The \(categoryName) category was not available.") {
            try self.categoryRow(categoryName)
        }
        let win = try windowFrame()
        let tab = try gridTab()
        let categoryPaneWidth = win.width * 0.245
        func isListHeader(_ frame: CGRect?) -> Bool {
            guard let frame else { return false }
            return frame.height < tab.height * 0.72 && frame.midY < tab.maxY + tab.height
        }
        for attempt in 1...2 {
            if attempt == 2 {
                guard let current = try categoryRow(categoryName) else {
                    throw DriverError("The \(categoryName) category row disappeared before retry.")
                }
                row = current
            }
            guard let frame = row.text.frame, frame.midX.isFinite, frame.midY.isFinite else {
                throw DriverError("The \(categoryName) category row has no visible position for click \(attempt).")
            }
            // Do not click a list header if the first click opened the list late.
            if isListHeader(frame) { break }
            // Cortex Control exposes the category icon and text as a flat pair.
            // Hit testing at the text center returns the preceding row group.
            let rowGroupFrame: CGRect?
            if let group = row.preceding, group.role == "AXGroup",
               let groupFrame = group.frame, groupFrame.contains(frame) {
                rowGroupFrame = groupFrame
            } else {
                rowGroupFrame = nil
            }
            do {
                try await click(frame.center, count: 1, expected: row.text,
                                rowGroupFrame: rowGroupFrame)
            } catch {
                throw DriverError("The \(categoryName) category row click \(attempt) failed: " +
                                  error.localizedDescription)
            }
            let timeout = "The \(categoryName) model list did not open after guarded row click \(attempt)."
            do {
                _ = try await wait(timeout) {
                    isListHeader(try self.category(categoryName)?.frame) ? true : nil
                }
                break
            } catch let error as DriverError where attempt == 1 && error.message == timeout {
                // Only a list-open timeout permits one fresh, guarded row click.
                continue
            }
        }

        let region = CGRect(
            x: win.minX + tab.height * 0.95, y: tab.maxY + tab.height * 1.25,
            width: categoryPaneWidth - tab.height, height: win.maxY - tab.maxY - tab.height * 2.0
        )
        let expected = normalized(block.label)
        var seen = Set<[String]>()
        for _ in 0..<30 {
            let lines = try await self.lines(in: region)
            let matches = lines.filter { normalized($0.text) == expected }
            if matches.count == 1, let line = matches.first {
                try await drag(from: line.frame.center, to: cell.center)
                return
            }
            guard matches.isEmpty else {
                throw DriverError("Multiple visible models match \(block.label).")
            }
            let state = lines.map(\.text)
            guard !state.isEmpty else {
                throw DriverError("The \(categoryName) model names could not be read.")
            }
            if !seen.insert(state).inserted { break }
            try await scroll(at: region.center, pixels: -480)
        }
        throw DriverError("The exact stock model \(block.label) was not found in \(categoryName).")
    }
}

struct SaveDialogIdentity: SaveInputDialog {
    let window: AXUIElement
    let frame: CGRect
    let field: AXUIElement
    let fieldFrame: CGRect
    let cancel: AXUIElement
    let cancelFrame: CGRect
    let save: AXUIElement?
    let saveFrame: CGRect?

    static func == (lhs: SaveDialogIdentity, rhs: SaveDialogIdentity) -> Bool {
        guard CFEqual(lhs.window, rhs.window) && lhs.frame == rhs.frame &&
              CFEqual(lhs.field, rhs.field) && lhs.fieldFrame == rhs.fieldFrame &&
              CFEqual(lhs.cancel, rhs.cancel) && lhs.cancelFrame == rhs.cancelFrame
        else { return false }
        let sameSave: Bool
        switch (lhs.save, rhs.save) {
        case (nil, nil): sameSave = true
        case let (left?, right?): sameSave = CFEqual(left, right)
        default: sameSave = false
        }
        return sameSave && lhs.saveFrame == rhs.saveFrame
    }
}

struct SaveObservation<Dialog: SaveInputDialog> {
    let dialog: Dialog
    let windowID: CGWindowID
    let rows: [SaveSlotEvidence]
    let setlists: [SaveSetlistEvidence]
    let texts: [SaveTextEvidence]
    let titles: [String]
    let fieldValue: String
    let image: SaveDialogImage
}

protocol SaveInputDialog: Equatable {
    associatedtype Element
    var window: Element { get }
    var frame: CGRect { get }
    var field: Element { get }
    var fieldFrame: CGRect { get }
    var cancel: Element { get }
    var cancelFrame: CGRect { get }
}

enum PanelAXValue: Equatable {
    case absent, text(String), number(NSNumber)

    var text: String {
        switch self {
        case .absent: return ""
        case .text(let text): return text
        case .number(let number): return number.stringValue
        }
    }

    init(_ value: CFTypeRef?, role: String) throws {
        guard let value else { self = .absent; return }
        if CFGetTypeID(value) == CFStringGetTypeID(), let text = value as? String {
            self = .text(text)
        } else if role != "AXStaticText", role != "AXTextArea",
                  CFGetTypeID(value) == CFNumberGetTypeID() ||
                    CFGetTypeID(value) == CFBooleanGetTypeID(),
                  let number = value as? NSNumber, number.doubleValue.isFinite {
            self = .number(number)
        } else {
            throw DriverError("Invalid preset panel AX value.")
        }
    }
}

struct SaveElementState: Equatable {
    let frame: CGRect?
    let role: String
    let title: String
    let axValue: PanelAXValue
    var value: String { axValue.text }

    init(frame: CGRect?, role: String, title: String, value: String) {
        self.init(frame: frame, role: role, title: title, axValue: .text(value))
    }

    init(frame: CGRect?, role: String, title: String, axValue: PanelAXValue) {
        self.frame = frame
        self.role = role
        self.title = title
        self.axValue = axValue
    }
}

private struct DeadPanelAXElement: Error {}

private func invalidPanelElement(_ error: AXError) -> Bool {
    error == .illegalArgument || error == .invalidUIElement
}

private func deadPanelRole(_ element: AXUIElement) -> Bool {
    var value: CFTypeRef?
    return invalidPanelElement(AXUIElementCopyAttributeValue(
        element, kAXRoleAttribute as CFString, &value
    ))
}

private func deadPanelAttributeValue(_ value: CFTypeRef) throws -> CFTypeRef? {
    if let error = panelAXError(value), invalidPanelElement(error) { return nil }
    return try panelAttributeValue(value)
}

private func deadPanelAttribute(_ element: AXUIElement, _ key: String) throws -> CFTypeRef? {
    var value: CFTypeRef?
    let error = AXUIElementCopyAttributeValue(element, key as CFString, &value)
    if invalidPanelElement(error) || error == .noValue || error == .attributeUnsupported {
        return nil
    }
    guard error == .success, let value else {
        throw DriverError("Preset panel AX attribute \(key) could not be read (\(error.rawValue)).")
    }
    return try deadPanelAttributeValue(value)
}

private func requireEmptyDeadPanelAttributes(_ attributes: [CFTypeRef?]) throws {
    let error = DriverError("Dead preset panel AX element still has control evidence.")
    guard try (panelText(attributes[0]) ?? "").isEmpty,
          try (panelText(attributes[1]) ?? "").isEmpty,
          try panelElements(attributes[4]).isEmpty else { throw error }
    if let position = attributes[2] {
        var point = CGPoint.zero
        guard CFGetTypeID(position) == AXValueGetTypeID(),
              AXValueGetValue(position as! AXValue, .cgPoint, &point),
              point == .zero else { throw error }
    }
    if let dimensions = attributes[3] {
        var size = CGSize.zero
        guard CFGetTypeID(dimensions) == AXValueGetTypeID(),
              AXValueGetValue(dimensions as! AXValue, .cgSize, &size),
              size == .zero else { throw error }
    }
}

private struct PanelAXNode {
    let element: AXUIElement
    let state: SaveElementState
    let children: [AXUIElement]

    init(_ element: AXUIElement, allowDead: Bool = false) throws {
        let keys = [kAXRoleAttribute, kAXTitleAttribute, kAXValueAttribute,
                    kAXPositionAttribute, kAXSizeAttribute, kAXChildrenAttribute]
        var result: CFArray?
        let error = AXUIElementCopyMultipleAttributeValues(element, keys as CFArray, [], &result)
        if allowDead && invalidPanelElement(error) && deadPanelRole(element) {
            // A dead role alone does not prove that the node has no live controls.
            try requireEmptyDeadPanelAttributes(keys.dropFirst().map {
                try deadPanelAttribute(element, $0)
            })
            throw DeadPanelAXElement()
        }
        guard error == .success, let values = result as? [Any], values.count == keys.count else {
            throw DriverError("Could not read the complete preset panel AX node.")
        }
        if allowDead, let roleError = panelAXError(values[0] as CFTypeRef),
           invalidPanelElement(roleError), deadPanelRole(element) {
            try requireEmptyDeadPanelAttributes(values.dropFirst().map {
                try deadPanelAttributeValue($0 as CFTypeRef)
            })
            throw DeadPanelAXElement()
        }
        let attributes = try values.map { try panelAttributeValue($0 as CFTypeRef) }
        guard let role = try panelText(attributes[0]), !role.isEmpty else {
            throw DriverError("Incomplete preset panel AX node.")
        }
        self.element = element
        state = SaveElementState(
            frame: try panelFrame(attributes[3], attributes[4]), role: role,
            title: try panelText(attributes[1]) ?? "",
            axValue: try PanelAXValue(attributes[2], role: role)
        )
        children = try panelElements(attributes[5])
    }
}

struct SaveMouseActions {
    let move: () -> Void
    let down: () -> Void
    let up: () -> Void
}

// Only the AX, clock, capture and event boundaries vary; tests run the real Save As sequence.
@MainActor
protocol SaveInputBackend {
    associatedtype Dialog: SaveInputDialog
    var isFrontmost: Bool { get }
    func windowID(_ element: Dialog.Element) -> CGWindowID?
    func saveDialogIdentity() throws -> Dialog?
    func sameSaveDialog(_ dialog: Dialog) throws -> Bool
    func focusedSaveWindow() throws -> Dialog.Element?
    func readPresetBrowserTree(in window: Dialog.Element) throws -> [SaveElementState]
    func capturePresetBrowserSidebar(
        in window: Dialog.Element, frame: CGRect, windowID: CGWindowID
    ) async throws -> (SaveDialogImage, CGRect, CGWindowID, [String])
    func elementState(_ element: Dialog.Element) throws -> SaveElementState
    func elementFrame(_ element: Dialog.Element) throws -> CGRect?
    func elementValue(_ element: Dialog.Element) throws -> String
    func readableElementValue(_ element: Dialog.Element) throws -> String?
    func elementRole(_ element: Dialog.Element) throws -> String
    func elementChildren(_ element: Dialog.Element) throws -> [Dialog.Element]
    func sameElement(_ lhs: Dialog.Element, _ rhs: Dialog.Element) -> Bool
    func assertTarget(_ point: CGPoint) throws -> Dialog.Element
    func saveSlotRows() async throws -> SaveObservation<Dialog>
    func saveRowElements(_ row: SaveSlotEvidence) throws -> (Dialog.Element, Dialog.Element)?
    func saveBankButton(_ title: String, in region: CGRect) throws -> Dialog.Element?
    func focusedNameField() throws -> Dialog.Element?
    func captureSaveImage(
        in window: Dialog.Element, frame: CGRect, windowID: CGWindowID
    ) async throws -> (SaveDialogImage, CGRect, CGWindowID)
    func prepareSaveMouse(_ point: CGPoint) throws -> SaveMouseActions
    func click(_ point: CGPoint, count: Int) async throws
    func prepareSaveReturn() throws -> () -> Void
    func prepareSaveEscape(foreground: Bool) throws -> () -> Void
    func wait<T>(_ message: String, seconds: Double,
                 _ condition: () async throws -> T?) async throws -> T
    func pause(_ seconds: Double) async throws
    func now() -> UInt64
    func openSaveDialog() async throws
    func type(_ text: String) async throws
}

extension SaveInputBackend {
    func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

    func elementFrame(_ element: Dialog.Element) throws -> CGRect? {
        try elementState(element).frame
    }
    func elementValue(_ element: Dialog.Element) throws -> String {
        try elementState(element).value
    }
    func elementRole(_ element: Dialog.Element) throws -> String {
        try elementState(element).role
    }

    func click(_ point: CGPoint) async throws { try await click(point, count: 1) }

    func sameSaveWindow(_ window: Dialog.Element, frame: CGRect) throws -> Bool {
        guard let focused = try focusedSaveWindow(), sameElement(focused, window),
              try elementFrame(focused) == frame else { return false }
        return true
    }

    func presetBrowserVisible(
        in window: Dialog.Element, frame: CGRect, checks: SaveChecks
    ) throws -> Bool {
        guard checks.check("browser.frontmost", isFrontmost),
              try checks.check("browser.focusedWindow", sameSaveWindow(window, frame: frame))
        else { return false }
        return presetBrowserLayout(try readPresetBrowserTree(in: window), window: frame,
                                   checks: checks)
    }

    func clickSaveElement(
        _ element: Dialog.Element, at point: CGPoint, in dialog: Dialog,
        valid: @escaping () throws -> Bool = { true }
    ) async throws {
        let expected = try elementState(element)
        let checks = SaveChecks()
        guard checks.check("click.initialFrontmost", isFrontmost),
              try checks.check("click.initialDialogIdentity", saveDialogIdentity() == dialog),
              checks.check("click.pointInFrame", expected.frame?.contains(point) == true),
              try checks.check("click.initialHit", sameElement(assertTarget(point), element))
        else { throw checks.error }
        let actions = try prepareSaveMouse(point)
        actions.move()
        try await pause(0.10)
        let checksStarted = now()
        guard try checkedSaveInput(capturedAt: checksStarted, now: now, valid: {
            // All AX dialog and row reads must finish before the final hit and focus proof.
            guard checks.check("click.frontmostAfterMove", self.isFrontmost),
                  try checks.check("click.dialogIdentityAfterMove", self.saveDialogIdentity() == dialog),
                  try checks.check("click.elementStateAfterMove", self.elementState(element) == expected),
                  try checks.check("click.targetEvidence", valid()),
                  try checks.check("click.finalDialogIdentity", self.sameSaveDialog(dialog)),
                  try checks.check("click.finalHit", self.sameElement(self.assertTarget(point), element)),
                  checks.check("click.finalFrontmost", self.isFrontmost)
            else { return false }
            return true
        }, post: {
            actions.down()
            actions.up()
        }) else {
            throw checks.firstFailure == nil
                ? DriverError("Save evidence check failed: click.captureFreshness.") : checks.error
        }
        try await pause(0.13)
    }

    func closeSaveDialog() async throws {
        guard let dialog = try saveDialogIdentity(), try sameSaveDialog(dialog),
              try saveDialogIdentity() == dialog else {
            throw DriverError("The Save As dialog changed unexpectedly.")
        }
        try await clickSaveElement(dialog.cancel, at: dialog.cancelFrame.center, in: dialog)
        let timeout = "The Save As dialog did not close."
        var checks = SaveChecks()
        do {
            let _: Bool = try await wait(timeout, seconds: 4) {
                checks = SaveChecks()
                do {
                    guard try self.presetBrowserVisible(in: dialog.window, frame: dialog.frame,
                                                        checks: checks) else { return nil }
                } catch is DriverError {
                    // AX may be incomplete while Save As is closing. Poll without input;
                    // the full browser proof is still required before Escape.
                    _ = checks.check("browser.completeTree", false)
                    return nil
                }
                // AX can settle before the animation finishes. Require fresh,
                // window-bound sidebar evidence before ending the read-only wait.
                guard let id = self.windowID(dialog.window), id != 0 else {
                    _ = checks.check("browser.windowID", false)
                    return nil
                }
                do {
                    let (_, frame, capturedID, labels) = try await self.capturePresetBrowserSidebar(
                        in: dialog.window, frame: dialog.frame, windowID: id
                    )
                    guard checks.check("browser.sidebarCaptureFrame", frame == dialog.frame),
                          checks.check("browser.sidebarCaptureWindowID", capturedID == id),
                          presetBrowserSidebarLabels(labels, checks: checks) else { return nil }
                } catch is DriverError {
                    _ = checks.check("browser.sidebarCapture", false)
                    return nil
                }
                return true
            }
        } catch let error as DriverError where error.message == timeout {
            throw checks.error
        }
        // Cancel leaves the preset browser open. Never click a slot in that browser.
        guard try sameSaveWindow(dialog.window, frame: dialog.frame) else {
            throw DriverError("The window changed after Cancel.")
        }
        try await dismissPresetBrowser(in: dialog.window, frame: dialog.frame, foreground: true)
    }

    func dismissPresetBrowser(
        in window: Dialog.Element, frame: CGRect, foreground: Bool
    ) async throws {
        guard let layout = SaveLayout(window: frame) else {
            throw DriverError("Save evidence check failed: browser.windowSize.")
        }
        guard let id = windowID(window), id != 0 else {
            throw DriverError("Save evidence check failed: browser.windowID.")
        }
        let checks = SaveChecks()
        guard try presetBrowserVisible(in: window, frame: frame, checks: checks)
        else { throw checks.error }
        let (previous, previousFrame, previousID, labels) = try await capturePresetBrowserSidebar(
            in: window, frame: frame, windowID: id
        )
        guard checks.check("browser.sidebarCaptureFrame", previousFrame == frame),
              checks.check("browser.sidebarCaptureWindowID", previousID == id),
              presetBrowserSidebarLabels(labels, checks: checks)
        else { throw checks.error }
        let postEscape = try prepareSaveEscape(foreground: foreground)
        let checksStarted = now()
        let (fresh, freshFrame, freshID) = try await captureSaveImage(
            in: window, frame: frame, windowID: id
        )
        // Escape intentionally closes the identified preset browser, not Save As.
        guard checks.check("browser.freshCaptureFrame", freshFrame == frame),
              checks.check("browser.freshCaptureWindowID", freshID == id),
              checks.check("browser.sidebarPixelsUnchanged",
                           fresh.samePixels(in: layout.browserSidebar, as: previous)),
              try checkedSaveInput(capturedAt: checksStarted, now: now, valid: {
            try self.presetBrowserVisible(in: window, frame: frame, checks: checks) &&
                checks.check("browser.finalFocusedWindow",
                             self.sameSaveWindow(window, frame: frame)) &&
                checks.check("browser.finalWindowID", self.windowID(window) == id) &&
                checks.check("browser.finalFrontmost", self.isFrontmost)
        }, post: postEscape) else {
            throw checks.firstFailure == nil
                ? DriverError("Save evidence check failed: browser.captureFreshness.") : checks.error
        }
        try await pause(0.13)
    }

    func selectEmptySaveDestination(targetSlot: String) async throws {
        var evidence = try await saveSlotRows()
        if !evidence.rows.contains(where: { $0.slot == targetSlot }) {
            let bankRegion = evidence.image.layout.bankRegion
                .offsetBy(dx: evidence.dialog.frame.minX, dy: evidence.dialog.frame.minY)
            let bankTitle = String(targetSlot.dropLast())
            guard let bank = try saveBankButton(bankTitle, in: bankRegion),
                  let frame = try elementFrame(bank) else {
                throw DriverError("The requested save bank could not be identified.")
            }
            try await clickSaveElement(bank, at: frame.center, in: evidence.dialog) {
                guard let current = try self.saveBankButton(bankTitle, in: bankRegion) else {
                    return false
                }
                return self.sameElement(current, bank)
            }
            let after = try await saveSlotRows()
            guard after.dialog == evidence.dialog, after.windowID == evidence.windowID,
                  after.fieldValue == evidence.fieldValue,
                  after.rows.contains(where: { $0.slot == targetSlot }) else {
                throw DriverError("Save evidence check failed: click.bankSelection.")
            }
            evidence = after
        }
        for attempt in 0..<2 {
            guard let target = exactVacantSlot(evidence.rows, slot: targetSlot),
                  let (label, name) = try saveRowElements(target) else {
                throw DriverError("Independent vacancy evidence is unavailable for the requested slot.")
            }
            let point = target.frame.center
            let hit = try assertTarget(point)
            // Only the precise name or its own measured AX row group is permitted.
            func ownsRow(_ rowLabel: Dialog.Element, _ rowName: Dialog.Element) throws -> Bool {
                if sameElement(hit, rowName) { return true }
                guard try elementRole(hit) == "AXGroup", let frame = try elementFrame(hit),
                      target.frame.insetBy(dx: -8, dy: -2).contains(frame),
                      frame.contains(target.frame) else { return false }
                let children = try elementChildren(hit)
                return children.contains { sameElement($0, rowName) } &&
                    children.contains { sameElement($0, rowLabel) }
            }
            guard try ownsRow(label, name) else {
                throw DriverError("The exact Save As row could not be hit-tested.")
            }
            try await clickSaveElement(hit, at: point, in: evidence.dialog) { [evidence] in
                guard let (currentLabel, currentName) = try self.saveRowElements(target) else {
                    return false
                }
                return try self.sameElement(currentLabel, label) &&
                    self.sameElement(currentName, name) && ownsRow(currentLabel, currentName) &&
                    self.windowID(evidence.dialog.window) == evidence.windowID &&
                    self.readableElementValue(evidence.dialog.field) == evidence.fieldValue
            }
            let after = try await saveSlotRows()
            guard after.dialog == evidence.dialog, after.windowID == evidence.windowID,
                  after.fieldValue == evidence.fieldValue else {
                throw DriverError("Save evidence check failed: click.selectionDialogIdentity.")
            }
            if selectedSaveSlot(after.rows, setlists: after.setlists, slot: targetSlot) {
                return
            }
            // Retry once only when the first click produced no selection or panel change.
            // A different state is not a swallowed click; stop rather than click again.
            guard attempt == 0, selectedMyPresets(after.setlists),
                  after.rows.allSatisfy({ $0.selected == false }),
                  evidence.rows.allSatisfy({ $0.selected == false }),
                  after.texts == evidence.texts, after.titles == evidence.titles,
                  after.image.samePixels(in: evidence.image.layout.slotPanel, as: evidence.image),
                  exactVacantSlot(after.rows, slot: targetSlot) != nil else {
                throw DriverError("The exact empty destination is not independently selected.")
            }
            evidence = after
        }
    }

    func selectedSaveDestination(_ slot: String) async throws -> Bool {
        let evidence = try await saveSlotRows()
        return selectedSaveSlot(evidence.rows, setlists: evidence.setlists, slot: slot)
    }

    func commitSave(
        slot: String, name: String, dialog: Dialog, automaticallySave: Bool = false,
        markPending: () -> Void
    ) async throws {
        let evidence = try await saveSlotRows()
        let checks = SaveChecks()
        guard checks.check("return.observedDialogIdentity", evidence.dialog == dialog),
              selectedSaveSlot(evidence.rows, setlists: evidence.setlists, slot: slot, checks: checks),
              let row = exactVacantSlot(evidence.rows, slot: slot)
        else { throw checks.error }
        guard let (label, nameElement) = try saveRowElements(row) else {
            throw DriverError("Save evidence check failed: return.rowElements.")
        }
        guard let labelFrame = try elementFrame(label), let nameFrame = try elementFrame(nameElement) else {
            throw DriverError("Save evidence check failed: return.rowFrames.")
        }
        guard try checks.check("return.dialogIdentityBeforeCapture", saveDialogIdentity() == dialog)
        else { throw checks.error }
        guard let focus = try focusedNameField() else {
            throw DriverError("Save evidence check failed: return.focusedNameFieldBeforeCapture.")
        }
        guard checks.check("return.focusIdentityBeforeCapture", sameElement(focus, dialog.field)),
              try checks.check("return.nameBeforeCapture", elementValue(focus) == name)
        else { throw checks.error }
        // Slow OCR and AX walks are done. Capture and direct checks share the 200 ms budget.
        let capturedAt = now()
        let (image, frame, id) = try await captureSaveImage(
            in: dialog.window, frame: dialog.frame, windowID: evidence.windowID
        )
        guard checks.check("return.captureFrame", frame == dialog.frame),
              checks.check("return.captureWindowID", id == evidence.windowID)
        else { throw checks.error }
        let postReturn = automaticallySave ? try prepareSaveReturn() : nil
        guard try checkedSaveReturn(
            texts: evidence.texts, buttons: evidence.titles, setlists: evidence.setlists,
            slot: slot, previous: evidence.image, fresh: image, capturedAt: capturedAt,
            now: now, checks: checks, valid: {
                try checks.check("return.finalDialogIdentity", self.sameSaveDialog(dialog)) &&
                    checks.check("return.labelFrame", self.elementFrame(label) == labelFrame) &&
                    checks.check("return.labelValue", self.elementValue(label) == slot) &&
                    checks.check("return.nameFrame", self.elementFrame(nameElement) == nameFrame) &&
                    checks.check("return.nameVacant", self.elementValue(nameElement) == "Unsaved") &&
                    checks.check("return.focusedNameField", self.focusedNameField().map {
                        try checks.check("return.focusIdentity", self.sameElement($0, dialog.field)) &&
                            checks.check("return.focusValue", self.elementValue($0) == name)
                    } == true) &&
                    checks.check("return.finalWindowID", self.windowID(dialog.window) == id) &&
                    checks.check("return.finalFrontmost", self.isFrontmost)
            },
            post: {
                markPending()
                postReturn?()
            }
        ) else { throw checks.error }
        if automaticallySave { try await pause(0.13) }
    }

    func savePreset(
        slot: String, name: String, automaticallySave: Bool = false,
        markPending: () -> Void
    ) async throws {
        try await openSaveDialog()
        try await selectEmptySaveDestination(targetSlot: slot)
        guard let dialog = try saveDialogIdentity(), try readableElementValue(dialog.field) == "" else {
            throw DriverError("Cortex Control did not provide an empty preset name field.")
        }
        let nameFrame = dialog.fieldFrame
        let point = CGPoint(x: nameFrame.midX, y: nameFrame.minY + nameFrame.height * 0.27)
        try await clickSaveElement(dialog.field, at: point, in: dialog)
        guard let focused = try focusedNameField(), sameElement(focused, dialog.field),
              try readableElementValue(focused) == "", try sameSaveDialog(dialog) else {
            throw DriverError("The empty preset name field was not focused.")
        }
        try await type(name)
        try await commitSave(slot: slot, name: name, dialog: dialog,
                             automaticallySave: automaticallySave, markPending: markPending)
    }
}

extension CortexControl: SaveInputBackend {
    func elementState(_ element: AXUIElement) throws -> SaveElementState {
        try PanelAXNode(element).state
    }

    func readableElementValue(_ element: AXUIElement) throws -> String? {
        try panelText(element.panelAttribute(kAXValueAttribute))
    }
    func elementChildren(_ element: AXUIElement) throws -> [AXUIElement] {
        try panelElements(element.panelAttribute(kAXChildrenAttribute))
    }
    func sameElement(_ lhs: AXUIElement, _ rhs: AXUIElement) -> Bool { CFEqual(lhs, rhs) }

    func saveBankButton(_ title: String, in region: CGRect) throws -> AXUIElement? {
        guard let window = try panelWindow(), let frame = try elementFrame(window),
              let layout = SaveLayout(window: frame),
              layout.bankRegion.offsetBy(dx: frame.minX, dy: frame.minY) == region else {
            return nil
        }
        let evidence = try verifiedSaveBanks(readPanelTree(in: window), window: frame,
                                             checks: SaveChecks())
        guard let index = evidence.titles.firstIndex(of: title) else { return nil }
        return evidence.banks[index]
    }

    func captureSaveImage(
        in window: AXUIElement, frame: CGRect, windowID id: CGWindowID
    ) async throws -> (SaveDialogImage, CGRect, CGWindowID) {
        let (shot, capturedFrame, capturedID) = try await screenshot(
            in: window, frame: frame, windowID: id
        )
        guard let image = SaveDialogImage(shot, frame: capturedFrame) else {
            throw DriverError("Save As image is unavailable.")
        }
        return (image, capturedFrame, capturedID)
    }

    func prepareSaveMouse(_ point: CGPoint) throws -> SaveMouseActions {
        try assertFrontmost("moving to the Save As element")
        let source = CGEventSource(stateID: .privateState)
        guard CGWarpMouseCursorPosition(point) == .success else {
            throw DriverError("The pointer could not reach Cortex Control.")
        }
        mouseEventNumber += 1
        func action(_ kind: CGEventType) throws -> () -> Void {
            guard let event = CGEvent(mouseEventSource: source, mouseType: kind,
                                      mouseCursorPosition: point, mouseButton: .left) else {
                throw DriverError("Could not create a Cortex Control mouse event.")
            }
            event.setIntegerValueField(.mouseEventClickState, value: kind == .mouseMoved ? 0 : 1)
            event.setIntegerValueField(.mouseEventNumber, value: mouseEventNumber)
            event.setDoubleValueField(.mouseEventPressure, value: kind == .leftMouseDown ? 1 : 0)
            return { event.post(tap: .cghidEventTap) }
        }
        return try SaveMouseActions(move: action(.mouseMoved), down: action(.leftMouseDown),
                                    up: action(.leftMouseUp))
    }

    func prepareSaveReturn() throws -> () -> Void {
        guard let down = CGEvent(keyboardEventSource: nil, virtualKey: 36, keyDown: true),
              let up = CGEvent(keyboardEventSource: nil, virtualKey: 36, keyDown: false) else {
            throw DriverError("Could not create the Save As Return event.")
        }
        down.flags = []
        up.flags = []
        return {
            down.post(tap: .cghidEventTap)
            up.post(tap: .cghidEventTap)
        }
    }

    func prepareSaveEscape(foreground: Bool) throws -> () -> Void {
        guard let down = CGEvent(keyboardEventSource: nil, virtualKey: 53, keyDown: true),
              let up = CGEvent(keyboardEventSource: nil, virtualKey: 53, keyDown: false) else {
            throw DriverError("Could not create the preset browser Escape event.")
        }
        down.flags = []
        up.flags = []
        return {
            for event in [down, up] {
                if foreground {
                    event.post(tap: .cghidEventTap)
                } else {
                    event.postToPid(self.app.processIdentifier)
                }
            }
        }
    }
}

extension CortexControl {
    fileprivate func panelWindow() throws -> AXUIElement? {
        if let focused = try ax.panelElement(kAXFocusedWindowAttribute) { return focused }
        if let main = try ax.panelElement(kAXMainWindowAttribute) { return main }
        return try panelElements(ax.panelAttribute(kAXWindowsAttribute)).first
    }

    func focusedNameField() throws -> AXUIElement? {
        guard let focused = try ax.panelElement(kAXFocusedUIElementAttribute),
              try elementRole(focused) == "AXTextArea" else { return nil }
        return focused
    }

    func saveDialogIdentity() throws -> SaveDialogIdentity? {
        try readSaveDialogIdentity(requireSave: true)
    }

    private func readSaveDialogIdentity(requireSave: Bool) throws -> SaveDialogIdentity? {
        guard let window = try panelWindow() else { return nil }
        let tree = try readPanelTree(in: window)
        guard let frame = tree.first?.state.frame, !frame.isEmpty else { return nil }
        let buttons = tree.filter { $0.state.role == "AXButton" && $0.state.title == "Cancel" }
        guard buttons.count == 1, let cancel = buttons.first,
              let position = cancel.state.frame, !position.isEmpty else { return nil }
        let fields = tree.filter {
            guard $0.state.role == "AXTextArea", let frame = $0.state.frame,
                  !frame.isEmpty else { return false }
            return saveNameFieldMatches(frame, cancel: position)
        }
        guard fields.count == 1, let field = fields.first, let fieldFrame = field.state.frame
        else { return nil }
        var save: AXUIElement?
        var saveFrame: CGRect?
        if requireSave {
            guard let layout = SaveLayout(window: frame) else { return nil }
            let expected = layout.saveButton.offsetBy(dx: frame.minX, dy: frame.minY)
            let saveButtons = tree.filter {
                $0.state.role == "AXButton" && $0.state.title.isEmpty && $0.state.frame == expected
            }
            guard saveButtons.count == 1, let button = saveButtons.first else { return nil }
            save = button.element
            saveFrame = expected
        }
        return SaveDialogIdentity(window: window, frame: frame, field: field.element,
                                  fieldFrame: fieldFrame, cancel: cancel.element,
                                  cancelFrame: position, save: save, saveFrame: saveFrame)
    }

    func saveNameField() throws -> AXUIElement? {
        try saveDialogIdentity()?.field
    }

    func sameSaveDialog(_ dialog: SaveDialogIdentity) throws -> Bool {
        guard isFrontmost, let window = try panelWindow(), CFEqual(window, dialog.window),
              try elementFrame(window) == dialog.frame,
              let save = dialog.save, let saveFrame = dialog.saveFrame else { return false }
        let field = try elementState(dialog.field)
        let cancel = try elementState(dialog.cancel)
        let button = try elementState(save)
        return field.role == "AXTextArea" && field.frame == dialog.fieldFrame &&
            cancel.role == "AXButton" && cancel.title == "Cancel" &&
            cancel.frame == dialog.cancelFrame && button.role == "AXButton" &&
            button.title.isEmpty && button.frame == saveFrame
    }

    func focusedSaveWindow() throws -> AXUIElement? {
        try ax.panelElement(kAXFocusedWindowAttribute)
    }

    private func readPanelTree(in window: AXUIElement) throws -> [PanelAXNode] {
        var pending = [window]
        var nodes: [PanelAXNode] = []
        while let element = pending.popLast() {
            // The only observed dead node is the final direct window child, after the
            // title-bar controls. Do not compact an unreadable gap in any panel block.
            let trailingChild = pending.isEmpty && nodes.first?.children.last.map {
                CFEqual($0, element)
            } == true
            do {
                let node = try PanelAXNode(element, allowDead: trailingChild)
                nodes.append(node)
                pending.append(contentsOf: node.children.reversed())
            } catch is DeadPanelAXElement {
                guard trailingChild, trailingTitleBar(nodes) else {
                    throw DriverError("Dead AX element outside the calibrated title-bar suffix.")
                }
            }
        }
        return nodes
    }

    private func trailingTitleBar(_ nodes: [PanelAXNode]) -> Bool {
        guard let root = nodes.first, root.state.role == "AXWindow",
              let window = root.state.frame, let layout = SaveLayout(window: window)
        else { return false }
        // Both calibrated window sizes put the native close, zoom and minimize
        // controls after the complete application tree (including the slot list).
        // The unknown final child alternates with the window title, not a panel row.
        func matches(_ node: PanelAXNode, role: String, frame: CGRect) -> Bool {
            let state = node.state
            return state.role == role && state.title.isEmpty && state.value.isEmpty &&
                state.frame == frame.offsetBy(dx: window.minX, dy: window.minY)
        }
        var suffix = nodes[...]
        if let title = suffix.last?.state,
           title.role == "AXStaticText", title.title.isEmpty, title.value == "Cortex Control",
           title.frame == layout.titleFrame.offsetBy(dx: window.minX, dy: window.minY) {
            suffix.removeLast()
        }
        guard let minimize = suffix.popLast(), matches(
            minimize, role: "AXButton", frame: CGRect(x: 30, y: 7, width: 12, height: 14)
        ) else { return false }
        while let group = suffix.last, matches(
            group, role: "AXGroup", frame: CGRect(x: 49, y: 6, width: 14, height: 16)
        ) {
            suffix.removeLast()
        }
        guard let zoom = suffix.popLast(), matches(
            zoom, role: "AXButton", frame: CGRect(x: 50, y: 7, width: 12, height: 14)
        ), let close = suffix.popLast(), matches(
            close, role: "AXButton", frame: CGRect(x: 10, y: 7, width: 12, height: 14)
        ) else { return false }
        // A similarly shaped control inside another subtree is not a native window control.
        return [close, zoom, minimize].allSatisfy { node in
            root.children.contains { CFEqual($0, node.element) }
        }
    }

    func readPresetBrowserTree(in window: AXUIElement) throws -> [SaveElementState] {
        let states = try readPanelTree(in: window).map(\.state)
        guard states.allSatisfy({
            !["AXButton", "AXRadioButton", "AXStaticText", "AXTextArea"].contains($0.role)
                || $0.frame != nil
        }) else {
            throw DriverError("A preset browser AX control has no frame.")
        }
        return states
    }

    func capturePresetBrowserSidebar(
        in window: AXUIElement, frame: CGRect, windowID id: CGWindowID
    ) async throws -> (SaveDialogImage, CGRect, CGWindowID, [String]) {
        let (shot, capturedFrame, capturedID) = try await screenshot(
            in: window, frame: frame, windowID: id
        )
        guard let image = SaveDialogImage(shot, frame: capturedFrame) else {
            throw DriverError("Preset browser image is unavailable.")
        }
        let region = image.layout.browserSidebar.offsetBy(dx: capturedFrame.minX,
                                                           dy: capturedFrame.minY)
        let labels = try recognizedLines(in: region, screenshot: (shot, capturedFrame)).map(\.text)
        return (image, capturedFrame, capturedID, labels)
    }

    private func saveTexts(_ tree: [PanelAXNode], window: CGRect) -> [SaveTextEvidence] {
        tree.compactMap { node in
            let state = node.state
            guard state.role == "AXStaticText", let frame = state.frame, !frame.isEmpty else {
                return nil
            }
            return saveTextEvidence(state.value, frame: frame, window: window)
        }
    }

    private func verifiedSaveBanks(
        _ tree: [PanelAXNode], window: CGRect, checks: SaveChecks
    ) throws -> (banks: [AXUIElement], titles: [String], frames: [CGRect?]) {
        let states = tree.map(\.state)
        let numeric = states.indices.filter {
            states[$0].role == "AXButton" && Int(states[$0].title) != nil
        }
        let indices = savePanelBanks(numeric, window: window, frameAt: { states[$0].frame })
        let banks = indices.map { tree[$0].element }
        let titles = indices.map { states[$0].title }
        let outlines = states.filter { $0.role == "AXOutline" }.compactMap(\.frame)
        var bankFrames: [CGRect?] = []
        guard savePanelLayout(outlines: outlines, titles: titles, frameAt: {
            let frame = states[indices[$0]].frame
            bankFrames.append(frame)
            return frame
        }, window: window, checks: checks),
        checks.check("save.panelBankOrder", panelBankOrder(
            indices, count: states.count, window: window, stateAt: { states[$0] }
        )) else { throw checks.error }
        return (banks, titles, bankFrames)
    }

    func saveSlotRows() async throws -> SaveObservation<SaveDialogIdentity> {
        try assertFrontmost("reading Save As")
        guard try requireConnection() == "Cortex Control v4.1.0" else {
            throw DriverError("Save evidence check failed: save.connectionVersion.")
        }
        guard let dialog = try saveDialogIdentity() else {
            throw DriverError("Save evidence check failed: save.dialogIdentity.")
        }
        guard let id = windowID(dialog.window) else {
            throw DriverError("Save evidence check failed: save.windowID.")
        }
        let window = dialog.frame
        guard let fieldValue = try readableElementValue(dialog.field) else {
            throw DriverError("Save evidence check failed: save.nameFieldValue.")
        }
        guard let save = dialog.save else {
            throw DriverError("Save evidence check failed: save.saveIdentity.")
        }
        let saveState = try elementState(save)
        let tree = try readPanelTree(in: dialog.window)
        let texts = saveTexts(tree, window: window)
        let checks = SaveChecks()
        let (_, titles, bankFrames) = try verifiedSaveBanks(tree, window: window, checks: checks)
        let (pixels, capturedFrame, capturedID) = try await screenshot(
            in: dialog.window, frame: window, windowID: id
        )
        let shot = (pixels, capturedFrame)
        try assertFrontmost("checking Save As")
        let current = try readPanelTree(in: dialog.window)
        guard checks.check("save.captureFrame", shot.1 == window),
              checks.check("save.captureWindowID", capturedID == id),
              try checks.check("save.dialogIdentityAfterCapture", saveDialogIdentity() == dialog),
              try checks.check("save.nameFieldValueAfterCapture",
                           readableElementValue(dialog.field) == fieldValue),
              try checks.check("save.saveControlAfterCapture", elementState(save) == saveState),
              try checks.check("save.connectionVersionAfterCapture",
                               requireConnection() == "Cortex Control v4.1.0"),
              checks.check("save.textsAfterCapture", saveTexts(current, window: window) == texts)
        else { throw checks.error }
        let currentBanks = try verifiedSaveBanks(current, window: window, checks: checks)
        guard checks.check("save.bankTitlesAfterCapture", currentBanks.titles == titles),
              checks.check("save.bankFramesAfterCapture", currentBanks.frames == bankFrames)
        else { throw checks.error }
        let decoded = SaveDialogImage(shot.0, frame: shot.1)
        guard checks.check("save.imageFormat", decoded != nil), let image = decoded,
              let rows = saveRows(texts, buttons: titles, image: image, checks: checks),
              let setlists = try saveSetlistEvidence(image: image, screenshot: shot, checks: checks)
        else { throw checks.error }
        try assertFrontmost("finishing Save As evidence")
        guard try checks.check("save.dialogIdentityAfterOCR", saveDialogIdentity() == dialog),
              try checks.check("save.nameFieldValueAfterOCR",
                           readableElementValue(dialog.field) == fieldValue),
              try checks.check("save.saveControlAfterOCR", elementState(save) == saveState),
              checks.check("save.windowIDAfterOCR", windowID(dialog.window) == id)
        else { throw checks.error }
        let final = try readPanelTree(in: dialog.window)
        guard checks.check("save.textsAfterOCR", saveTexts(final, window: window) == texts)
        else { throw checks.error }
        let finalBanks = try verifiedSaveBanks(final, window: window, checks: checks)
        guard checks.check("save.bankTitlesAfterOCR", finalBanks.titles == titles),
              checks.check("save.bankFramesAfterOCR", finalBanks.frames == bankFrames)
        else { throw checks.error }
        return SaveObservation(dialog: dialog, windowID: id, rows: rows.map { row in
            SaveSlotEvidence(slot: row.slot,
                             frame: row.frame.offsetBy(dx: window.minX, dy: window.minY),
                             selected: row.selected, vacant: row.vacant)
        }, setlists: setlists, texts: texts, titles: titles, fieldValue: fieldValue, image: image)
    }

    func calibrateSaveDialog(output: URL) async throws {
        try assertFrontmost("capturing Save As calibration")
        guard let dialog = try readSaveDialogIdentity(requireSave: false), let id = windowID(dialog.window) else {
            throw DriverError("Open the Save As dialog manually before calibration.")
        }
        let window = dialog.frame
        func coordinates(_ frame: CGRect) -> [CGFloat] {
            [frame.minX, frame.minY, frame.width, frame.height]
        }
        let frames: [[String: Any]] = try readPanelTree(in: dialog.window).map { node in
            let state = node.state
            var entry: [String: Any] = [
                "role": state.role, "title": state.title, "value": state.value,
                "description": try panelText(node.element.panelAttribute(kAXDescriptionAttribute)) ?? "",
            ]
            if let frame = state.frame, !frame.isEmpty {
                entry["frame"] = coordinates(frame.offsetBy(dx: -window.minX, dy: -window.minY))
            }
            return entry
        }
        let (image, frame, capturedID) = try await screenshot(
            in: dialog.window, frame: window, windowID: id
        )
        try assertFrontmost("finishing Save As calibration")
        guard frame == window, capturedID == id, try readSaveDialogIdentity(requireSave: false) == dialog,
              windowID(dialog.window) == id,
              let png = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])
        else { throw DriverError("The calibration dialog changed during capture.") }
        guard !FileManager.default.fileExists(atPath: output.path) else {
            throw DriverError("Use a fresh calibration output directory.")
        }
        let json = try JSONSerialization.data(
            withJSONObject: ["window": coordinates(window), "elements": frames],
            options: [.prettyPrinted, .sortedKeys]
        )
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: false)
        try png.write(to: output.appendingPathComponent("dialog.png"), options: .withoutOverwriting)
        try json.write(to: output.appendingPathComponent("frames.json"), options: .withoutOverwriting)
    }

    func matchingPixels(
        in region: CGRect, screenshot: (CGImage, CGRect),
        matching: (NSColor) -> Bool
    ) -> Int {
        let (image, frame) = screenshot
        let clipped = frame.intersection(region)
        if clipped.isNull { return 0 }
        let scaleX = CGFloat(image.width) / frame.width
        let scaleY = CGFloat(image.height) / frame.height
        let pixelRect = CGRect(
            x: (clipped.minX - frame.minX) * scaleX, y: (clipped.minY - frame.minY) * scaleY,
            width: clipped.width * scaleX, height: clipped.height * scaleY
        )
        guard let crop = image.cropping(to: pixelRect.integral) else { return 0 }
        let bitmap = NSBitmapImageRep(cgImage: crop)
        var count = 0
        for x in stride(from: 0, to: crop.width, by: 2) {
            for y in stride(from: 0, to: crop.height, by: 2) {
                guard let rgb = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB) else {
                    continue
                }
                if matching(rgb) { count += 1 }
            }
        }
        return count
    }

    func verifyBlockCount(_ expected: Int, rows: [[CGRect]]) async throws {
        let image = try await screenshot()
        for (row, cells) in rows.enumerated() {
            for (column, cell) in cells.enumerated() {
                let area = cell.insetBy(dx: cell.width * 0.08, dy: cell.height * 0.08)
                let colored = matchingPixels(in: area, screenshot: image) { rgb in
                    let light = max(rgb.redComponent, rgb.greenComponent, rgb.blueComponent)
                    let dark = min(rgb.redComponent, rgb.greenComponent, rgb.blueComponent)
                    return light > 0.25 && light - dark > 0.14
                }
                guard (colored >= 10) == (row == 0 && column < expected) else {
                    throw DriverError("Unexpected grid contents at row \(row + 1), slot \(column + 1).")
                }
            }
        }
    }

    func openSaveDialog() async throws {
        guard let window = try panelWindow(), let frame = try elementFrame(window),
              SaveLayout(window: frame) != nil else {
            throw DriverError("Save evidence check failed: save.windowSize.")
        }
        guard try readSaveDialogIdentity(requireSave: false) == nil else {
            throw DriverError("Close the existing Save As dialog before proceeding.")
        }
        try await key(1, flags: [.maskCommand, .maskShift], foreground: true)
        _ = try await wait("The Cortex Control Save As dialog did not open.") {
            try self.saveNameField()
        }
    }

    func requireStandardBank() async throws {
        try await openSaveDialog()
        let rows = try await saveSlotRows().rows
        try await closeSaveDialog()
        guard standardBank(rows) else {
            throw DriverError("Cannot prove the standard eight-slot bank display; no MIDI sent.")
        }
    }

    func saveRowElements(_ row: SaveSlotEvidence) throws -> (AXUIElement, AXUIElement)? {
        guard let window = try panelWindow() else { return nil }
        let texts = try readPanelTree(in: window).filter {
            $0.state.role == "AXStaticText" && $0.state.frame.map { !$0.isEmpty } == true
        }
        let labels = texts.enumerated().filter { _, node in
            node.state.value == row.slot && node.state.frame?.minX == row.frame.minX &&
                node.state.frame?.minY == row.frame.minY
        }
        guard labels.count == 1, let (index, label) = labels.first,
              index + 1 < texts.count, let labelFrame = label.state.frame else { return nil }
        let name = texts[index + 1]
        guard name.state.value == "Unsaved", let nameFrame = name.state.frame,
              saveRowFrame(labelFrame, name: nameFrame) == row.frame,
              labelFrame.minY == nameFrame.minY, labelFrame.height == nameFrame.height
        else { return nil }
        return (label.element, name.element)
    }

    func requireEmptyDestinationBeforeEdit(_ slot: String) async throws {
        try await openSaveDialog()
        try await selectEmptySaveDestination(targetSlot: slot)
        guard try await selectedSaveDestination(slot) else {
            throw DriverError("Could not confirm the requested empty destination.")
        }
        try await closeSaveDialog()
    }

    func recall(_ slot: String, target: ApplyTarget) async throws -> PresetHeader {
        guard let previous = try await presetHeader(), !previous.dirty else {
            throw DriverError("Save or discard the current preset edits before recall.")
        }
        try await requireStandardBank()
        guard try await presetHeader() == previous else {
            throw DriverError("The active preset changed during bank scheme verification.")
        }
        try assertFrontmost("recalling the explicit slot")
        var error = [CChar](repeating: 0, count: 4096)
        let status = error.withUnsafeMutableBufferPointer { buffer in
            qc_recall(qc_slot_index(slot), -1, target.allowReference, target.allowedBanks,
                      target.midiUID, buffer.baseAddress, buffer.count)
        }
        guard status == 0 else {
            let detail = error.withUnsafeBufferPointer { String(cString: $0.baseAddress!) }
            throw DriverError(detail.isEmpty ? "Could not recall the explicitly requested slot." : detail)
        }
        return try await wait("Cortex Control did not recall \(slot).", seconds: 7) {
            guard let header = try await self.presetHeader(), header.slot == slot,
                  !header.dirty else { return nil as PresetHeader? }
            return header
        }
    }

    func editorHeader(in rows: [[CGRect]]) throws -> CGRect {
        let win = try windowFrame()
        let tab = try gridTab()
        return CGRect(
            x: rows[0][0].minX - tab.height,
            y: rows[3][0].maxY + tab.height * 0.22,
            width: win.maxX - rows[0][0].minX + tab.height * 0.7,
            height: tab.height * 1.5
        )
    }

    func editorName(_ block: RecipeBlock, rows: [[CGRect]]) async throws -> String? {
        let region = try editorHeader(in: rows)
        let expected = normalized(block.label)
        if let name = try elements().first(where: {
            guard let frame = $0.frame, region.contains(frame.center) else { return false }
            return normalized($0.valueText) == expected || normalized($0.title) == expected
        }) {
            return name.title.isEmpty ? name.valueText : name.title
        }
        for line in try await lines(in: region) {
            if let name = editorLineName(line.text, block: block) { return name }
        }
        return nil
    }

    func sliders(in rows: [[CGRect]]) throws -> [String: AXUIElement] {
        let tree = try elements()
        let win = try windowFrame()
        let tab = try gridTab()
        let editor = CGRect(
            x: rows[0][0].minX - tab.height, y: rows[3][0].maxY,
            width: win.maxX - rows[0][0].minX + tab.height,
            height: win.maxY - rows[3][0].maxY - tab.height * 0.67
        )
        let labels = tree.filter {
            guard let frame = $0.frame, editor.contains(frame.center) else { return false }
            return $0.role == "AXStaticText" && !$0.valueText.isEmpty
        }
        var values: [String: AXUIElement] = [:]
        for slider in tree where slider.role == "AXSlider" {
            guard let frame = slider.frame, editor.contains(frame.center) else { continue }
            var names = [slider.title, slider.descriptionText].filter { !$0.isEmpty }
            if names.isEmpty {
                let closest = labels.compactMap { label -> (CGFloat, String)? in
                    guard let candidate = label.frame,
                          (candidate.minX - 2...candidate.maxX + 2).contains(frame.midX),
                          candidate.midY < frame.midY, frame.midY - candidate.midY < tab.height * 2.1
                    else { return nil }
                    return (abs(candidate.midY - frame.midY), label.valueText)
                }.sorted { $0.0 < $1.0 }
                if let nearest = closest.first { names = [nearest.1] }
            }
            for name in names where values[normalized(name)] == nil {
                values[normalized(name)] = slider
            }
        }
        return values
    }

    func inspectBlock(
        _ block: RecipeBlock, at index: Int, rows: [[CGRect]], apply: Bool
    ) async throws -> AppliedBlock {
        try await click(rows[0][index].center)
        let name = try await wait("The exact model \(block.label) could not be verified in slot \(index + 1).") {
            try await self.editorName(block, rows: rows)
        }
        let sliders = try sliders(in: rows)
        var readBack: [String: Double] = [:]
        for (label, expected) in block.settings.sorted(by: { $0.key < $1.key }) {
            guard let slider = sliders[normalized(label)] else {
                throw DriverError("\(name) did not expose the \(label) knob.")
            }
            if apply {
                try assertFrontmost("setting \(name) \(label)")
                try slider.set(kAXValueAttribute, knobWireValue(expected) as CFString)
            }
            let raw = try await wait("\(name) \(label) did not read back as \(expected).") {
                guard let value = numericValue(slider.valueText), abs(value - expected) < 0.049
                else { return nil as Double? }
                return value
            }
            readBack[label] = raw
        }
        let displayed = sliders.mapValues(\.valueText)
        return AppliedBlock(name: name, settings: readBack, displayed_settings: displayed)
    }

    func reload(_ preset: AppliedPreset, via slot: String, target: ApplyTarget) async throws {
        _ = try await recall(slot, target: target)
        let current = try await recall(preset.slot, target: target)
        guard current.name == preset.name else {
            throw DriverError("Cortex Control did not reopen the requested preset.")
        }
    }

}

func parseMIDIUID(_ value: String) throws -> Int32 {
    guard let uid = Int32(value), uid != 0, String(uid) == value else {
        throw DriverError("Invalid MIDI UID.")
    }
    return uid
}

func preflightMIDIUID(_ arguments: [String]) throws -> Int32? {
    guard arguments.first == "--preflight" else { return nil }
    if arguments.count == 1 { return 0 }
    guard arguments.count == 3, arguments[1] == "--midi-uid" else {
        throw DriverError("Use --preflight with optional --midi-uid UID.")
    }
    return try parseMIDIUID(arguments[2])
}

struct ApplyTarget {
    let slots: [String]
    let verifyVia: String
    let allowReference: Bool
    let allowedBanks: UInt32
    let midiUID: Int32
    let reportLockFD: Int32?

    init(_ arguments: [String]) throws {
        var slots: [String] = []
        var verifyVia: String?
        var allowReference = false
        var allowedBanks: UInt32 = 0
        var midiUID: Int32 = 0
        var reportLockFD: Int32?
        var safetyProtocol = false
        var index = 0
        while index + 1 < arguments.count {
            let value = arguments[index + 1]
            switch arguments[index] {
            case "--slot": slots.append(value)
            case "--verify-via" where verifyVia == nil: verifyVia = value
            case "--safety-protocol" where !safetyProtocol && value == "user-save-v1":
                safetyProtocol = true
            case "--allow-reference" where !allowReference && value == "7A":
                allowReference = true
            case "--allow-bank":
                guard let bank = Int(value), String(bank) == value, (1...6).contains(bank),
                      allowedBanks & (1 << (bank - 1)) == 0 else {
                    throw DriverError("Invalid or repeated --allow-bank N.")
                }
                allowedBanks |= 1 << (bank - 1)
            case "--midi-uid" where midiUID == 0:
                midiUID = try parseMIDIUID(value)
            case "--report-lock-fd" where reportLockFD == nil:
                guard let fd = Int32(value), fd >= 3, String(fd) == value else {
                    throw DriverError("Invalid report lock descriptor.")
                }
                reportLockFD = fd
            default: throw DriverError("Invalid apply options. See --help.")
            }
            index += 2
        }
        guard safetyProtocol else {
            throw DriverError("Require --safety-protocol user-save-v1; rebuild the helper if needed.")
        }
        guard index == arguments.count, !slots.isEmpty,
              Set(slots).count == slots.count, let verifyVia, !slots.contains(verifyVia),
              (slots + [verifyVia]).allSatisfy({
                  qc_slot_index($0) >= 0 && (!qc_reference_index(qc_slot_index($0)) || allowReference)
              }) else {
            throw DriverError("Explicit distinct slots and verification slot are required; 4A and 7A require --allow-reference 7A.")
        }
        guard (slots + [verifyVia]).allSatisfy({
            qc_slot_allowed(qc_slot_index($0), allowReference, allowedBanks)
        }) else {
            throw DriverError("Banks 1-6 require an explicit --allow-bank N for each bank.")
        }
        self.slots = slots
        self.verifyVia = verifyVia
        self.allowReference = allowReference
        self.allowedBanks = allowedBanks
        self.midiUID = midiUID
        self.reportLockFD = reportLockFD
    }
}

func validatedReport(_ path: String, target: ApplyTarget, forApply: Bool = false) throws -> RecipeReport {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    let report = try JSONDecoder().decode(RecipeReport.self, from: data)
    if forApply {
        guard let raw = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw DriverError("Existing or uncertain saves must be reconciled before another apply.")
        }
        if let verified = raw["hardware_verified"] {
            guard CFGetTypeID(verified as CFTypeRef) == CFBooleanGetTypeID(),
                  verified as? Bool == false else {
                throw DriverError("hardware_verified must be a JSON false before apply.")
            }
        }
        if let previous = raw["native_qc"] {
            guard let prior = previous as? [String: Any], prior["status"] as? String == "failed",
                  let presets = prior["presets"] as? [Any], presets.isEmpty,
                  prior["pending_preset"] == nil || prior["pending_preset"] is NSNull else {
                throw DriverError("Existing or uncertain saves must be reconciled before another apply.")
            }
        }
    }
    guard report.channel == "QC", report.assets.count == target.slots.count,
          Set(report.assets.map(\.name)).count == report.assets.count,
          report.assets.allSatisfy({ recipe in
              !recipe.name.isEmpty && devicePresetName(recipe.name).count >= 4 &&
                  recipe.settings_scale == "knob_position_0_to_10" &&
                  (2...8).contains(recipe.blocks.count) && recipe.blocks.allSatisfy {
                      $0.category != nil && $0.settings.values.allSatisfy { value in
                          guard (0...10).contains(value),
                                let sent = numericValue(knobWireValue(value)) else { return false }
                          return abs(sent - value) < 0.049
                      }
                  }
          }) else {
        throw DriverError("The report does not contain supported Quad Cortex recipes for the requested slots.")
    }
    return report
}

func acquireReportLock(_ path: String, inherited: Int32?) throws -> Int32 {
    let report = URL(fileURLWithPath: path).standardizedFileURL
    let lock = report.deletingLastPathComponent().resolvingSymlinksInPath()
        .appendingPathComponent(".\(report.lastPathComponent).qc.lock").path
    let descriptor = inherited ?? open(
        lock, O_CREAT | O_RDWR | O_NOFOLLOW | O_NONBLOCK, S_IRUSR | S_IWUSR
    )
    guard descriptor >= 0 else { throw DriverError("Could not open the generation report lock.") }
    var actual = stat(), named = stat()
    guard fstat(descriptor, &actual) == 0, lstat(lock, &named) == 0,
          actual.st_mode & S_IFMT == S_IFREG, named.st_mode & S_IFMT == S_IFREG,
          actual.st_dev == named.st_dev, actual.st_ino == named.st_ino,
          flock(descriptor, LOCK_EX | LOCK_NB) == 0 else {
        if inherited == nil { close(descriptor) }
        throw DriverError("The generation report lock is unavailable or invalid.")
    }
    // Do not unlock the inherited open-file description; the wrapper still owns it.
    return descriptor
}

@MainActor
func applyReport(
    _ path: String, target: ApplyTarget, automaticallySave: Bool = false
) async -> DriverResult {
    var result = DriverResult()
    do {
        let reportLock = try acquireReportLock(path, inherited: target.reportLockFD)
        defer { close(reportLock) }
        var reportStat = stat()
        guard lstat(path, &reportStat) == 0, reportStat.st_mode & S_IFMT == S_IFREG else {
            throw DriverError("The generation report must be a regular non-symlink file.")
        }
        let report = try validatedReport(path, target: target, forApply: true)

        let lockPath = FileManager.default.temporaryDirectory.appendingPathComponent(
            "music-lab-cortex-driver.lock"
        ).path
        let descriptor = open(lockPath, O_CREAT | O_RDWR | O_NOFOLLOW, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { throw DriverError("Could not open the Cortex Control lock.") }
        defer { close(descriptor) }
        guard flock(descriptor, LOCK_EX | LOCK_NB) == 0 else {
            throw DriverError("Another Music Lab instance is writing to Cortex Control.")
        }
        guard AXIsProcessTrusted(), CGPreflightScreenCaptureAccess(), CGPreflightPostEventAccess()
        else {
            throw DriverError("Grant Accessibility and Screen Recording access for Cortex Control input.")
        }
        CortexControl.initializeWindowServer()
        let cortex = try await CortexControl.open()
        cortex.midiUID = target.midiUID
        try await cortex.activate()
        result.cortex_control_version = try await cortex.wait(
            "Connect the Quad Cortex and wait for Cortex Control to sync.", seconds: 12
        ) {
            try cortex.connectionVersion()
        }
        guard result.cortex_control_version == "Cortex Control v4.1.0" else {
            throw DriverError("Native save requires calibrated Cortex Control v4.1.0.")
        }
        try await cortex.showGrid()
        _ = try cortex.requireConnection()
        try await cortex.requireCalibratedCapture()
        try await cortex.activate()
        _ = try await cortex.wait("Cortex Control's current preset could not be read.") {
            try await cortex.presetHeader()
        }

        for (recipe, slot) in zip(report.assets, target.slots) {
            result.stage = "build"
            guard let current = try await cortex.presetHeader(), !current.dirty else {
                throw DriverError("Save or discard current preset edits before checking the destination.")
            }
            try await cortex.requireEmptyDestinationBeforeEdit(slot)
            _ = try await cortex.recall(target.verifyVia, target: target)
            let blank = try await cortex.recall(slot, target: target)
            guard blank.isEmpty else {
                throw DriverError("The explicitly requested slot is not empty.")
            }
            try await cortex.requireEmptyDestinationBeforeEdit(slot)
            try await cortex.ensureCategories()
            let rows = try cortex.gridCells()
            try cortex.requireRoute(rows)
            try await cortex.verifyBlockCount(0, rows: rows)
            var blocks: [AppliedBlock] = []
            for (index, block) in recipe.blocks.enumerated() {
                guard let current = try await cortex.presetHeader(), current.isEmpty,
                      current.slot == blank.slot else {
                    throw DriverError("The active preset changed while placing blocks.")
                }
                try await cortex.selectModel(block, at: rows[0][index])
                blocks.append(try await cortex.inspectBlock(
                    block, at: index, rows: rows, apply: true
                ))
            }
            try await cortex.verifyBlockCount(recipe.blocks.count, rows: rows)

            result.stage = "save"
            let name = devicePresetName(recipe.name)
            guard let current = try await cortex.presetHeader(), current.isEmpty,
                  current.slot == blank.slot else {
                throw DriverError("The active preset changed before Save As.")
            }
            let preset = AppliedPreset(
                requested_name: recipe.name, name: name, slot: slot, blocks: blocks
            )
            guard let saveWindow = try cortex.panelWindow(),
                  let saveFrame = try cortex.elementFrame(saveWindow), !saveFrame.isEmpty else {
                throw DriverError("The Save As window could not be identified.")
            }
            try await cortex.savePreset(slot: slot, name: name, automaticallySave: automaticallySave) {
                result.pending_preset = preset
            }
            if !automaticallySave {
                result.status = "ready_for_user_save"
                return result
            }
            _ = try await cortex.wait("The save result could not be confirmed in My Presets.", seconds: 7) {
                guard let header = try await cortex.presetHeader(), header.slot == preset.slot,
                      header.name == name, !header.dirty else { return nil as PresetHeader? }
                return header
            }
            result.pending_preset = nil
            result.presets.append(preset)

            result.stage = "verify"
            try await cortex.dismissPresetBrowser(
                in: saveWindow, frame: saveFrame, foreground: false
            )
            try await cortex.showGrid()
            try await cortex.reload(preset, via: target.verifyVia, target: target)
            _ = try cortex.requireConnection()
            let loadedRows = try cortex.gridCells()
            try cortex.requireRoute(loadedRows)
            try await cortex.verifyBlockCount(recipe.blocks.count, rows: loadedRows)
            var recalledBlocks: [AppliedBlock] = []
            for (index, block) in recipe.blocks.enumerated() {
                let recalled = try await cortex.inspectBlock(block, at: index, rows: loadedRows, apply: false)
                guard recalled.displayed_settings == blocks[index].displayed_settings else {
                    throw DriverError("The displayed \(block.label) settings changed after recall.")
                }
                recalledBlocks.append(recalled)
            }
            result.presets[result.presets.count - 1].blocks = recalledBlocks
            result.presets[result.presets.count - 1].verified = true
        }
        result.status = "verified"
    } catch {
        if result.pending_preset != nil {
            result.status = "save_unconfirmed"
        } else if !result.presets.isEmpty {
            result.status = result.presets.allSatisfy(\.verified) ? "partial" : "saved_unverified"
        }
        result.error = error.localizedDescription
    }
    return result
}
