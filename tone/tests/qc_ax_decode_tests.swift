import AppKit
import ApplicationServices
import Foundation

// Only the two AX read functions in the compiled test driver are substituted.
// Handles are inert identifiers; no AX reads, events or device calls reach the OS.
private var states: [SaveElementState] = []
private var elements: [AXUIElement] = []
private var overrides: [Int: [String: CFTypeRef]] = [:]
private var failures: [Int: [String: AXError]] = [:]
private var appFailures: [String: AXError] = [:]
private var batchFailures: [Int: AXError] = [:]

func fakeAXCopyAttributeValue(
    _ element: AXUIElement, _ key: CFString, _ result: inout CFTypeRef?
) -> AXError {
    let attribute = key as String
    guard let index = elements.firstIndex(where: { CFEqual($0, element) }) else {
        if let error = appFailures[attribute] { return error }
        if attribute == kAXFocusedWindowAttribute || attribute == kAXMainWindowAttribute {
            result = elements.first
            return .success
        }
        return .attributeUnsupported
    }
    if let error = failures[index]?[attribute] { return error }
    if let value = overrides[index]?[attribute] {
        result = value
        return .success
    }
    let state = states[index]
    switch attribute {
    case kAXRoleAttribute: result = state.role as CFString
    case kAXTitleAttribute:
        guard !state.title.isEmpty else { return .noValue }
        result = state.title as CFString
    case kAXValueAttribute:
        guard !state.value.isEmpty else { return .attributeUnsupported }
        result = state.value as CFString
    case kAXPositionAttribute:
        guard var point = state.frame?.origin else { return .noValue }
        result = AXValueCreate(.cgPoint, &point)
    case kAXSizeAttribute:
        guard var size = state.frame?.size else { return .noValue }
        result = AXValueCreate(.cgSize, &size)
    case kAXChildrenAttribute:
        guard index == 0 else { return .attributeUnsupported }
        result = Array(elements.dropFirst()) as CFArray
    default: return .attributeUnsupported
    }
    return .success
}

func fakeAXCopyMultipleAttributeValues(
    _ element: AXUIElement, _ keys: CFArray, _ options: AXCopyMultipleAttributeOptions,
    _ result: inout CFArray?
) -> AXError {
    if let index = elements.firstIndex(where: { CFEqual($0, element) }),
       let error = batchFailures[index] { return error }
    let values: [CFTypeRef] = (keys as! [String]).map { key in
        var value: CFTypeRef?
        var error = fakeAXCopyAttributeValue(element, key as CFString, &value)
        if error == .success { return value! }
        return AXValueCreate(.axError, &error)!
    }
    result = values as CFArray
    return .success
}

@MainActor
private func accepted(_ driver: CortexControl, browser: Bool, window: CGRect) -> Bool {
    do {
        if browser {
            return presetBrowserLayout(try driver.readPresetBrowserTree(in: elements[0]),
                                       window: window)
        }
        let region = SaveLayout(window: window)!.bankRegion
            .offsetBy(dx: window.minX, dy: window.minY)
        return try driver.saveBankButton("1", in: region) != nil
    } catch {
        return false
    }
}

@main
struct QCAxDecodeTests {
    @MainActor
    static func main() throws {
        let fixture = URL(fileURLWithPath: CommandLine.arguments[1])
        let driver = CortexControl(app: NSRunningApplication.current)
        var failed = false
        func expect(_ label: String, _ result: Bool) {
            print("\(result ? "PASS" : "FAIL") \(label)")
            if !result { failed = true }
        }
        func rejected(_ read: () throws -> Void) -> Bool {
            do { try read(); return false } catch { return true }
        }
        for browser in [false, true] {
            let tree = try calibrationTree(fixture.appendingPathComponent(
                browser ? "browser-axdump.txt" : "dialog-axdump.txt"
            ), browser: browser)
            let window = tree[0].frame!
            let bank = tree.firstIndex { $0.role == "AXButton" && $0.title == "1" }!
            func reset(_ nodes: [SaveElementState] = tree) {
                states = nodes
                elements = nodes.indices.map { AXUIElementCreateApplication(pid_t(100_000 + $0)) }
                overrides = [:]
                failures = [:]
                appFailures = [:]
                batchFailures = [:]
            }
            let prefix = browser ? "browser" : "save"
            reset()
            expect("\(prefix) normal absent attributes", accepted(driver, browser: browser, window: window))
            let frame = tree[bank].frame!
            // Do not construct a CGRect in the fake result: it normalizes signed dimensions.
            for (sx, sy) in [(-1, 1), (1, -1), (-1, -1)] {
                reset()
                var origin = CGPoint(x: sx < 0 ? frame.maxX : frame.minX,
                                     y: sy < 0 ? frame.maxY : frame.minY)
                var size = CGSize(width: frame.width * CGFloat(sx),
                                  height: frame.height * CGFloat(sy))
                overrides[bank] = [kAXPositionAttribute: AXValueCreate(.cgPoint, &origin)!,
                                   kAXSizeAttribute: AXValueCreate(.cgSize, &size)!]
                expect("\(prefix) negative dimensions \(sx),\(sy) rejected",
                       !accepted(driver, browser: browser, window: window))
            }
            reset()
            var zero = CGSize.zero
            let zeroSize = AXValueCreate(.cgSize, &zero)!
            overrides[bank] = [kAXSizeAttribute: zeroSize]
            expect("\(prefix) zero bank rejected", !accepted(driver, browser: browser, window: window))
            reset()
            let grid = tree.firstIndex { $0.role == "AXRadioButton" && $0.title == "GRID" }!
            overrides[grid] = [kAXSizeAttribute: zeroSize]
            expect("\(prefix) zero grid still allowed", accepted(driver, browser: browser, window: window))

            reset()
            let child = elements[bank + 1]
            overrides[bank] = [kAXChildrenAttribute: [child] as CFArray]
            expect("\(prefix) valid child array", try driver.elementChildren(elements[bank]).count == 1)
            let mixed: [CFTypeRef] = [child, "invalid" as CFString]
            overrides[bank] = [kAXChildrenAttribute: mixed as CFArray]
            expect("\(prefix) mixed children rejected", rejected {
                _ = try driver.elementChildren(elements[bank])
            })
            expect("\(prefix) mixed children in batch rejected", rejected {
                _ = try driver.elementState(elements[bank])
            })
            overrides[bank] = [kAXChildrenAttribute: "invalid" as CFString]
            expect("\(prefix) nonarray children rejected", rejected {
                _ = try driver.elementChildren(elements[bank])
            })
            for error: AXError in [.cannotComplete, .failure] {
                reset(tree + [tree[bank]])
                expect("\(prefix) extra bank rejected", !accepted(driver, browser: browser, window: window))
                failures[tree.count] = [kAXTitleAttribute: error]
                expect("\(prefix) extra title error \(error.rawValue)",
                       !accepted(driver, browser: browser, window: window))
                failures[tree.count] = [kAXRoleAttribute: error]
                expect("\(prefix) extra role error \(error.rawValue)",
                       !accepted(driver, browser: browser, window: window))
                reset()
                overrides[bank] = [kAXValueAttribute: "On" as CFString]
                expect("\(prefix) nonempty value rejected", !accepted(driver, browser: browser, window: window))
                failures[bank] = [kAXValueAttribute: error]
                expect("\(prefix) bank value error \(error.rawValue)",
                       !accepted(driver, browser: browser, window: window))
                reset()
                failures[bank] = [kAXChildrenAttribute: error]
                expect("\(prefix) children error \(error.rawValue)",
                       !accepted(driver, browser: browser, window: window))
                reset()
                batchFailures[bank] = error
                expect("\(prefix) batch error \(error.rawValue)",
                       !accepted(driver, browser: browser, window: window))
            }
            reset()
            overrides[bank] = [kAXValueAttribute: NSNumber(value: 1)]
            expect("\(prefix) numeric value rejected", !accepted(driver, browser: browser, window: window))
            reset()
            overrides[bank] = [kAXValueAttribute: ["invalid"] as CFArray]
            expect("\(prefix) unexpected type rejected", !accepted(driver, browser: browser, window: window))
            if browser {
                reset()
                let grid = tree.firstIndex { $0.role == "AXRadioButton" && $0.title == "GRID" }!
                overrides[grid] = [kAXValueAttribute: NSNumber(value: 1)]
                let decoded = try driver.readPresetBrowserTree(in: elements[0])
                expect("browser numeric value retained", decoded[grid].value == "1")
            } else {
                reset()
                appFailures[kAXFocusedWindowAttribute] = .noValue
                expect("save missing focused window allows main window",
                       accepted(driver, browser: false, window: window))
                appFailures[kAXFocusedWindowAttribute] = .cannotComplete
                expect("save failed focused window does not allow fallback",
                       !accepted(driver, browser: false, window: window))
                reset()
                let cancel = tree.firstIndex { $0.role == "AXButton" && $0.title == "Cancel" }!
                states.append(tree[cancel])
                elements.append(AXUIElementCreateApplication(pid_t(100_000 + tree.count)))
                failures[tree.count] = [kAXTitleAttribute: .cannotComplete]
                do {
                    let dialog = try driver.saveDialogIdentity()
                    expect("save dialog ambiguous title error", dialog == nil)
                } catch {
                    expect("save dialog ambiguous title error", true)
                }
                reset()
                let field = tree.firstIndex {
                    $0.role == "AXTextArea" && $0.frame?.width == 1071
                }!
                overrides[field] = [kAXValueAttribute: "" as CFString]
                expect("save readable empty name", try driver.readableElementValue(elements[field]) == "")
                failures[field] = [kAXValueAttribute: .noValue]
                expect("save absent name is not readable", try driver.readableElementValue(elements[field]) == nil)
                failures[field] = [kAXValueAttribute: .cannotComplete]
                do {
                    _ = try driver.readableElementValue(elements[field])
                    expect("save name read error throws", false)
                } catch {
                    expect("save name read error throws", true)
                }
            }
        }
        if failed { exit(1) }
    }
}
