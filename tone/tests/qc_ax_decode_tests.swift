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
private var childIndices: [Int: [Int]]?
private var absentValueError: AXError = .attributeUnsupported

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
        guard !state.value.isEmpty else { return absentValueError }
        result = state.value as CFString
    case kAXPositionAttribute:
        guard var point = state.frame?.origin else { return .noValue }
        result = AXValueCreate(.cgPoint, &point)
    case kAXSizeAttribute:
        guard var size = state.frame?.size else { return .noValue }
        result = AXValueCreate(.cgSize, &size)
    case kAXChildrenAttribute:
        if let childIndices {
            result = (childIndices[index] ?? []).map { elements[$0] } as CFArray
            return .success
        }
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
                childIndices = nil
                absentValueError = .attributeUnsupported
            }
            let prefix = browser ? "browser" : "save"
            reset()
            expect("\(prefix) normal absent attributes", accepted(driver, browser: browser, window: window))
            let dead = SaveElementState(frame: nil, role: "", title: "", value: "")
            for error: AXError in [.illegalArgument, .invalidUIElement] {
                reset(tree.dropLast() + [dead])
                let trailing = elements.count - 1
                failures[trailing] = [kAXRoleAttribute: error]
                expect("\(prefix) trailing dead role \(error.rawValue) accepted",
                       accepted(driver, browser: browser, window: window))
                expect("\(prefix) direct dead control rejected", rejected {
                    _ = try driver.elementState(elements[trailing])
                })
                batchFailures[trailing] = error
                expect("\(prefix) trailing dead batch \(error.rawValue) accepted",
                       accepted(driver, browser: browser, window: window))
                overrides[trailing] = [kAXRoleAttribute: "AXStaticText" as CFString]
                failures[trailing] = [:]
                expect("\(prefix) dead batch without dead role rejected",
                       !accepted(driver, browser: browser, window: window))
                reset(tree.dropLast() + [dead])
                failures[trailing] = [kAXRoleAttribute: error, kAXValueAttribute: .cannotComplete]
                expect("\(prefix) unrelated error on dead node rejected",
                       !accepted(driver, browser: browser, window: window))
                reset(tree + [dead])
                failures[tree.count] = [kAXRoleAttribute: error]
                expect("\(prefix) dead after readable title accepted",
                       accepted(driver, browser: browser, window: window))
                reset(tree.dropLast() + [dead])
                failures[trailing] = [kAXRoleAttribute: error]
                batchFailures[trailing] = .cannotComplete
                expect("\(prefix) other batch failure rejected",
                       !accepted(driver, browser: browser, window: window))
                reset(tree)
                failures[tree.count - 1] = [kAXValueAttribute: error]
                expect("\(prefix) dead value with readable role rejected",
                       !accepted(driver, browser: browser, window: window))
                reset(tree.dropLast(2) + [dead])
                failures[tree.count - 2] = [kAXRoleAttribute: error]
                expect("\(prefix) dead without complete title-bar suffix rejected",
                       !accepted(driver, browser: browser, window: window))
                reset(tree.dropLast() + [dead, dead])
                failures[tree.count - 1] = [kAXRoleAttribute: error]
                failures[tree.count] = [kAXRoleAttribute: error]
                expect("\(prefix) multiple dead children rejected",
                       !accepted(driver, browser: browser, window: window))
                // Insert an extra dead node rather than replacing a bank or row.
                // Dropping it too early would hide the broken contiguous ordering.
                let slot = tree.firstIndex {
                    $0.role == "AXStaticText" && $0.value == "7A"
                }!
                let panel = tree.firstIndex {
                    $0.role == "AXGroup" && $0.frame?.size == CGSize(width: 1071, height: 676)
                }!
                for index in [bank, bank + 1, slot, slot + 1, panel + 1] {
                    var broken = tree
                    broken.insert(dead, at: index)
                    reset(broken)
                    failures[index] = [kAXRoleAttribute: error]
                    expect("\(prefix) interior dead node at \(index) rejected",
                           !accepted(driver, browser: browser, window: window))
                    if !browser {
                        expect("save interior dead node prevents dialog identity", rejected {
                            _ = try driver.saveDialogIdentity()
                        })
                    }
                }
            }
            for batchFails in [false, true] {
                let mode = batchFails ? "direct" : "batch"
                func markDead(_ index: Int, error: AXError = .illegalArgument) {
                    failures[index] = [kAXRoleAttribute: error]
                    if batchFails { batchFailures[index] = error }
                }
                // A readable child must not disappear when only its parent role goes dead.
                let group = SaveElementState(frame: nil, role: "AXGroup", title: "", value: "")
                var controls = [tree[bank]]
                if !browser {
                    controls.append(tree.first { $0.role == "AXButton" && $0.title == "Cancel" }!)
                }
                for control in controls {
                    reset(tree + [group, control])
                    let parent = tree.count
                    childIndices = [0: Array(1...parent), parent: [parent + 1]]
                    func acceptsControlTree() -> Bool {
                        if control.title == "Cancel" {
                            return (try? driver.saveDialogIdentity()) != nil
                        }
                        return accepted(driver, browser: browser, window: window)
                    }
                    expect("\(prefix) readable duplicate \(control.title) rejected",
                           !acceptsControlTree())
                    markDead(parent)
                    expect("\(prefix) \(mode) dead parent of duplicate \(control.title) rejected",
                           !acceptsControlTree())
                }
                if !browser {
                    let cancel = tree.first { $0.role == "AXButton" && $0.title == "Cancel" }!
                    reset(tree + [cancel])
                    markDead(tree.count, error: .invalidUIElement)
                    expect("save \(mode) dead role with readable Cancel rejected", rejected {
                        _ = try driver.saveDialogIdentity()
                    })
                }
                let trailing = tree.count
                for (label, state) in [
                    ("title", SaveElementState(frame: nil, role: "", title: "Cancel", value: "")),
                    ("value", SaveElementState(frame: nil, role: "", title: "", value: "On")),
                    ("position", SaveElementState(frame: CGRect(x: 1, y: 0, width: 0, height: 0),
                                                  role: "", title: "", value: "")),
                    ("size", SaveElementState(frame: CGRect(x: 0, y: 0, width: 1, height: 0),
                                              role: "", title: "", value: ""))
                ] {
                    reset(tree + [state])
                    markDead(trailing)
                    expect("\(prefix) \(mode) dead role with \(label) evidence rejected",
                           !accepted(driver, browser: browser, window: window))
                }
                for key in [kAXTitleAttribute, kAXValueAttribute, kAXPositionAttribute,
                            kAXSizeAttribute, kAXChildrenAttribute] {
                    reset(tree + [dead])
                    markDead(trailing)
                    failures[trailing]?[key] = .cannotComplete
                    expect("\(prefix) \(mode) dead role with \(key) error rejected",
                           !accepted(driver, browser: browser, window: window))
                }
                reset(tree + [dead])
                markDead(trailing)
                overrides[trailing] = [kAXValueAttribute: kCFBooleanFalse]
                expect("\(prefix) \(mode) dead role with Boolean value rejected",
                       !accepted(driver, browser: browser, window: window))
                reset(tree + [dead])
                markDead(trailing)
                overrides[trailing] = [kAXChildrenAttribute: "invalid" as CFString]
                expect("\(prefix) \(mode) dead role with malformed children rejected",
                       !accepted(driver, browser: browser, window: window))
                reset(tree + [
                    SaveElementState(frame: .zero, role: "", title: "", value: "")
                ])
                markDead(trailing)
                overrides[trailing] = [kAXTitleAttribute: "" as CFString,
                                       kAXValueAttribute: "" as CFString,
                                       kAXChildrenAttribute: [] as CFArray]
                expect("\(prefix) \(mode) zero frame and empty attributes accepted",
                       accepted(driver, browser: browser, window: window))
            }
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
        let attempt = fixture.deletingLastPathComponent().appendingPathComponent(
            "qc-attempt7-20261202/dialog-axdump.txt"
        )
        states = try calibrationTree(attempt)
        elements = states.indices.map { AXUIElementCreateApplication(pid_t(100_000 + $0)) }
        overrides = [:]
        failures = [:]
        appFailures = [:]
        batchFailures = [:]
        absentValueError = .noValue
        // Reconstruct the actual AX parent/child order from the dump indentation.
        var parents: [Int] = []
        childIndices = [:]
        let lines = try String(contentsOf: attempt, encoding: .utf8).split(separator: "\n")
        for (index, line) in lines.enumerated() {
            let depth = line.prefix(while: { $0 == " " }).count
            parents = Array(parents.prefix(depth))
            if let parent = parents.last {
                childIndices![parent, default: []].append(index)
            }
            parents.append(index)
        }
        let trailing = states.count - 1
        expect("attempt 7 dead direct window child 404",
               childIndices![0]?.count == 405 && childIndices![0]?.last == trailing)
        let keys = [kAXRoleAttribute, kAXTitleAttribute, kAXValueAttribute,
                    kAXPositionAttribute, kAXSizeAttribute, kAXChildrenAttribute]
        failures[trailing] = Dictionary(uniqueKeysWithValues: keys.map { ($0, .illegalArgument) })
        batchFailures[trailing] = .illegalArgument
        // The probe reports two CFBoolean values and 109 CFStrings in aggregate.
        // The radio buttons are the two binary values in the matching dump.
        for index in states.indices where states[index].role == "AXRadioButton" {
            overrides[index] = [kAXValueAttribute: states[index].value == "1"
                                ? kCFBooleanTrue : kCFBooleanFalse]
        }
        // The aggregate probe does not identify all absent-attribute indices. Exercise
        // both observed absence codes on controls that have no value/children in the dump.
        let bank = states.firstIndex { $0.role == "AXButton" && $0.title == "1" }!
        failures[bank] = [kAXValueAttribute: .attributeUnsupported,
                          kAXChildrenAttribute: .noValue]
        let grid = states.firstIndex { $0.role == "AXRadioButton" && $0.title == "GRID" }!
        expect("attempt 7 CFBoolean AXValue retained",
               try driver.elementState(elements[grid]).value == "1")
        let window = states[0].frame!
        expect("attempt 7 complete Save As dialog identity",
               (try? driver.saveDialogIdentity()) != nil)
        expect("attempt 7 complete bank proof",
               accepted(driver, browser: false, window: window))
        batchFailures[trailing] = nil
        expect("attempt 7 complete Save As identity with per-attribute errors",
               (try? driver.saveDialogIdentity()) != nil)
        expect("attempt 7 complete bank proof with per-attribute errors",
               accepted(driver, browser: false, window: window))
        if failed { exit(1) }
    }
}
