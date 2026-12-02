import AppKit
import ApplicationServices
import Foundation

// The compiled test driver substitutes AX reads, hit testing, focus, event delivery,
// OCR and time. Handles are inert identifiers; no AX reads or events reach the OS.
private var states: [SaveElementState] = []
private var elements: [AXUIElement] = []
private var overrides: [Int: [String: CFTypeRef]] = [:]
private var failures: [Int: [String: AXError]] = [:]
private var appFailures: [String: AXError] = [:]
private var batchFailures: [Int: AXError] = [:]
private var childIndices: [Int: [Int]]?
private var absentValueError: AXError = .attributeUnsupported

private var clock: TimeInterval = 0
private var frontmost = true
private var wrongHit = false
private var wrongHitAfterMove = false
private var loseFocusAfterMove = false
private var categoryHitOverride: Int?
private var categoryHitAfterMove: Int?
private var categoryPoints: [CGPoint] = []
private var releases = 0
private var swallowed = 0
private var modelOpen = false
private var categoryIndex = 0
private var modelLabel = ""
private var modelDrags = 0
private var modelPoint = CGPoint(x: 220, y: 310)

func fakeDate() -> Date { Date(timeIntervalSince1970: clock) }
func fakePause(_ seconds: Double) { clock += seconds }
func fakeFrontmost() -> NSRunningApplication? { frontmost ? .current : nil }
func fakeWarp(_ point: CGPoint) -> CGError { .success }

func fakeAXCopyElementAtPosition(
    _ system: AXUIElement, _ x: Float, _ y: Float, _ result: inout AXUIElement?
) -> AXError {
    let point = CGPoint(x: CGFloat(x), y: CGFloat(y))
    if categoryIndex > 0, states[categoryIndex].frame!.contains(point) {
        result = elements[wrongHit ? 3 : (categoryHitOverride ?? categoryIndex)]
    } else {
        result = elements[0]
    }
    return .success
}

func fakeAXGetPid(_ element: AXUIElement, _ owner: inout pid_t) -> AXError {
    owner = NSRunningApplication.current.processIdentifier
    return .success
}

func fakePost(_ event: CGEvent) {
    let point = event.location
    if states[categoryIndex].frame!.contains(point) {
        if event.type == .mouseMoved && wrongHitAfterMove { wrongHit = true }
        if event.type == .mouseMoved, let hit = categoryHitAfterMove { categoryHitOverride = hit }
        if event.type == .mouseMoved && loseFocusAfterMove { frontmost = false }
        if event.type == .leftMouseDown { categoryPoints.append(point) }
        if event.type == .leftMouseUp {
            releases += 1
            if releases > swallowed {
                modelOpen = true
                let row = states[categoryIndex]
                let window = states[0].frame!
                states[categoryIndex] = SaveElementState(
                    frame: CGRect(x: window.minX + 20, y: window.minY + 115,
                                  width: 290, height: 30),
                    role: row.role, title: row.title, value: row.value
                )
            }
        }
    } else if event.type == .leftMouseDown && point == modelPoint {
        modelDrags += 1
    }
}

func fakePostToPid(_ event: CGEvent, _ pid: pid_t) {
    preconditionFailure("Unexpected PID event in category test")
}

func fakeModelLines() -> [RecognizedLine] {
    precondition(modelOpen)
    return [RecognizedLine(text: modelLabel,
                           frame: CGRect(x: modelPoint.x - 20, y: modelPoint.y - 10,
                                         width: 40, height: 20))]
}

@MainActor
private func categoryClickTests(_ driver: CortexControl) async -> Bool {
    var passed = true
    let models = ["AMP": "Brit 2203", "CAB": "212 Zila Fatboy V30 '02",
                  "OVERDRIVE": "Green 808", "DELAY": "Digital Delay", "REVERB": "Room"]
    for (category, name) in models.sorted(by: { $0.key < $1.key }) {
        for (label, drops, hit, hover, loseFocus, expectedClicks, opens) in [
            ("first click", 0, false, false, false, 1, true),
            ("one swallowed", 1, false, false, false, 2, true),
            ("two swallowed", 2, false, false, false, 2, false),
            ("wrong hit", 0, true, false, false, 0, false),
            ("wrong hit after hover", 0, false, true, false, 0, false),
            ("focus lost after hover", 0, false, false, true, 0, false),
        ] {
            let row = CGRect(x: 100, y: 443, width: 290, height: 40)
            states = [
                SaveElementState(frame: CGRect(x: 80, y: 50, width: 1305, height: 958),
                                 role: "AXWindow", title: "", value: ""),
                SaveElementState(frame: CGRect(x: 80, y: 100, width: 80, height: 60),
                                 role: "AXRadioButton", title: "GRID", value: "1"),
                SaveElementState(frame: row, role: "AXStaticText", title: "", value: category),
            ]
            for other in ["AMP", "CAB"] where other != category {
                states.append(SaveElementState(frame: CGRect(x: 100, y: 370, width: 290, height: 40),
                                               role: "AXStaticText", title: "", value: other))
            }
            elements = states.indices.map { AXUIElementCreateApplication(pid_t(100_000 + $0)) }
            overrides = [:]; failures = [:]; appFailures = [:]; batchFailures = [:]
            childIndices = nil
            clock = 0; frontmost = true; wrongHit = hit; wrongHitAfterMove = hover
            loseFocusAfterMove = loseFocus
            categoryPoints = []; releases = 0; swallowed = drops; modelOpen = false
            categoryIndex = 2; modelLabel = name; modelDrags = 0
            let block = RecipeBlock(name: name, cortex_control_name: nil, settings: [:])
            var error = ""
            do {
                try await driver.selectModel(block, at: CGRect(x: 460, y: 300, width: 100, height: 100))
            } catch let failure { error = failure.localizedDescription }
            let expectedError = drops == 2 ? "model list did not open after guarded row click 2"
                : "category row click 1 failed"
            let correct = categoryPoints == Array(repeating: row.center, count: expectedClicks)
                && releases == expectedClicks && modelOpen == opens && (error.isEmpty == opens)
                && modelDrags == (opens ? 1 : 0)
                && (opens || (error.contains(category) && error.contains(expectedError)))
            print("\(correct ? "PASS" : "FAIL") \(category) \(label): \(categoryPoints), \(error)")
            if !correct { passed = false }
        }
    }
    return passed
}

@MainActor
private func categoryProbeTests(_ driver: CortexControl, fixture: URL) async throws -> Bool {
    let tree = try calibrationTree(fixture.appendingPathComponent("grid-axdump.txt"))
    let probe = try String(contentsOf: fixture.appendingPathComponent("hit-test-probe.txt"),
                           encoding: .utf8).split(separator: "\n")
    var passed = true
    modelPoint = CGPoint(x: 380, y: 310)
    func coordinates(_ field: Substring, separator: Character) -> [CGFloat] {
        field.split(separator: separator).map { CGFloat(Double($0)!) }
    }
    for (category, name, line) in [("AMP", "Brit 2203", 0), ("CAB", "212 Zila Fatboy V30 '02", 2)] {
        let point = coordinates(probe[line].split(separator: " ")[1], separator: ",")
        let fields = probe[line + 1].split(separator: " ")
        let origin = coordinates(fields[4], separator: ",")
        let size = coordinates(fields[5], separator: "x")
        let hitFrame = CGRect(x: origin[0], y: origin[1], width: size[0], height: size[1])
        let row = tree.firstIndex { $0.value == category }!
        let hit = tree.firstIndex { $0.role == fields[2] && $0.frame == hitFrame }!
        let neighbor = tree.firstIndex { $0.value == "NEURAL CAPTURE" }! - 1
        let center = CGPoint(x: point[0], y: point[1])
        precondition(hit == row - 1 && center == tree[row].frame!.center)
        for (label, target, afterMove, drops, opens) in [
            ("observed group", hit, nil, 0, true),
            ("observed group retry", hit, nil, 1, true),
            ("text", row, nil, 0, true),
            ("neighbor group", neighbor, nil, 0, false),
            ("other element", 0, nil, 0, false),
            ("neighbor after hover", hit, neighbor, 0, false),
            ("same-frame group handle", tree.count, nil, 0, true),
            ("same-frame wrong role", tree.count + 1, nil, 0, false),
            ("larger containing group", tree.count + 2, nil, 0, false),
            ("nonadjacent group", tree.count, nil, 0, false),
            ("noncontaining predecessor", hit, nil, 0, false),
        ] as [(String, Int, Int?, Int, Bool)] {
            states = tree + [
                tree[hit],
                SaveElementState(frame: hitFrame, role: "AXButton", title: "", value: ""),
                SaveElementState(frame: hitFrame.insetBy(dx: -1, dy: -1),
                                 role: "AXGroup", title: "", value: ""),
            ]
            if label == "nonadjacent group" {
                states[hit] = states[tree.count + 1]
            }
            if label == "noncontaining predecessor" {
                states[hit] = SaveElementState(frame: tree[row].frame!.insetBy(dx: 1, dy: 1),
                                               role: "AXGroup", title: "", value: "")
            }
            elements = states.indices.map { AXUIElementCreateApplication(pid_t(100_000 + $0)) }
            overrides = [:]; failures = [:]; appFailures = [:]; batchFailures = [:]
            childIndices = nil
            clock = 0; frontmost = true; wrongHit = false; wrongHitAfterMove = false
            loseFocusAfterMove = false; categoryHitOverride = target
            categoryHitAfterMove = afterMove
            categoryPoints = []; releases = 0; swallowed = drops; modelOpen = false
            categoryIndex = row; modelLabel = name; modelDrags = 0
            let block = RecipeBlock(name: name, cortex_control_name: nil, settings: [:])
            var error = ""
            do {
                try await driver.selectModel(block, at: CGRect(x: 702, y: 177, width: 104, height: 104))
            } catch let failure { error = failure.localizedDescription }
            let clicks = opens ? drops + 1 : 0
            let correct = categoryPoints == Array(repeating: center, count: clicks)
                && releases == clicks && modelOpen == opens && (error.isEmpty == opens)
                && modelDrags == (opens ? 1 : 0)
                && (opens || error.contains("category row click 1 failed"))
            print("\(correct ? "PASS" : "FAIL") probe \(category) \(label): \(error)")
            if !correct { passed = false }
        }
    }
    return passed
}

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
    static func main() async throws {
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
        expect("model category guarded clicks", await categoryClickTests(driver))
        expect("attempt 9 category hit probe", try await categoryProbeTests(driver, fixture:
            fixture.deletingLastPathComponent().appendingPathComponent("qc-attempt9-20261202")))
        if failed { exit(1) }
    }
}
