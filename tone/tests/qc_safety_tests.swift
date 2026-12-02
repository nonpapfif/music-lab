import AppKit
import CoreGraphics
import Foundation

func require(_ condition: Bool, line: UInt = #line) {
    if !condition {
        print("Safety check failed at line \(line)")
        exit(1)
    }
}

func screenshotRows(bank: Int = 7) -> [SaveTextEvidence] {
    Array("ABCDEFGH").enumerated().flatMap { index, letter in
        let y = [484, 525, 567, 609, 651, 693, 734, 776][index]
        let height = [40, 41, 41, 40, 40, 40, 41, 41][index]
        return [
            SaveTextEvidence(text: "\(bank)\(letter)",
                             frame: CGRect(x: 528, y: y, width: 50, height: height)),
            SaveTextEvidence(text: index == 7 ? "Unsaved" : "Saved",
                             frame: CGRect(x: 567, y: y, width: 621, height: height))
        ]
    }
}

func syntheticImage(
    selected: [Int], saved: Set<Int> = [], missingBottom: Bool = false,
    lightPixel: Bool = false, overlapOnly: Bool = false, missingEdge: String? = nil,
    partialNeighbor: Bool = false, changedSetlist: Bool = false, bank: Int = 7,
    overlapBright: Bool = false
) -> SaveDialogImage {
    let width = 1308, height = 960
    var pixels = [UInt8](repeating: 30, count: width * height * 4)
    for i in stride(from: 3, to: pixels.count, by: 4) { pixels[i] = 255 }
    func paint(_ frame: CGRect, color: [UInt8]) {
        let rect = frame.integral
        for y in Int(rect.minY)..<Int(rect.maxY) {
            for x in Int(rect.minX)..<Int(rect.maxX) {
                let offset = (y * width + x) * 4
                pixels.replaceSubrange(offset..<offset + 4, with: color)
            }
        }
    }
    for index in 0..<8 {
        let y = 499 + CGFloat(index) * 41.8
        // Two-digit labels extend into the shared AX columns.
        paint(CGRect(x: 543, y: y, width: bank >= 10 ? 35 : 15, height: 8),
              color: [149, 149, 149, 255])
        let level: UInt8 = index == 7 && !saved.contains(index) ? 149 : 205
        if !(index == 7 && overlapOnly) {
            paint(CGRect(x: 577, y: y, width: 60, height: 8), color: [level, level, level, 255])
        }
    }
    if overlapBright {
        paint(CGRect(x: 570, y: 798, width: 1, height: 1), color: [205, 205, 205, 255])
    }
    if lightPixel {
        paint(CGRect(x: 581, y: 798, width: 1, height: 1), color: [205, 205, 205, 255])
    }
    for index in selected {
        let texts = screenshotRows(bank: bank)
        let row = saveRowFrame(texts[index * 2].frame, name: texts[index * 2 + 1].frame)
        let green: [UInt8] = [50, 255, 88, 255]
        if missingEdge != "top" {
            paint(CGRect(x: row.minX + 1, y: row.minY + 1, width: row.width - 2, height: 1),
                  color: green)
        }
        if !missingBottom && missingEdge != "bottom" {
            paint(CGRect(x: row.minX + 1, y: row.maxY - 2, width: row.width - 2, height: 1),
                  color: green)
        }
        for (edge, x) in [("left", row.minX + 1), ("right", row.maxX - 2)] {
            if missingEdge != edge {
                paint(CGRect(x: x, y: row.minY + 1, width: 1, height: row.height - 2), color: green)
            }
        }
    }
    if changedSetlist {
        paint(CGRect(x: 170, y: 535, width: 30, height: 5), color: [50, 255, 88, 255])
    }
    if partialNeighbor {
        paint(CGRect(x: 600, y: 735, width: 20, height: 1), color: [50, 255, 88, 255])
    }
    let data = Data(pixels)
    let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                        bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                        provider: CGDataProvider(data: data as CFData)!, decode: nil,
                        shouldInterpolate: false, intent: .defaultIntent)!
    return SaveDialogImage(image, frame: CGRect(x: 0, y: 0, width: width, height: height))!
}

struct FakeSaveDialog: SaveInputDialog {
    let window = "window"
    var frame = CGRect(x: 0, y: 0, width: 1308, height: 960)
    let field = "field"
    let fieldFrame = CGRect(x: 118, y: 214, width: 1072, height: 100)
    let cancel = "cancel"
    let cancelFrame = CGRect(x: 970, y: 280, width: 120, height: 34)
    var identity = "Save As"
}

func browserTree() -> [SaveElementState] {
    var tree = [SaveElementState(frame: CGRect(x: 443, y: 28, width: 159, height: 60),
                                 role: "AXRadioButton", title: "GRID", value: "1")]
    tree.append(SaveElementState(frame: CGRect(x: 334, y: 283, width: 185, height: 554),
                                 role: "AXGroup", title: "", value: ""))
    for row in 0..<8 {
        let y = [283, 330, 377, 423, 470, 517, 564, 610][row]
        let height = [46, 45, 45, 46, 45, 45, 45, 46][row]
        tree.append(SaveElementState(frame: CGRect(x: 334, y: y, width: 185, height: height),
                                     role: "AXGroup", title: "", value: ""))
        for col in 0..<4 {
            let frame = CGRect(x: [334, 381, 427, 474][col], y: y,
                               width: col == 2 ? 46 : 45, height: height)
            tree.append(SaveElementState(frame: frame, role: "AXButton",
                                         title: String(row * 4 + col + 1), value: ""))
        }
        for col in 0..<4 {
            let frame = CGRect(x: [349, 395, 442, 489][col], y: y + 34,
                               width: col == 0 ? 15 : 16, height: 4)
            tree.append(SaveElementState(frame: frame, role: "AXButton", title: "", value: ""))
        }
    }
    tree.append(SaveElementState(frame: CGRect(x: 521, y: 283, width: 667, height: 554),
                                 role: "AXGroup", title: "", value: ""))
    tree += screenshotRows().map {
        SaveElementState(frame: $0.frame.offsetBy(dx: 0, dy: -158),
                         role: "AXStaticText", title: "", value: $0.text)
    }
    return tree
}

func badBankGeometry(_ frame: CGRect) -> [SaveElementState] {
    browserTree().map { element in
        guard element.role == "AXButton", Int(element.title) != nil else { return element }
        return SaveElementState(frame: frame, role: element.role,
                                title: element.title, value: element.value)
    }
}

func testBrowserBankGeometry() {
    let window = CGRect(x: 0, y: 0, width: 1308, height: 960)
    require(presetBrowserLayout(browserTree(), window: window))
    require(!presetBrowserLayout(badBankGeometry(CGRect(x: 334, y: 284, width: 0, height: 0)),
                                 window: window))
    require(!presetBrowserLayout(badBankGeometry(CGRect(x: 334, y: 284, width: 44, height: 42)),
                                 window: window))
    var tree = browserTree()
    // Even two individually plausible non-empty frames must not overlap.
    let first = tree.firstIndex { $0.title == "1" }!
    tree[first] = SaveElementState(frame: CGRect(x: 335, y: 283, width: 46, height: 46),
                               role: "AXButton", title: "1", value: "")
    require(presetBrowserLayout(tree, window: window))
    tree[first + 1] = SaveElementState(frame: CGRect(x: 380, y: 283, width: 45, height: 46),
                                      role: "AXButton", title: "2", value: "")
    let overlapChecks = SaveChecks()
    require(!presetBrowserLayout(tree, window: window, checks: overlapChecks))
    require(overlapChecks.firstFailure == "browser.bank.2.nonOverlapping")

    let emptyChecks = SaveChecks()
    require(!presetBrowserLayout(badBankGeometry(.zero), window: window, checks: emptyChecks))
    require(emptyChecks.firstFailure == "browser.bank.1.geometry")
}

func testLazySavePanelFrames() {
    let window = CGRect(x: 0, y: 0, width: 1308, height: 960)
    let outline = CGRect(x: 118, y: 436, width: 216, height: 397)
    let titles = (1...32).map(String.init)
    var reads: [Int] = []
    func frameAt(_ index: Int) -> CGRect? {
        reads.append(index)
        return index == 1 ? nil : CGRect(x: 334, y: 441, width: 45, height: 45)
    }
    require(!savePanelLayout(outlines: [], titles: titles, frameAt: frameAt,
                             window: window, checks: SaveChecks()))
    require(reads.isEmpty)
    require(!savePanelLayout(outlines: [outline], titles: [], frameAt: frameAt,
                             window: window, checks: SaveChecks()))
    require(reads.isEmpty)
    require(!savePanelLayout(outlines: [outline], titles: titles, frameAt: frameAt,
                             window: window, checks: SaveChecks()))
    require(reads == [0, 1])
}

func testRealVolatileSaveTexts() throws {
    let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("fixtures/qc-calibration-20261202c")
    let first = try calibrationTree(fixture.appendingPathComponent("dialog-axdump-1.txt"))
    let second = try calibrationTree(fixture.appendingPathComponent("dialog-axdump-2.txt"))
    let window = first.first!.frame!
    require(window == second.first?.frame)
    func texts(_ tree: [SaveElementState], filtered: Bool = true) -> [SaveTextEvidence] {
        tree.compactMap {
            guard $0.role == "AXStaticText", let frame = $0.frame else { return nil }
            return filtered ? saveTextEvidence($0.value, frame: frame, window: window)
                : SaveTextEvidence(text: $0.value,
                                   frame: frame.offsetBy(dx: -window.minX, dy: -window.minY))
        }
    }
    // The previous comparison rejected the actual two captures.
    require(texts(first, filtered: false) != texts(second, filtered: false))
    require(texts(first) == texts(second))
    for slot in "ABCDEFGH".map({ "7\($0)" }) {
        let label = second.firstIndex {
            $0.role == "AXStaticText" && $0.value == slot &&
                $0.frame?.minX == window.minX + 528 &&
                ($0.frame?.minY ?? 0) >= window.minY + 484
        }!
        for index in [label, label + 1] {
            let original = second[index]
            var changed = second
            changed[index] = SaveElementState(frame: original.frame, role: original.role,
                                              title: original.title, value: "Cortex Control")
            require(texts(first) != texts(changed))
            changed[index] = SaveElementState(frame: original.frame?.offsetBy(dx: 1, dy: 0),
                                              role: original.role, title: original.title,
                                              value: original.value)
            require(texts(first) != texts(changed))
        }
    }
    // An unrelated same-text element is not excluded.
    let title = second.last!
    var movedTitle = second
    movedTitle[movedTitle.count - 1] = SaveElementState(
        frame: title.frame?.offsetBy(dx: 0, dy: 1), role: title.role,
        title: title.title, value: title.value
    )
    require(texts(first) != texts(movedTitle))
}

func testCompactSelectedReceipt() throws {
    let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("fixtures/qc-calibration-20261202d-1305x958")
    let tree = try calibrationTree(fixture.appendingPathComponent("dialog-7h-axdump.txt"))
    let window = tree.first!.frame!
    let bitmap = NSBitmapImageRep(data: try Data(contentsOf:
        fixture.appendingPathComponent("dialog-7h-selected.png")))!
    guard let image = SaveDialogImage(bitmap.cgImage!, frame: window) else {
        require(false)
        return
    }
    let texts = tree.compactMap { state -> SaveTextEvidence? in
        guard state.role == "AXStaticText", let frame = state.frame else { return nil }
        return saveTextEvidence(state.value, frame: frame, window: window)
    }
    let titles = tree.filter { $0.role == "AXButton" && Int($0.title) != nil }.map(\.title)
    let rows = saveRows(texts, buttons: titles, image: image)!
    let setlists = try saveSetlistEvidence(image: image, screenshot: (bitmap.cgImage!, window),
                                          checks: SaveChecks())!
    require(selectedSaveSlot(rows, setlists: setlists, slot: "7H"))
    require(!selectedSaveSlot(rows, setlists: setlists, slot: "7G"))
    for frame in [
        CGRect(x: 0, y: 0, width: 1309, height: 960),
        CGRect(x: 0, y: 0, width: 1307, height: 960),
        CGRect(x: 0, y: 0, width: 1306, height: 958),
        CGRect(x: 0, y: 0, width: 1305, height: 959),
    ] {
        require(SaveLayout(window: frame) == nil)
        require(SaveDialogImage(bitmap.cgImage!, frame: frame) == nil)
        require(!presetBrowserLayout(browserTree(), window: frame))
    }
}

func testSaveStageReceipt() throws {
    let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("fixtures/qc-save-stage-20261202")
    let tree = try calibrationTree(fixture.appendingPathComponent("dialog-axdump.txt"))
    let window = tree.first!.frame!
    let layout = SaveLayout(window: window)!
    let numeric = tree.filter { $0.role == "AXButton" && Int($0.title) != nil }
    let outlines = tree.filter { $0.role == "AXOutline" }.compactMap(\.frame)
    func panel(_ candidates: [SaveElementState], checks: SaveChecks = SaveChecks()) -> Bool {
        let banks = savePanelBanks(candidates, window: window, frameAt: { $0.frame })
        return savePanelLayout(outlines: outlines, titles: banks.map(\.title),
                               frameAt: { banks[$0].frame }, window: window, checks: checks)
    }
    require(numeric.count == 34)
    require(panel(numeric))
    let banks = savePanelBanks(numeric, window: window, frameAt: { $0.frame })
    require(banks.map(\.title) == (1...32).map(String.init))
    require(!panel(numeric + [banks[0]]))
    require(!panel(Array(numeric.dropFirst())))
    let bank = banks[0]
    let partialFrame = bank.frame!.offsetBy(dx: -1, dy: 0)
    for frame in [nil, CGRect.zero, partialFrame] as [CGRect?] {
        let extra = SaveElementState(frame: frame, role: bank.role, title: bank.title,
                                     value: bank.value)
        require(!panel(numeric + [extra]))
    }
    let shifted = SaveElementState(frame: partialFrame, role: bank.role, title: bank.title,
                                   value: bank.value)
    let checks = SaveChecks()
    require(!panel([shifted] + numeric.dropFirst(), checks: checks))
    require(checks.firstFailure == "save.panelBankFrames")

    let cancel = tree.filter { $0.role == "AXButton" && $0.title == "Cancel" }
    require(cancel.count == 1)
    let fields = tree.filter {
        $0.role == "AXTextArea" && $0.frame.map {
            saveNameFieldMatches($0, cancel: cancel[0].frame!)
        } == true
    }
    require(fields.count == 1 && fields[0].value.isEmpty)
    let saveFrame = layout.saveButton.offsetBy(dx: window.minX, dy: window.minY)
    require(tree.filter {
        $0.role == "AXButton" && $0.title.isEmpty && $0.frame == saveFrame
    }.count == 1)

    let bitmap = NSBitmapImageRep(data: try Data(contentsOf:
        fixture.appendingPathComponent("dialog.png")))!
    let image = SaveDialogImage(bitmap.cgImage!, frame: window)!
    let texts = tree.compactMap { state -> SaveTextEvidence? in
        guard state.role == "AXStaticText", let frame = state.frame else { return nil }
        return saveTextEvidence(state.value, frame: frame, window: window)
    }
    let rows = saveRows(texts, buttons: banks.map(\.title), image: image)!
    let setlists = try saveSetlistEvidence(image: image, screenshot: (bitmap.cgImage!, window),
                                          checks: SaveChecks())!
    require(selectedSaveSlot(rows, setlists: setlists, slot: "7H"))
    require(!selectedSaveSlot(rows, setlists: setlists, slot: "7G"))
}

func testWindowCaptureBinding() {
    let frame = CGRect(x: 2035, y: 214, width: 1308, height: 960)
    let a = CaptureWindowBinding(id: 11, pid: 7, frame: frame)
    let b = CaptureWindowBinding(id: 22, pid: 7, frame: frame)
    let otherPID = CaptureWindowBinding(id: 33, pid: 8, frame: frame)
    require(b.uniquelyMatches([b, otherPID]))
    require(!b.uniquelyMatches([a]))
    require(!b.uniquelyMatches([a, b]))
    require(!b.uniquelyMatches([b, a]))
    require(b.canReuse(b, sameAXWindow: true))
    require(!b.canReuse(a, sameAXWindow: true))
    require(!b.canReuse(b, sameAXWindow: false))
    require(!b.canReuse(nil, sameAXWindow: true))
}

@MainActor
final class FakeSaveInput: SaveInputBackend {
    enum ClickFault {
        case none, moved, closed, browser, row, hit, initialHit, otherHit
        case lateFocus, focusAtHit, slowDialog, slowHit
    }
    enum RetryMoveFault { case none, groupChildren, field, windowID, unreadableField }
    enum ReturnFault { case none, selection, vacancy, focus, slowCapture }
    enum EscapeFault { case none, window, swapped, reopened, partial, lateFocus, slow }
    var dialog = FakeSaveDialog()
    // The archived browser (screen5.png) puts 8C at the former Save As 7H point.
    let browser8CFrame = CGRect(x: 528, y: 787, width: 650, height: 40)
    let texts = screenshotRows()
    let buttons = (1...32).map(String.init)
    let setlists = [SaveSetlistEvidence(name: "My Presets", frame: .zero, selected: true)]
    let selectedImage = syntheticImage(selected: [7])
    let unselectedImage = syntheticImage(selected: [])
    let changedImage = syntheticImage(selected: [6])
    var open = true
    var frontmost = true
    var selected = false
    var swallowedRowClicks = 0
    var wrongRowSelection = false
    var changeFieldOnRowClick = false
    var changeWindowIDOnRowClick = false
    var retryMoveFault: RetryMoveFault = .none
    var rowGroupHit = false
    var rowGroupChildren = ["label", "name"]
    var fieldReadable = true
    var bankChangesOnMove = false
    var browserClicks = 0
    var focused: String?
    var fieldValue = ""
    var rowLabel = "7H"
    var clock: UInt64 = 100
    var moves = 0
    var clicks = 0
    var releases = 0
    var clickedPoint: CGPoint?
    var cancelSticks = false
    var closeChecks = 0
    var escapes: [Bool] = []
    var returns = 0
    var returnPreparations = 0
    var captures = 0
    var pending = 0
    var trace: [String] = []
    var clickFault: ClickFault = .none
    var returnFault: ReturnFault = .none
    var escapeFault: EscapeFault = .none
    var escapePrepared = false
    var focusedWindowID = "window"
    var browserEvidence: [SaveElementState]? = browserTree()
    var closingImages: [CGImage] = []
    var browserImage: CGImage?
    var unreadableBrowserReads = 0
    var sidebarCaptures = 0
    var browserLabels = ["Search", "Recent", "Favorites", "PRESETS", "My Presets"]
    var escapeAge: UInt64 = 0
    var changedBrowserImage = false
    var intendedWindowID: CGWindowID = 22
    var previousCaptureID: CGWindowID?
    var freshCaptureID: CGWindowID?
    var changedWindowID = false

    var isFrontmost: Bool {
        trace.append("frontmost")
        return frontmost
    }

    func now() -> UInt64 {
        trace.append("clock")
        return clock
    }

    func saveDialogIdentity() throws -> FakeSaveDialog? {
        trace.append("dialog")
        guard open else { return nil }
        var current = dialog
        if moves > 0 && clickFault == .moved { current.identity = "moved" }
        return current
    }

    func sameSaveDialog(_ dialog: FakeSaveDialog) -> Bool {
        trace.append("dialog AX reads")
        let same = open && dialog == self.dialog
        // Reproduce focus lost during a dialog read that itself still returns true.
        if moves > 0 && clickFault == .lateFocus { frontmost = false }
        if moves > 0 && clickFault == .slowDialog { clock += 391_000_000 }
        return same
    }

    func focusedSaveWindow() -> String? {
        trace.append("window AX")
        if escapePrepared {
            if escapeFault == .window { return "other window" }
            if escapeFault == .lateFocus { frontmost = false }
        }
        return focusedWindowID
    }

    func windowID(_ element: String) -> CGWindowID? {
        intendedWindowID
    }

    func readPresetBrowserTree(in window: String) throws -> [SaveElementState] {
        trace.append("closed AX")
        closeChecks += 1
        if unreadableBrowserReads > 0 {
            unreadableBrowserReads -= 1
            throw DriverError("Could not read the complete preset browser AX tree.")
        }
        if escapePrepared && escapeFault == .reopened { open = true }
        guard let evidence = browserEvidence else {
            throw DriverError("Fake AX read failed.")
        }
        if escapePrepared {
            if escapeFault == .swapped { focusedWindowID = "other window" }
            if changedWindowID { intendedWindowID = 11 }
            clock += escapeAge
            if escapeFault == .slow { clock += 200_000_001 }
            if escapeFault == .partial { return Array(evidence.prefix(1)) }
        }
        if open {
            // A still-open Save As with an unreadable Cancel title and otherwise
            // plausible GRID/button/row evidence. The button frame remains visible.
            return evidence + [SaveElementState(frame: dialog.cancelFrame, role: "AXButton",
                                                title: "", value: "")]
        }
        return evidence
    }

    func capturePresetBrowserSidebar(
        in window: String, frame: CGRect, windowID: CGWindowID
    ) async throws -> (SaveDialogImage, CGRect, CGWindowID, [String]) {
        require(window == dialog.window && frame == dialog.frame && windowID == intendedWindowID)
        sidebarCaptures += 1
        if let shot = browserImage {
            let image = SaveDialogImage(shot, frame: frame)!
            let region = image.layout.browserSidebar.offsetBy(dx: frame.minX, dy: frame.minY)
            let labels = try recognizedLines(in: region, screenshot: (shot, frame)).map(\.text)
            return (image, frame, previousCaptureID ?? windowID, labels)
        }
        return (selectedImage, frame, previousCaptureID ?? windowID, browserLabels)
    }

    func elementFrame(_ element: String) -> CGRect? {
        if element == "window" || element == "other window" { return dialog.frame }
        return elementState(element).frame
    }

    func elementState(_ element: String) -> SaveElementState {
        trace.append("element AX")
        switch element {
        case "cancel":
            return SaveElementState(frame: dialog.cancelFrame, role: "AXButton",
                                    title: "Cancel", value: "")
        case "field":
            return SaveElementState(frame: dialog.fieldFrame, role: "AXTextArea",
                                    title: "", value: fieldValue)
        case "bank-8":
            return SaveElementState(frame: CGRect(x: 474, y: 487, width: 45, height: 46),
                                    role: "AXButton", title: "8", value: "")
        case "row-group":
            return SaveElementState(frame: saveRowFrame(texts[14].frame, name: texts[15].frame),
                                    role: "AXGroup", title: "", value: "")
        case "label":
            return SaveElementState(frame: texts[14].frame, role: "AXStaticText",
                                    title: "", value: rowLabel)
        default:
            return SaveElementState(frame: texts[15].frame, role: "AXStaticText",
                                    title: "", value: "Unsaved")
        }
    }

    func readableElementValue(_ element: String) -> String? {
        if element == dialog.field && !fieldReadable { return nil }
        return elementState(element).value
    }

    func elementChildren(_ element: String) -> [String] {
        element == "row-group" ? rowGroupChildren : []
    }
    func sameElement(_ lhs: String, _ rhs: String) -> Bool { lhs == rhs }

    func saveBankButton(_ title: String, in region: CGRect) throws -> String? {
        bankChangesOnMove && title == "8" && moves == 0 ? "bank-8" : nil
    }

    func assertTarget(_ point: CGPoint) throws -> String {
        trace.append("hit")
        if !open && rowLabel == "8C" {
            return browser8CFrame.contains(point) ? "browser-row-8C" : "browser-other"
        }
        if moves > 0 && clickFault == .hit { return "Save button" }
        if moves > 0 && clickFault == .otherHit { return "other Cancel button" }
        if clickFault == .initialHit { return "Save button" }
        if moves > 0 && clickFault == .slowHit { clock += 391_000_000 }
        if moves > 0 && clickFault == .focusAtHit { frontmost = false }
        if bankChangesOnMove, elementState("bank-8").frame?.contains(point) == true {
            return "bank-8"
        }
        if dialog.cancelFrame.contains(point) { return "cancel" }
        return dialog.fieldFrame.contains(point) ? "field" : (rowGroupHit ? "row-group" : "name")
    }

    func saveSlotRows() async throws -> SaveObservation<FakeSaveDialog> {
        trace.append("AX and OCR")
        guard open else { throw DriverError("Fake Save As dialog is closed.") }
        let image = wrongRowSelection && clicks > 0 ? changedImage
            : (selected ? selectedImage : unselectedImage)
        return SaveObservation(dialog: dialog, windowID: intendedWindowID,
                               rows: saveRows(texts, buttons: buttons, image: image)!,
                               setlists: setlists, texts: texts, titles: buttons, fieldValue: fieldValue,
                               image: image)
    }

    func saveRowElements(_ row: SaveSlotEvidence) throws -> (String, String)? {
        trace.append("row AX")
        return row.slot == rowLabel ? ("label", "name") : nil
    }

    func focusedNameField() -> String? { focused }

    func captureSaveImage(
        in window: String, frame: CGRect, windowID: CGWindowID
    ) async throws -> (SaveDialogImage, CGRect, CGWindowID) {
        require(window == dialog.window && frame == dialog.frame && windowID == intendedWindowID)
        trace.append("fresh capture")
        captures += 1
        let id = freshCaptureID ?? windowID
        if escapePrepared, let shot = browserImage {
            return (SaveDialogImage(shot, frame: frame)!, frame, id)
        }
        if escapePrepared && changedBrowserImage {
            return (syntheticImage(selected: [7], changedSetlist: true), frame, id)
        }
        switch returnFault {
        case .selection:
            return (changedImage, frame, id)
        case .vacancy:
            return (syntheticImage(selected: [7], saved: [7]), frame, id)
        case .focus:
            frontmost = false
            focused = nil
        case .slowCapture:
            clock += saveInputMaxAge + 1
        case .none:
            break
        }
        return (selectedImage, frame, id)
    }

    func prepareSaveMouse(_ point: CGPoint) throws -> SaveMouseActions {
        SaveMouseActions(move: { self.moves += 1 }, down: {
            self.trace.append("down")
            self.clicks += 1
            self.clickedPoint = point
            if !self.open && self.rowLabel == "8C" && self.browser8CFrame.contains(point) {
                self.browserClicks += 1
            }
            if self.dialog.cancelFrame.contains(point) {
                if !self.cancelSticks { self.open = false }
            } else if self.dialog.fieldFrame.contains(point) { self.focused = "field" }
            else {
                if self.changeFieldOnRowClick { self.fieldValue = "Changed name" }
                if self.changeWindowIDOnRowClick { self.intendedWindowID = 33 }
                if self.swallowedRowClicks > 0 { self.swallowedRowClicks -= 1 }
                else { self.selected = true }
            }
        }, up: { self.releases += 1 })
    }

    func prepareSaveReturn() throws -> () -> Void {
        returnPreparations += 1
        return { self.trace.append("return"); self.returns += 1 }
    }

    func prepareSaveEscape(foreground: Bool) throws -> () -> Void {
        escapePrepared = true
        return {
            self.trace.append("escape")
            self.escapes.append(foreground)
        }
    }

    func wait<T>(_ message: String, seconds: Double,
                 _ condition: () async throws -> T?) async throws -> T {
        require(seconds == 4)
        for _ in 0..<3 {
            if !closingImages.isEmpty { browserImage = closingImages.removeFirst() }
            if let result = try await condition() { return result }
            try await pause(0.16)
        }
        throw DriverError(message)
    }

    func pause(_ seconds: Double) async throws {
        if seconds == 0.16 && closeChecks > 0 {
            require(clicks == 1 && releases == 1 && moves == 1)
            require(escapes.isEmpty && returns == 0 && !escapePrepared && captures == 0)
        }
        if seconds == 0.10 {
            if clickFault == .closed { open = false }
            if clickFault == .browser { open = false; rowLabel = "8C" }
            if clickFault == .row { rowLabel = "8C" }
            if moves == 2 {
                switch retryMoveFault {
                case .groupChildren: rowGroupChildren = ["other-label", "other-name"]
                case .field: fieldValue = "Changed before retry"
                case .windowID: intendedWindowID = 33
                case .unreadableField: fieldReadable = false
                case .none: break
                }
            }
        }
    }

    func openSaveDialog() async throws { open = true }

    // Simulates the ordinary production click's PID/frontmost-only checks.
    // The browser is still the same application, so an unsafe row call can reach 8C.
    func click(_ point: CGPoint, count: Int) async throws {
        guard isFrontmost else { throw DriverError("Fake app lost focus.") }
        _ = try assertTarget(point)
        let actions = try prepareSaveMouse(point)
        for _ in 1...count {
            actions.move()
            try await pause(0.10)
            guard isFrontmost else { throw DriverError("Fake app lost focus.") }
            actions.down()
            try await pause(0.10)
            actions.up()
        }
        try await pause(0.13)
    }

    func type(_ text: String) async throws { fieldValue = text }
}

@MainActor
func testRealCancelInput() async throws {
    for (fault, failure): (FakeSaveInput.ClickFault, String) in [
        (.moved, "click.dialogIdentityAfterMove"), (.closed, "click.dialogIdentityAfterMove"),
        (.browser, "click.dialogIdentityAfterMove"), (.initialHit, "click.initialHit"),
        (.hit, "click.finalHit"), (.otherHit, "click.finalHit"),
        (.lateFocus, "click.finalFrontmost"), (.focusAtHit, "click.finalFrontmost"),
        (.slowDialog, "click.captureFreshness"), (.slowHit, "click.captureFreshness"),
    ] {
        let fake = FakeSaveInput()
        fake.clickFault = fault
        do {
            try await fake.closeSaveDialog()
            require(false)
        } catch {
            require(error.localizedDescription == "Save evidence check failed: \(failure).")
        }
        require(fake.moves == (fault == .initialHit ? 0 : 1))
        require(fake.clicks == 0 && fake.releases == 0 && fake.escapes.isEmpty)
        require(fake.returns == 0 && fake.pending == 0)
    }
    let stuck = FakeSaveInput()
    stuck.cancelSticks = true
    do {
        try await stuck.closeSaveDialog()
        require(false)
    } catch {
        require(error.localizedDescription == "Save evidence check failed: browser.noSaveButtons.")
    }
    require(stuck.open && stuck.closeChecks == 3)
    require(stuck.clicks == 1 && stuck.releases == 1 && stuck.escapes.isEmpty)

    let good = FakeSaveInput()
    try await good.closeSaveDialog()
    require(!good.open && good.clicks == 1 && good.releases == 1)
    require(good.clickedPoint == good.dialog.cancelFrame.center && good.escapes == [true])
    let down = good.trace.firstIndex(of: "down")!
    require(Array(good.trace[(down - 3)..<down]) == ["hit", "frontmost", "clock"])
    require(good.returns == 0 && good.pending == 0)

    // The same guard handles the Escape after a successful save, with the original PID route.
    for fault: FakeSaveInput.EscapeFault in [
        .window, .swapped, .reopened, .partial, .lateFocus, .slow,
    ] {
        let fake = FakeSaveInput()
        fake.open = false
        fake.escapeFault = fault
        do {
            try await fake.dismissPresetBrowser(in: fake.dialog.window, frame: fake.dialog.frame,
                                                foreground: false)
            require(false)
        } catch {
            require(error is DriverError)
        }
        require(fake.escapes.isEmpty && fake.clicks == 0 && fake.returns == 0)
    }
    let saved = FakeSaveInput()
    saved.open = false
    saved.browserLabels = ["Q Search", "Recent", "Favorites", "• PRESETS", "My Presets"]
    try await saved.dismissPresetBrowser(in: saved.dialog.window, frame: saved.dialog.frame,
                                         foreground: false)
    require(saved.escapes == [false] && saved.clicks == 0 && saved.returns == 0)
    let escape = good.trace.firstIndex(of: "escape")!
    require(Array(good.trace[(escape - 3)..<escape]) == ["window AX", "frontmost", "clock"])

    // Exercise real predicate with partial AX evidence on either route, without
    // substituting a Boolean for closure. A differently identified window can
    // occupy precisely the same frame.
    let grid = Array(browserTree().prefix(1))
    let incomplete = browserTree() + [
        SaveElementState(frame: nil, role: "AXButton", title: "", value: ""),
    ]
    for foreground in [true, false] {
        for (previousID, freshID, changed): (CGWindowID?, CGWindowID?, Bool) in [
            (11, 11, false), (11, nil, false), (nil, 11, false), (nil, nil, true),
        ] {
            let fake = FakeSaveInput()
            fake.open = false
            fake.previousCaptureID = previousID
            fake.freshCaptureID = freshID
            fake.changedWindowID = changed
            do {
                try await fake.dismissPresetBrowser(
                    in: fake.dialog.window, frame: fake.dialog.frame, foreground: foreground
                )
                require(false)
            } catch { require(error is DriverError) }
            require(fake.escapes.isEmpty)
        }
        for frame in [CGRect(x: 334, y: 284, width: 0, height: 0),
                      CGRect(x: 334, y: 284, width: 44, height: 42)] {
            let fake = FakeSaveInput()
            fake.open = false
            fake.browserEvidence = badBankGeometry(frame)
            do {
                try await fake.dismissPresetBrowser(
                    in: fake.dialog.window, frame: fake.dialog.frame, foreground: foreground
                )
                require(false)
            } catch { require(error is DriverError) }
            require(fake.escapes.isEmpty)
        }
        for tree: [SaveElementState]? in [nil, grid, Array(browserTree().dropLast()), incomplete] {
            let fake = FakeSaveInput()
            fake.open = false
            fake.browserEvidence = tree
            do {
                try await fake.dismissPresetBrowser(in: fake.dialog.window,
                                                    frame: fake.dialog.frame, foreground: foreground)
                require(false)
            } catch { require(error is DriverError) }
            require(fake.escapes.isEmpty)
        }
        let swapped = FakeSaveInput()
        swapped.open = false
        swapped.focusedWindowID = "other window"
        do {
            try await swapped.dismissPresetBrowser(in: swapped.dialog.window,
                                                   frame: swapped.dialog.frame,
                                                   foreground: foreground)
            require(false)
        } catch { require(error is DriverError) }
        require(swapped.escapes.isEmpty)

        let missingSidebar = FakeSaveInput()
        missingSidebar.open = false
        missingSidebar.browserLabels.removeLast()
        do {
            try await missingSidebar.dismissPresetBrowser(in: missingSidebar.dialog.window,
                                                          frame: missingSidebar.dialog.frame,
                                                          foreground: foreground)
            require(false)
        } catch { require(error is DriverError) }
        require(missingSidebar.escapes.isEmpty)
        let changedSidebar = FakeSaveInput()
        changedSidebar.open = false
        changedSidebar.changedBrowserImage = true
        do {
            try await changedSidebar.dismissPresetBrowser(in: changedSidebar.dialog.window,
                                                          frame: changedSidebar.dialog.frame,
                                                          foreground: foreground)
            require(false)
        } catch { require(error is DriverError) }
        require(changedSidebar.escapes.isEmpty)

        for (age, accepted): (UInt64, Bool) in [(199_999_999, true), (200_000_000, true),
                                               (200_000_001, false), (299_999_999, false)] {
            let fake = FakeSaveInput()
            fake.open = false
            fake.escapeAge = age
            do {
                try await fake.dismissPresetBrowser(in: fake.dialog.window,
                                                    frame: fake.dialog.frame, foreground: foreground)
                require(accepted)
            } catch { require(!accepted && error is DriverError) }
            require(fake.escapes == (accepted ? [foreground] : []))
        }
    }
}

@MainActor
func testRealCloseAnimation() async throws {
    let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("fixtures/qc-close-animation-20261202")
    let tree = try calibrationTree(fixture.appendingPathComponent("browser-now-axdump.txt"),
                                   browser: true)
    let window = tree.first!.frame!
    func shot(_ name: String) throws -> CGImage {
        NSBitmapImageRep(data: try Data(contentsOf: fixture.appendingPathComponent(name)))!.cgImage!
    }
    let transition = try shot("after-apply.png")
    let settled = try shot("now.png")
    let before = SaveDialogImage(transition, frame: window)!
    let after = SaveDialogImage(settled, frame: window)!
    require(!before.samePixels(in: after.layout.browserSidebar, as: after))
    require(presetBrowserLayout(tree, window: window))
    let calibration = fixture.deletingLastPathComponent()
        .appendingPathComponent("qc-calibration-20261202d-1305x958/browser-axdump.txt")
    let earlier = try calibrationTree(calibration, browser: true)
    require(earlier != tree)
    let normalized = normalizedBrowserTree(tree, window: window)
    require(normalizedBrowserTree(earlier, window: window) == normalized)
    let groupFrame = CGRect(x: 349, y: 36, width: 14, height: 16)
    for state in [
        SaveElementState(frame: groupFrame.offsetBy(dx: 1, dy: 0), role: "AXGroup",
                         title: "", value: ""),
        SaveElementState(frame: groupFrame, role: "AXButton", title: "", value: ""),
        SaveElementState(frame: groupFrame, role: "AXGroup", title: "Other", value: ""),
        SaveElementState(frame: groupFrame, role: "AXGroup", title: "", value: "Other"),
    ] {
        require(normalizedBrowserTree(tree + [state], window: window) == normalized + [state])
    }

    // No complete AX dump was available during the photographed transition.
    // Replay the observed read failure, then the actual settled AX and pixels.
    for readable in [true, false] {
        let fake = FakeSaveInput()
        fake.dialog.frame = window
        fake.browserEvidence = tree
        fake.closingImages = readable ? [transition, settled] : [transition, transition, transition]
        fake.unreadableBrowserReads = readable ? 1 : 3
        do {
            try await fake.closeSaveDialog()
            require(readable)
        } catch {
            require(!readable && error.localizedDescription ==
                    "Save evidence check failed: browser.completeTree.")
        }
        require(fake.clicks == 1 && fake.releases == 1 && fake.returns == 0)
        require(fake.closeChecks == (readable ? 4 : 3))
        require(fake.sidebarCaptures == (readable ? 2 : 0))
        require(fake.escapes == (readable ? [true] : []))
        require(fake.escapePrepared == readable)
    }

    // AX can recover while the sidebar is still moving. Do not leave the close
    // wait until the OCR evidence also identifies the settled browser.
    for settles in [true, false] {
        let fake = FakeSaveInput()
        fake.dialog.frame = window
        fake.browserEvidence = tree
        fake.closingImages = [transition, transition, settles ? settled : transition]
        fake.unreadableBrowserReads = 1
        do {
            try await fake.closeSaveDialog()
            require(settles)
        } catch {
            require(!settles && error.localizedDescription ==
                    "Save evidence check failed: browser.sidebar.PRESETS.")
        }
        require(fake.closeChecks == (settles ? 5 : 3))
        require(fake.sidebarCaptures == (settles ? 3 : 2))
        require(fake.closingImages.isEmpty)
        require(fake.clicks == 1 && fake.releases == 1 && fake.returns == 0)
        require(fake.escapes == (settles ? [true] : []))
        require(fake.escapePrepared == settles)
    }

    let wrongWindow = FakeSaveInput()
    wrongWindow.previousCaptureID = 11
    do {
        try await wrongWindow.closeSaveDialog()
        require(false)
    } catch {
        require(error.localizedDescription ==
                "Save evidence check failed: browser.sidebarCaptureWindowID.")
    }
    require(wrongWindow.closeChecks == 3 && wrongWindow.sidebarCaptures == 3)
    require(wrongWindow.escapes.isEmpty && !wrongWindow.escapePrepared)
}

@MainActor
func testBrowserWithCabEditor() async throws {
    let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("fixtures/qc-save-stage-20261202")
    let tree = try calibrationTree(fixture.appendingPathComponent("browser-axdump.txt"),
                                   browser: true)
    let window = tree.first!.frame!
    let numeric = tree.filter { $0.role == "AXButton" && Int($0.title) != nil }
    require(numeric.count == 34)
    require(presetBrowserLayout(tree, window: window))

    let first = tree.firstIndex { $0.role == "AXButton" && $0.title == "1" }!
    let bank = tree[first]
    var missing = tree
    missing.remove(at: first)
    let missingChecks = SaveChecks()
    require(!presetBrowserLayout(missing, window: window, checks: missingChecks))
    require(missingChecks.firstFailure == "browser.bankTitles")
    for frame in [bank.frame, bank.frame!.offsetBy(dx: -4, dy: 0), .zero, nil] as [CGRect?] {
        let extra = SaveElementState(frame: frame, role: bank.role, title: bank.title,
                                     value: bank.value)
        require(!presetBrowserLayout(tree + [extra], window: window))
    }
    var shifted = tree
    shifted[first] = SaveElementState(frame: bank.frame!.offsetBy(dx: -4, dy: 0),
                                      role: bank.role, title: bank.title, value: bank.value)
    let shiftedChecks = SaveChecks()
    require(!presetBrowserLayout(shifted, window: window, checks: shiftedChecks))
    require(shiftedChecks.firstFailure == "browser.bank.1.geometry")

    let shot = try Data(contentsOf: fixture.appendingPathComponent("after-cancel.png"))
    // Run both the Cancel and post-Return dismissal paths against the actual
    // settled browser evidence, with no real AX queries or posted input.
    for foreground in [true, false] {
        let fake = FakeSaveInput()
        fake.dialog.frame = window
        fake.browserEvidence = tree
        fake.browserImage = NSBitmapImageRep(data: shot)!.cgImage!
        if foreground {
            try await fake.closeSaveDialog()
            require(fake.clicks == 1 && fake.releases == 1)
        } else {
            fake.open = false
            try await fake.dismissPresetBrowser(in: fake.dialog.window, frame: window,
                                                foreground: false)
            require(fake.clicks == 0 && fake.releases == 0)
        }
        require(fake.escapes == [foreground] && fake.returns == 0)
    }
}

@MainActor
func testRealRowSelectionRejectsBrowser() async throws {
    let fake = FakeSaveInput()
    fake.clickFault = .browser
    let row = exactVacantSlot(try await fake.saveSlotRows().rows, slot: "7H")!
    // Start in Save As; after mouseMoved the browser replaces its 7H row with 8C.
    require(fake.browser8CFrame.contains(row.frame.center))
    require(try fake.assertTarget(row.frame.center) == "name")
    do {
        try await fake.selectEmptySaveDestination(targetSlot: "7H")
        require(false)
    } catch {
        require(error is DriverError)
    }
    require(fake.moves == 1 && !fake.open && fake.rowLabel == "8C")
    require(try fake.assertTarget(row.frame.center) == "browser-row-8C")
    if fake.browserClicks != 0 { print("Unexpected fake mouseDown on browser 8C.") }
    require(fake.clicks == 0 && fake.releases == 0 && fake.browserClicks == 0)
    require(fake.returns == 0 && fake.pending == 0)
}

@MainActor
func testBankOwnershipChangesBeforeClick() async throws {
    let fake = FakeSaveInput()
    fake.bankChangesOnMove = true
    do {
        try await fake.selectEmptySaveDestination(targetSlot: "8H")
        require(false)
    } catch {
        require(error.localizedDescription == "Save evidence check failed: click.targetEvidence.")
    }
    require(fake.moves == 1 && fake.clicks == 0 && fake.releases == 0 && fake.returns == 0)
}

@MainActor
func testSwallowedSaveClick() async throws {
    let swallowed = FakeSaveInput()
    swallowed.swallowedRowClicks = 1
    try await swallowed.selectEmptySaveDestination(targetSlot: "7H")
    require(swallowed.selected && swallowed.clicks == 2 && swallowed.releases == 2)
    require(swallowed.moves == 2 && swallowed.returns == 0 && swallowed.pending == 0)
    for (index, event) in swallowed.trace.enumerated() where event == "down" {
        require(Array(swallowed.trace[(index - 3)..<index]) == ["hit", "frontmost", "clock"])
    }
    let twice = FakeSaveInput()
    twice.swallowedRowClicks = 2
    do {
        try await twice.selectEmptySaveDestination(targetSlot: "7H")
        require(false)
    } catch { require(error is DriverError) }
    require(!twice.selected && twice.clicks == 2 && twice.releases == 2)
    require(twice.returns == 0 && twice.pending == 0)

    let wrong = FakeSaveInput()
    wrong.wrongRowSelection = true
    do {
        try await wrong.selectEmptySaveDestination(targetSlot: "7H")
        require(false)
    } catch { require(error is DriverError) }
    require(wrong.clicks == 1 && wrong.releases == 1 && wrong.returns == 0 && wrong.pending == 0)
    for changeField in [true, false] {
        let changed = FakeSaveInput()
        changed.swallowedRowClicks = 1
        changed.changeFieldOnRowClick = changeField
        changed.changeWindowIDOnRowClick = !changeField
        do {
            try await changed.selectEmptySaveDestination(targetSlot: "7H")
            require(false)
        } catch { require(error is DriverError) }
        require(changed.clicks == 1 && changed.releases == 1)
        require(changed.returns == 0 && changed.pending == 0)
    }
}

@MainActor
func testRetryMoveRechecksRowOwnershipAndDialogEvidence() async throws {
    let stable = FakeSaveInput()
    stable.rowGroupHit = true
    stable.swallowedRowClicks = 1
    try await stable.selectEmptySaveDestination(targetSlot: "7H")
    require(stable.selected && stable.moves == 2 && stable.clicks == 2 && stable.releases == 2)
    for (index, event) in stable.trace.enumerated() where event == "down" {
        require(Array(stable.trace[(index - 3)..<index]) == ["hit", "frontmost", "clock"])
    }

    var allRejected = true
    for fault: FakeSaveInput.RetryMoveFault in [.groupChildren, .field, .windowID, .unreadableField] {
        let fake = FakeSaveInput()
        fake.swallowedRowClicks = 1
        fake.rowGroupHit = fault == .groupChildren
        fake.retryMoveFault = fault
        var rejected = false
        do {
            try await fake.selectEmptySaveDestination(targetSlot: "7H")
        } catch {
            rejected = error.localizedDescription == "Save evidence check failed: click.targetEvidence."
        }
        // The first down was swallowed. Nothing may post after the second move.
        let safe = rejected && fake.moves == 2 && fake.clicks == 1 && fake.releases == 1 &&
            !fake.selected && fake.returns == 0 && fake.pending == 0
        if !safe { print("Unsafe retry for \(fault): \(fake.clicks) downs, \(fake.releases) ups") }
        allRejected = allRejected && safe
    }
    require(allRejected)
}

@MainActor
func testRealSaveInput() async throws {
    for automaticallySave in [false, true] {
        for (fault, failure): (FakeSaveInput.ClickFault, String) in [
            (.moved, "click.dialogIdentityAfterMove"), (.closed, "click.dialogIdentityAfterMove"),
            (.row, "click.targetEvidence"), (.hit, "click.finalHit"),
            (.lateFocus, "click.finalFrontmost"), (.focusAtHit, "click.finalFrontmost"),
            (.slowDialog, "click.captureFreshness"), (.slowHit, "click.captureFreshness"),
        ] {
            let fake = FakeSaveInput()
            fake.clickFault = fault
            do {
                try await fake.savePreset(
                    slot: "7H", name: "Crunch", automaticallySave: automaticallySave
                ) { fake.pending += 1 }
                require(false)
            } catch {
                require(error.localizedDescription == "Save evidence check failed: \(failure).")
            }
            require(fake.moves == 1)
            require(fake.clicks == 0 && fake.releases == 0 && fake.returns == 0 && fake.pending == 0)
        }
        for (fault, failure): (FakeSaveInput.ReturnFault, String) in [
            (.selection, "return.panelPixelsUnchanged"), (.vacancy, "return.panelPixelsUnchanged"),
            (.focus, "return.focusedNameField"), (.slowCapture, "return.captureFreshness"),
        ] {
            let fake = FakeSaveInput()
            fake.returnFault = fault
            do {
                try await fake.savePreset(
                    slot: "7H", name: "Crunch", automaticallySave: automaticallySave
                ) { fake.pending += 1 }
                require(false)
            } catch {
                require(error.localizedDescription == "Save evidence check failed: \(failure).")
            }
            require(fake.clicks == 2 && fake.releases == 2)
            require(fake.captures == 1 && fake.returns == 0 && fake.pending == 0)
        }
        let wrongCapture = FakeSaveInput()
        wrongCapture.freshCaptureID = 11
        do {
            try await wrongCapture.savePreset(
                slot: "7H", name: "Crunch", automaticallySave: automaticallySave
            ) {
                wrongCapture.pending += 1
            }
            require(false)
        } catch { require(error is DriverError) }
        require(wrongCapture.captures == 1 && wrongCapture.returns == 0 && wrongCapture.pending == 0)
    }
    let manual = FakeSaveInput()
    try await manual.savePreset(slot: "7H", name: "Crunch") {
        manual.trace.append("ready")
        manual.pending += 1
    }
    require(manual.clicks == 2 && manual.releases == 2 && manual.returns == 0)
    require(manual.pending == 1 && manual.open && manual.fieldValue == "Crunch")
    require(manual.returnPreparations == 0 && manual.escapes.isEmpty)
    require(Array(manual.trace.suffix(3)) == ["frontmost", "clock", "ready"])
    let good = FakeSaveInput()
    try await good.savePreset(slot: "7H", name: "Crunch", automaticallySave: true) {
        good.trace.append("pending")
        good.pending += 1
    }
    require(good.clicks == 2 && good.releases == 2 && good.returns == 1 && good.pending == 1)
    require(good.returnPreparations == 1)
    for (index, event) in good.trace.enumerated() where event == "down" {
        require(Array(good.trace[(index - 3)..<index]) == ["hit", "frontmost", "clock"])
    }
    require(Array(good.trace.suffix(4)) == ["frontmost", "clock", "pending", "return"])
}

func testPreflightArguments() throws {
    require(try preflightMIDIUID(["--preflight"]) == 0)
    require(try preflightMIDIUID(["--preflight", "--midi-uid", "12345"]) == 12345)
    require(try preflightMIDIUID(["--preflight", "--midi-uid", "-2147483648"]) == Int32.min)
    require(try preflightMIDIUID(["--snapshot"]) == nil)
    for flags in [
        ["--midi-uid"], ["--midi", "12345"], ["--midi-uid", "0"],
        ["--midi-uid", "01"], ["--midi-uid", "+1"], ["--midi-uid", "2147483648"],
        ["--midi-uid", "1", "--midi-uid", "2"], ["--slot", "7H"],
    ] {
        do {
            _ = try preflightMIDIUID(["--preflight"] + flags)
            require(false)
        } catch {
            require(error is DriverError)
        }
    }
}

func testEditorModelName() throws {
    let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("fixtures/qc-block-model-20261202/after-apply.png")
    let image = NSBitmapImageRep(data: try Data(contentsOf: fixture))!.cgImage!
    let frame = CGRect(x: 0, y: 0, width: image.width, height: image.height)
    require(frame.size == CGSize(width: 1305, height: 958))
    let list = try recognizedLines(
        in: CGRect(x: 68, y: 855, width: 240, height: 58), screenshot: (image, frame)
    )
    let header = try recognizedLines(
        in: CGRect(x: 332, y: 600, width: 970, height: 70), screenshot: (image, frame)
    )
    let cab = RecipeBlock(name: "212 Zila Fatboy V30 '02",
                          cortex_control_name: "212 Zila Fatboy V30 02 (M)", settings: [:])
    let stereo = RecipeBlock(name: cab.name, cortex_control_name: "212 Zila Fatboy V30 02 (S)",
                             settings: [:])
    require(list.map(\.text) == [cab.label])
    require(header.map(\.text).contains("G Cab (M) 212 Zila Fatboy V30 02"))
    require(header.compactMap { editorLineName($0.text, block: cab) } == [cab.label])
    require(header.compactMap { editorLineName($0.text, block: stereo) }.isEmpty)
    require(editorLineName("G Cab (S) 212 Zila Fatboy V30 02", block: stereo) == stereo.label)
    for wrong in [
        "G Cab (S) 212 Zila Fatboy V30 02", "G Cab (M) 212 Zila Fatboy V30 01",
        "G Cab (M) 212 Zila Fatboy V30 02 Extra", "G Cab (M) 212 Zila Fatboy V30",
        "G Cab 212 Zila Fatboy V30 02", "G Cab M 212 Zila Fatboy V30 02",
        "G Cab (M) 212 Zila Fatboy V3002", "Delay (M) 212 Zila Fatboy V30 02",
    ] {
        require(editorLineName(wrong, block: cab) == nil)
    }
    require(editorLineName(cab.label, block: cab) == cab.label)
    require(editorLineName("Guitar Cab " + cab.label, block: cab) == cab.label)
    for (name, type) in [
        ("US DLX 65 Reissue", "Guitar Amplifier"), ("Brit 2203", "Guitar Amplifier"),
        ("CA Duo Ch3 Vintage", "Guitar Amplifier"), ("CA Duo Ch3 Modern", "Guitar Amplifier"),
        ("Green 808", "Overdrive"), ("Digital Delay", "Delay"),
        ("Room", "Reverb"), ("Hall", "Reverb"),
    ] {
        let block = RecipeBlock(name: name, cortex_control_name: nil, settings: [:])
        require(editorLineName(name, block: block) == name)
        require(editorLineName(type + " " + name, block: block) == name)
        require(editorLineName(type + " (M) " + name, block: block) == nil)
        require(editorLineName(type + " " + name + " Extra", block: block) == nil)
        let marked = RecipeBlock(name: name, cortex_control_name: name + " (M)", settings: [:])
        require(editorLineName(type + " (M) " + name, block: marked) == nil)
        require(editorLineName("G Cab (M) " + name, block: marked) == nil)
    }
}

@main
struct QCSafetyTests {
    @MainActor
    static func main() async throws {
        try testEditorModelName()
        testBrowserBankGeometry()
        testLazySavePanelFrames()
        try testRealVolatileSaveTexts()
        try testCompactSelectedReceipt()
        try testSaveStageReceipt()
        testWindowCaptureBinding()
        try await testRealCancelInput()
        try await testRealCloseAnimation()
        try await testBrowserWithCabEditor()
        try await testRealRowSelectionRejectsBrowser()
        try await testBankOwnershipChangesBeforeClick()
        try await testSwallowedSaveClick()
        try await testRetryMoveRechecksRowOwnershipAndDialogEvidence()
        try await testRealSaveInput()
        try testPreflightArguments()
        let setlists = [
            SaveSetlistEvidence(name: "My Presets", frame: .zero, selected: true),
            SaveSetlistEvidence(name: "Factory Presets", frame: .zero, selected: false)
        ]
        let buttons = (1...32).map(String.init)
        let texts = screenshotRows()
        func observed(_ image: SaveDialogImage, texts: [SaveTextEvidence] = screenshotRows(),
                      titles: [String] = (1...32).map(String.init)) -> [SaveSlotEvidence] {
            saveRows(texts, buttons: titles, image: image) ?? []
        }
        let vacant = observed(syntheticImage(selected: [7]))
        require(standardBankButtons(buttons))
        require(!standardBankButtons((1...64).map(String.init)))
        require(!standardBankButtons(Array(buttons.dropLast()) + ["31"]))
        require(exactVacantSlot(vacant, slot: "7H") != nil)
        require(selectedSaveSlot(vacant, setlists: setlists, slot: "7H"))
        require(exactVacantSlot(vacant, slot: "7G") == nil)
        require(exactVacantSlot(observed(syntheticImage(selected: [7], saved: [7])),
                                slot: "7H") == nil)
        require(exactVacantSlot(observed(syntheticImage(selected: [7], lightPixel: true)),
                                slot: "7H") == nil)
        require(!selectedSaveSlot(observed(syntheticImage(selected: [6])),
                                  setlists: setlists, slot: "7H"))
        require(!selectedSaveSlot(observed(syntheticImage(selected: [6, 7])),
                                  setlists: setlists, slot: "7H"))
        require(!selectedSaveSlot(observed(syntheticImage(selected: [7], missingBottom: true)),
                                  setlists: setlists, slot: "7H"))
        require(!selectedSaveSlot(observed(syntheticImage(selected: [])),
                                  setlists: setlists, slot: "7H"))
        require(observed(syntheticImage(selected: [7]), titles: (1...64).map(String.init)).isEmpty)
        require(observed(syntheticImage(selected: [7]), texts: Array(texts.dropLast())).isEmpty)
        let missingNameChecks = SaveChecks()
        require(saveRows(Array(texts.dropLast()), buttons: buttons,
                         image: syntheticImage(selected: [7]), checks: missingNameChecks) == nil)
        require(missingNameChecks.firstFailure == "save.row.8.columns")
        let doubleDigit = screenshotRows(bank: 17)
        require(selectedSaveSlot(observed(syntheticImage(selected: [7], bank: 17), texts: doubleDigit),
                                 setlists: setlists, slot: "17H"))
        require(!selectedSaveSlot(observed(syntheticImage(selected: [7], overlapOnly: true, bank: 17),
                                           texts: doubleDigit),
                                  setlists: setlists, slot: "17H"))
        require(!selectedSaveSlot(observed(syntheticImage(selected: [7], bank: 17,
                                                         overlapBright: true), texts: doubleDigit),
                                  setlists: setlists, slot: "17H"))
        for edge in ["top", "bottom", "left", "right"] {
            let rows = observed(syntheticImage(selected: [7], missingEdge: edge))
            require(!selectedSaveSlot(rows, setlists: setlists, slot: "7H"))
        }
        require(!selectedSaveSlot(observed(syntheticImage(selected: [7], partialNeighbor: true)),
                                  setlists: setlists, slot: "7H"))
        // The actual posting gate executes the action only after the latest identity check.
        var clicks = 0
        let expected = ["window-x=2035", "Save As", "7H", "AX name element"]
        for changed in [
            ["window-x=1949", "Save As", "7H", "AX name element"],
            ["window-x=2035", "browser", "8C", "AX browser row"],
            ["window-x=2035", "Save As", "8C", "AX name element"],
            ["window-x=2035", "Save As", "7H", "AX Save button"],
        ] {
            // State changes after mouse move, immediately before down.
            require(!checkedSaveInput(valid: { changed == expected }, post: { clicks += 1 }))
        }
        require(clicks == 0)
        require(checkedSaveInput(valid: { true }, post: { clicks += 1 }))
        require(clicks == 1)

        let previous = syntheticImage(selected: [7])
        var returns = 0
        func submit(_ fresh: SaveDialogImage, age: UInt64 = 0, valid: Bool = true) -> Bool {
            checkedSaveReturn(texts: texts, buttons: buttons, setlists: setlists, slot: "7H",
                              previous: previous, fresh: fresh, capturedAt: 100,
                              now: { 100 + age }, valid: { valid }, post: { returns += 1 })
        }
        require(!submit(syntheticImage(selected: [6])))
        require(!submit(syntheticImage(selected: [7], saved: [7])))
        require(!submit(syntheticImage(selected: [7], partialNeighbor: true)))
        require(!submit(syntheticImage(selected: [7], changedSetlist: true)))
        let wrong = syntheticImage(selected: [6])
        require(!checkedSaveReturn(texts: texts, buttons: buttons, setlists: setlists,
                                   slot: "7H", previous: wrong, fresh: wrong, capturedAt: 100,
                                   now: { 100 }, valid: { true }, post: { returns += 1 }))
        // If fresh and prior pixels agree but are unsafe, report the predicate
        // that actually rejected the selection or vacancy rather than pixel drift.
        for (image, failure) in [
            (wrong, "save.selectedSlot"),
            (syntheticImage(selected: [7], saved: [7]), "save.vacantSlot"),
        ] {
            let checks = SaveChecks()
            require(!checkedSaveReturn(texts: texts, buttons: buttons, setlists: setlists,
                                       slot: "7H", previous: image, fresh: image, capturedAt: 100,
                                       now: { 100 }, checks: checks, valid: { true },
                                       post: { returns += 1 }))
            require(checks.firstFailure == failure)
        }
        require(!submit(previous, age: saveInputMaxAge + 1))
        require(!submit(previous, valid: false))
        require(returns == 0)
        require(submit(previous, age: saveInputMaxAge))
        require(returns == 1)

        var renamed = texts
        renamed[15] = SaveTextEvidence(text: "Saved", frame: renamed[15].frame)
        require(exactVacantSlot(observed(syntheticImage(selected: [7]), texts: renamed),
                                slot: "7H") == nil)
        var moved = texts
        moved[15] = SaveTextEvidence(text: "Unsaved", frame: moved[15].frame.offsetBy(dx: 0, dy: 5))
        require(observed(syntheticImage(selected: [7]), texts: moved).isEmpty)

        let slots = Array("ABCDEFGH").enumerated().map { index, letter in
            SaveSlotEvidence(
                slot: "7\(letter)",
                frame: CGRect(x: 50, y: index * 20, width: 150, height: 20),
                selected: index == 0, vacant: index != 0
            )
        }
        require(standardBank(slots))
        require(!standardBank(Array(slots.prefix(4))))
        require(!standardBank(Array(slots.suffix(4))))
        require(!standardBank(Array(slots.prefix(7)) + [slots[0]]))
        require(exactVacantSlot(slots, slot: "7B")?.slot == "7B")
        require(exactVacantSlot(slots, slot: "7A") == nil)
        require(exactVacantSlot(slots, slot: "8A") == nil)

        // A green border from the selected 7A can reach the old 7B three-point margin.
        // Geometry cannot override an independent selected-row identity.
        let border = CGRect(x: 50, y: 18, width: 150, height: 2)
        require(slots[1].frame.insetBy(dx: -10, dy: -3).intersects(border))
        require(!selectedSaveSlot(slots, setlists: setlists, slot: "7B"))

        var selected = slots.enumerated().map { index, row in
            SaveSlotEvidence(slot: row.slot, frame: row.frame, selected: index == 1,
                             vacant: row.vacant)
        }
        require(selectedSaveSlot(selected, setlists: setlists, slot: "7B"))
        let wrongSetlist = [
            SaveSetlistEvidence(name: "My Presets", frame: .zero, selected: false),
            SaveSetlistEvidence(name: "Factory Presets", frame: .zero, selected: true)
        ]
        require(!selectedSaveSlot(selected, setlists: wrongSetlist, slot: "7B"))
        let duplicateSetlist = setlists + [
            SaveSetlistEvidence(name: "My Presets", frame: .zero, selected: false)
        ]
        require(!selectedSaveSlot(selected, setlists: duplicateSetlist, slot: "7B"))
        selected[0] = SaveSlotEvidence(
            slot: "7A", frame: slots[0].frame, selected: nil, vacant: false
        )
        require(!selectedSaveSlot(selected, setlists: setlists, slot: "7B"))
        selected[0] = SaveSlotEvidence(
            slot: "7A", frame: slots[0].frame, selected: false, vacant: false
        )

        // Production cannot distinguish any of these editable names from a saved preset.
        for name in ["Unsaved", "Empty", ""] {
            selected[1] = SaveSlotEvidence(
                accessibleColumns: ["7B", name], frame: slots[1].frame, selected: true
            )
            require(exactVacantSlot(selected, slot: "7B") == nil)
            require(!selectedSaveSlot(selected, setlists: setlists, slot: "7B"))
        }
    }
}
