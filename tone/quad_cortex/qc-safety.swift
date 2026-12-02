import CoreGraphics
import Foundation

// A report can observe checks, but never override their result.
final class SaveChecks {
    private(set) var firstFailure: String?
    private let report: ((String, Bool) -> Void)?

    init(report: ((String, Bool) -> Void)? = nil) {
        self.report = report
    }

    func check(_ name: @autoclosure () -> String, _ passed: Bool) -> Bool {
        if !passed && firstFailure == nil { firstFailure = name() }
        report?(name(), passed)
        return passed
    }

    var error: DriverError {
        DriverError("Save evidence check failed: \(firstFailure ?? "unknown check").")
    }
}

struct SaveSlotEvidence {
    let slot: String
    let frame: CGRect
    let selected: Bool?
    let vacant: Bool?

    init(slot: String, frame: CGRect, selected: Bool?, vacant: Bool?) {
        self.slot = slot
        self.frame = frame
        self.selected = selected
        self.vacant = vacant
    }

    init(accessibleColumns: [String], frame: CGRect, selected: Bool?) {
        // Names alone do not constitute independent vacancy evidence.
        self.init(slot: accessibleColumns[0], frame: frame, selected: selected, vacant: nil)
    }
}

struct SaveSetlistEvidence {
    let name: String
    let frame: CGRect
    let selected: Bool?
}

// The first column must expose all eight distinct slot IDs of a single bank.
func standardBank(_ rows: [SaveSlotEvidence]) -> Bool {
    guard rows.count == 8, let first = rows.first,
          let bank = Int(first.slot.dropLast()), (1...32).contains(bank) else { return false }
    return Set(rows.map(\.slot)) == Set("ABCDEFGH".map { "\(bank)\($0)" })
}

func exactVacantSlot(_ rows: [SaveSlotEvidence], slot: String) -> SaveSlotEvidence? {
    guard standardBank(rows) else { return nil }
    let matches = rows.filter { $0.slot == slot && $0.vacant == true }
    return matches.count == 1 ? matches[0] : nil
}

func selectedMyPresets(_ rows: [SaveSetlistEvidence]) -> Bool {
    guard rows.filter({ $0.name == "My Presets" }).count == 1,
          rows.allSatisfy({ $0.selected != nil }) else { return false }
    return rows.filter { $0.selected == true }.map(\.name) == ["My Presets"]
}

func selectedSaveSlot(
    _ rows: [SaveSlotEvidence], setlists: [SaveSetlistEvidence], slot: String,
    checks: SaveChecks = SaveChecks()
) -> Bool {
    guard checks.check("save.selectedSetlist", selectedMyPresets(setlists)),
          checks.check("save.vacantSlot", exactVacantSlot(rows, slot: slot) != nil),
          checks.check("save.selectionReadable", rows.allSatisfy({ $0.selected != nil }))
    else { return false }
    return checks.check("save.selectedSlot", rows.filter { $0.selected == true }.map(\.slot) == [slot])
}


// Exact window sizes from the two supervised Cortex Control 4.1.0 captures.
enum SaveLayout: Equatable {
    case large, compact

    init?(window: CGRect) {
        switch (window.width, window.height) {
        case (1308, 960): self = .large
        case (1305, 958): self = .compact
        default: return nil
        }
    }

    var bounds: CGRect {
        self == .large ? CGRect(x: 0, y: 0, width: 1308, height: 960)
            : CGRect(x: 0, y: 0, width: 1305, height: 958)
    }
    var titleFrame: CGRect {
        CGRect(x: self == .large ? 604 : 603, y: 5, width: 99, height: 16)
    }
    var saveButton: CGRect {
        self == .large ? CGRect(x: 1086, y: 273, width: 85, height: 41)
            : CGRect(x: 1084, y: 273, width: 84, height: 40)
    }
    var outline: CGRect {
        self == .large ? CGRect(x: 118, y: 436, width: 216, height: 397)
            : CGRect(x: 117, y: 435, width: 216, height: 396)
    }
    var bankRegion: CGRect {
        self == .large ? CGRect(x: 333, y: 440, width: 187, height: 374)
            : CGRect(x: 333, y: 440, width: 185, height: 372)
    }
    var slotPanel: CGRect {
        self == .large ? CGRect(x: 118, y: 436, width: 1072, height: 397)
            : CGRect(x: 117, y: 435, width: 1071, height: 396)
    }
    var nameRegion: CGRect {
        self == .large ? CGRect(x: 164, y: 477, width: 150, height: 353)
            : CGRect(x: 163, y: 474, width: 150, height: 353)
    }
    var myPresetsFrame: CGRect {
        self == .large ? CGRect(x: 140, y: 477, width: 180, height: 40)
            : CGRect(x: 139, y: 474, width: 180, height: 42)
    }
    var aboveSetlist: CGRect {
        CGRect(x: outline.minX, y: outline.minY, width: outline.width,
               height: myPresetsFrame.minY - outline.minY)
    }
    var belowSetlist: CGRect {
        CGRect(x: outline.minX, y: myPresetsFrame.maxY, width: outline.width,
               height: outline.maxY - myPresetsFrame.maxY)
    }
    var browserSidebar: CGRect {
        self == .large ? CGRect(x: 118, y: 274, width: 216, height: 414)
            : CGRect(x: 117, y: 274, width: 216, height: 414)
    }
    var browserPanel: CGRect {
        self == .large ? CGRect(x: 118, y: 156, width: 1072, height: 676)
            : CGRect(x: 117, y: 155, width: 1071, height: 676)
    }
    var browserSaveControls: CGRect {
        self == .large ? CGRect(x: 1000, y: 270, width: 177, height: 47)
            : CGRect(x: 997, y: 270, width: 177, height: 47)
    }
    var browserBanks: CGRect {
        self == .large ? CGRect(x: 332, y: 282, width: 190, height: 376)
            : CGRect(x: 331, y: 282, width: 189, height: 375)
    }
    var labelX: CGFloat { self == .large ? 528 : 527 }
    var nameX: CGFloat { self == .large ? 567 : 566 }
    var nameWidth: CGFloat { self == .large ? 621 : 619 }

    func rowY(_ index: Int, browser: Bool) -> CGFloat {
        if self == .large { return (browser ? 326 : 484) + CGFloat(index) * 41.8 }
        let measured = browser ? [326, 367, 409, 451, 493, 534, 576, 618]
            : [483, 524, 566, 608, 649, 691, 733, 775]
        return CGFloat(measured[index])
    }

    func bankFrame(_ index: Int, browser: Bool) -> CGRect {
        let column = index % 4
        let row = index / 4
        let xs = self == .large ? [334, 381, 427, 474] : [333, 380, 426, 473]
        let ys = self == .large
            ? (browser ? [283, 330, 377, 423, 470, 517, 564, 610]
               : [441, 487, 534, 581, 627, 674, 721, 768])
            : (browser ? [283, 329, 376, 423, 469, 516, 562, 609]
               : [440, 486, 533, 580, 626, 673, 719, 766])
        let heights = self == .large
            ? (browser ? [46, 45, 45, 46, 45, 45, 45, 46] : [45, 46, 45, 45, 46, 45, 45, 45])
            : [45, 46, 45, 45, 45, 45, 46, 45]
        return CGRect(x: xs[column], y: ys[row], width: self == .large && column == 2 ? 46 : 45,
                      height: heights[row])
    }

    func bankIndicatorFrame(_ index: Int, browser: Bool) -> CGRect {
        let column = index % 4
        let row = index / 4
        let bank = bankFrame(index, browser: browser)
        let xs = self == .large ? [349, 395, 442, 489] : [348, 394, 441, 488]
        let offsets = self == .large
            ? (browser ? [35, 34, 34, 35, 35, 34, 34, 35] : [34, 35, 34, 34, 35, 35, 34, 34])
            : [34, 35, 34, 34, 35, 34, 35, 34]
        let heights = self == .large
            ? (browser ? [3, 4, 4, 3, 3, 4, 3, 3] : [4, 3, 4, 4, 3, 3, 4, 4])
            : [4, 3, 4, 3, 3, 4, 3, 4]
        return CGRect(x: CGFloat(xs[column]), y: bank.minY + CGFloat(offsets[row]),
                      width: self == .large ? (column == 0 ? 15 : 16) : (column == 3 ? 15 : 16),
                      height: CGFloat(heights[row]))
    }
}

// Window-relative AX evidence from supervised 2026-12-02 captures.
struct SaveTextEvidence: Equatable {
    let text: String
    let frame: CGRect
}

func saveTextEvidence(_ text: String, frame: CGRect, window: CGRect) -> SaveTextEvidence? {
    let local = frame.offsetBy(dx: -window.minX, dy: -window.minY)
    // The title-bar AXStaticText intermittently disappears during Save As.
    // Match its exact calibrated text and frame, never a preset name.
    if text == "Cortex Control", local == SaveLayout(window: window)?.titleFrame {
        return nil
    }
    return SaveTextEvidence(text: text, frame: local)
}

func saveRowFrame(_ label: CGRect, name: CGRect) -> CGRect {
    // AX name extends 10 points beyond the visible right border.
    CGRect(x: label.minX, y: label.minY,
           width: name.maxX - label.minX - 10, height: label.height)
}

func standardBankButtons(_ titles: [String]) -> Bool {
    titles.count == 32 && Set(titles) == Set((1...32).map(String.init))
}

func calibratedFrameMatches(_ frame: CGRect, _ expected: CGRect) -> Bool {
    !frame.isEmpty && abs(frame.minX - expected.minX) <= 1 &&
        abs(frame.minY - expected.minY) <= 1 && abs(frame.width - expected.width) <= 1 &&
        abs(frame.height - expected.height) <= 1
}

// Cortex Control exposes the bank groups and buttons as a flat, ordered AX list.
// Prove the recorded contiguous column/row block, not a geometric guess at ancestry.
func panelBankOrder(
    _ indices: [Int], count: Int, window: CGRect, browser: Bool = false,
    stateAt: (Int) -> SaveElementState
) -> Bool {
    guard let layout = SaveLayout(window: window), let first = indices.first, first >= 2,
          first + 71 < count,
          indices == (0..<32).map({ first + ($0 / 4) * 9 + $0 % 4 }) else { return false }
    func matches(_ index: Int, role: String, title: String = "", frame expected: CGRect) -> Bool {
        let state = stateAt(index)
        guard let frame = state.frame, state.role == role, state.title == title, state.value.isEmpty
        else { return false }
        return calibratedFrameMatches(frame.offsetBy(dx: -window.minX, dy: -window.minY), expected)
    }
    let top = layout.bankFrame(0, browser: browser)
    // The AX column group includes the clipped scroll area, not just the visible banks.
    let column = CGRect(x: top.minX, y: top.minY, width: 185,
                        height: layout == .large ? 554 : 553)
    guard matches(first - 2, role: "AXGroup", frame: column) else { return false }
    for row in 0..<8 {
        let firstBank = first + row * 9
        let frame = layout.bankFrame(row * 4, browser: browser)
        let group = CGRect(x: frame.minX, y: frame.minY, width: 185, height: frame.height)
        guard matches(firstBank - 1, role: "AXGroup", frame: group) else { return false }
        for col in 0..<4 {
            let index = row * 4 + col
            guard matches(firstBank + col, role: "AXButton", title: String(index + 1),
                          frame: layout.bankFrame(index, browser: browser)),
                  matches(firstBank + 4 + col, role: "AXButton",
                          frame: layout.bankIndicatorFrame(index, browser: browser))
            else { return false }
        }
    }
    // The slot-list group immediately follows the last indicator in every capture.
    // It delimits the block, so an extra row or indicator cannot be silently skipped.
    let slots = CGRect(x: layout.labelX - 7, y: top.minY,
                       width: layout == .large ? 667 : 665,
                       height: browser ? column.height : 396)
    return matches(first + 71, role: "AXGroup", frame: slots)
}

func savePanelBanks<T>(
    _ buttons: [T], window: CGRect, browser: Bool = false, frameAt: (T) -> CGRect?
) -> [T] {
    // With at most 32 candidates, removing any cannot turn a failed bank proof
    // into a valid one. Keep the normal layout check's lazy frame reads.
    guard buttons.count > 32, let layout = SaveLayout(window: window) else { return buttons }
    let panel = browser ? layout.browserBanks : layout.bankRegion
    let region = panel.offsetBy(dx: window.minX, dy: window.minY)
    return buttons.filter {
        // The cab editor behind Save As and the browser has numeric mic buttons. Exclude only
        // known disjoint frames; unreadable or partially overlapping banks must fail.
        guard let frame = frameAt($0), !frame.isEmpty,
              [frame.minX, frame.minY, frame.maxX, frame.maxY].allSatisfy(\.isFinite)
        else { return true }
        return region.intersects(frame)
    }
}

func savePanelLayout(
    outlines: [CGRect], titles: [String], frameAt: (Int) -> CGRect?,
    window: CGRect, checks: SaveChecks
) -> Bool {
    guard checks.check("save.windowSize", SaveLayout(window: window) != nil),
          let layout = SaveLayout(window: window) else { return false }
    let outline = layout.outline.offsetBy(dx: window.minX, dy: window.minY)
    var frames: [CGRect] = []
    return checks.check("save.setlistOutline", outlines.count == 1 && outlines[0] == outline) &&
        checks.check("save.panelBankTitles", standardBankButtons(titles)) &&
        checks.check("save.panelBankFrames", titles.indices.allSatisfy {
            guard let frame = frameAt($0), let number = Int(titles[$0]) else { return false }
            let local = frame.offsetBy(dx: -window.minX, dy: -window.minY)
            guard layout.bankRegion.contains(local),
                  calibratedFrameMatches(local, layout.bankFrame(number - 1, browser: false)),
                  frames.allSatisfy({ $0.intersection(local).isEmpty }) else { return false }
            frames.append(local)
            return true
        })
}

func saveNameFieldMatches(_ frame: CGRect, cancel: CGRect) -> Bool {
    frame.width > cancel.width * 4 && abs(frame.maxY - cancel.maxY) < 3
}

func saveSetlistEvidence(
    image: SaveDialogImage, screenshot: (CGImage, CGRect), checks: SaveChecks
) throws -> [SaveSetlistEvidence]? {
    let window = screenshot.1
    let layout = image.layout
    let nameRegion = layout.nameRegion
    let lines = try recognizedLines(
        in: nameRegion.offsetBy(dx: window.minX, dy: window.minY), screenshot: screenshot
    )
    let setlists = lines.map { line -> SaveSetlistEvidence in
        let frame = line.frame.offsetBy(dx: -window.minX, dy: -window.minY)
        let green = image.greenCount(in: frame)
        return SaveSetlistEvidence(name: line.text, frame: frame, selected: green.map { $0 >= 10 })
    }
    guard checks.check("save.selectedMyPresets", selectedMyPresets(setlists)),
          let preset = setlists.first(where: { $0.name == "My Presets" }),
          checks.check("save.myPresetsFrame", layout.myPresetsFrame.contains(preset.frame)),
          checks.check("save.noGreenAboveSetlist",
                       image.greenCount(in: layout.aboveSetlist) == 0),
          checks.check("save.noGreenBelowSetlist",
                       image.greenCount(in: layout.belowSetlist) == 0)
    else { return nil }
    return setlists
}

struct CaptureWindowBinding: Equatable {
    let id: CGWindowID
    let pid: pid_t
    let frame: CGRect

    func uniquelyMatches(_ candidates: [CaptureWindowBinding]) -> Bool {
        let matches = candidates.filter {
            $0.pid == pid && abs($0.frame.width - frame.width) < 2 &&
                abs($0.frame.height - frame.height) < 2 &&
                abs($0.frame.minX - frame.minX) < 2 && abs($0.frame.minY - frame.minY) < 2
        }
        return id != 0 && matches.count == 1 && matches[0].id == id
    }

    func canReuse(_ cached: CaptureWindowBinding?, sameAXWindow: Bool) -> Bool {
        cached == self && sameAXWindow
    }
}

// Observed browser after Cancel (screen5.png), not the Save As layout.
func presetBrowserSidebarLabels(_ labels: [String], checks: SaveChecks = SaveChecks()) -> Bool {
    // Vision includes the search icon and disclosure mark in screen5.png.
    let observed = labels.map { label in
        if label == "Q Search" { return "Search" }
        if label == "• PRESETS" { return "PRESETS" }
        return label
    }
    return ["Search", "Recent", "Favorites", "PRESETS", "My Presets"].allSatisfy { label in
        checks.check("browser.sidebar.\(label)", observed.filter { $0 == label }.count == 1)
    }
}

func normalizedBrowserTree(_ tree: [SaveElementState], window: CGRect) -> [SaveElementState] {
    // The compact title-bar zoom control can expose a duplicate AXGroup.
    // Only the exact empty group at its calibrated frame is volatile.
    guard SaveLayout(window: window) == .compact else { return tree }
    let frame = CGRect(x: window.minX + 49, y: window.minY + 6, width: 14, height: 16)
    return tree.filter {
        !($0.role == "AXGroup" && $0.title.isEmpty && $0.value.isEmpty && $0.frame == frame)
    }
}

func presetBrowserLayout(
    _ states: [SaveElementState], window: CGRect, checks: SaveChecks = SaveChecks()
) -> Bool {
    let tree = normalizedBrowserTree(states, window: window)
    guard checks.check("browser.windowSize", SaveLayout(window: window) != nil),
          let layout = SaveLayout(window: window),
          checks.check("browser.gridTab",
                       tree.filter({ $0.role == "AXRadioButton" && $0.title == "GRID" }).count == 1),
          checks.check("browser.completeControls", tree.allSatisfy({ state in
              !state.role.isEmpty &&
                  (!["AXButton", "AXRadioButton", "AXStaticText", "AXTextArea"].contains(state.role)
                   || state.frame != nil)
          }))
    else { return false }
    func local(_ state: SaveElementState) -> CGRect? {
        state.frame?.offsetBy(dx: -window.minX, dy: -window.minY)
    }
    let saveControls = layout.browserSaveControls
    let panel = layout.browserPanel
    let buttons = tree.filter { $0.role == "AXButton" }
    guard checks.check("browser.noSaveButtons", buttons.allSatisfy({ button in
        guard let frame = local(button) else { return false }
        return !saveControls.intersects(frame) &&
            !(panel.intersects(frame) && ["Cancel", "Save"].contains(button.title))
    })) else { return false }
    // The Save As name field spans the panel; the browser has no such field.
    guard checks.check("browser.noSaveNameField", !tree.contains(where: {
        $0.role == "AXTextArea" && local($0).map {
            $0.width > 1000 && abs($0.minY - 214) < 3
        } == true
    })) else { return false }
    let bankArea = layout.browserBanks
    let numeric = states.indices.filter { states[$0].role == "AXButton" && Int(states[$0].title) != nil }
    let indices = savePanelBanks(numeric, window: window, browser: true,
                                 frameAt: { states[$0].frame })
    let banks = indices.map { states[$0] }
    guard checks.check("browser.bankTitles", standardBankButtons(banks.map(\.title)))
    else { return false }
    var bankFrames: [CGRect] = []
    for bank in banks {
        guard checks.check("browser.bank.\(bank.title).frame", local(bank) != nil),
              let number = Int(bank.title), let f = local(bank),
              checks.check("browser.bank.\(number).geometry",
                           bankArea.contains(f) &&
                           calibratedFrameMatches(f, layout.bankFrame(number - 1, browser: true))),
              checks.check("browser.bank.\(number).nonOverlapping",
                           bankFrames.allSatisfy({ $0.intersection(f).isEmpty }))
        else { return false }
        bankFrames.append(f)
    }
    guard checks.check("browser.bankOrder", panelBankOrder(
        indices, count: states.count, window: window, browser: true, stateAt: { states[$0] }
    )) else { return false }
    let texts = tree.filter { $0.role == "AXStaticText" }
    // The complete visible bank begins below the browser heading, about 158 pt
    // above the Save As rows. Verify the two columns, not just eight slot strings.
    var rows: [SaveSlotEvidence] = []
    for index in 0..<8 {
        let expectedY = layout.rowY(index, browser: true)
        let matches = texts.enumerated().filter { _, text in
            guard let f = local(text) else { return false }
            return abs(f.minX - layout.labelX) <= 2 && abs(f.minY - expectedY) <= 3 &&
                text.value.range(of: #"^(?:[1-9]|[12][0-9]|3[0-2])[A-H]$"#,
                                 options: .regularExpression) != nil
        }
        let prefix = "browser.row.\(index + 1)"
        guard checks.check("\(prefix).label", matches.count == 1),
              let (offset, label) = matches.first,
              checks.check("\(prefix).columns", offset + 1 < texts.count && local(label) != nil),
              let f = local(label),
              checks.check("\(prefix).labelSize", abs(f.width - 50) <= 2 &&
                           (39...43).contains(f.height)),
              checks.check("\(prefix).nameFrame", local(texts[offset + 1]) != nil),
              let name = local(texts[offset + 1]),
              checks.check("\(prefix).nameGeometry",
                           !texts[offset + 1].value.isEmpty && abs(name.minX - layout.nameX) <= 2 &&
                           name.width >= 100 && name.minY == f.minY && name.height == f.height)
        else { return false }
        rows.append(SaveSlotEvidence(slot: label.value, frame: f, selected: nil, vacant: nil))
    }
    return checks.check("browser.standardBank", standardBank(rows))
}

struct SaveDialogImage {
    let width: Int
    let height: Int
    let bytes: [UInt8]
    let layout: SaveLayout

    init?(_ image: CGImage, frame: CGRect) {
        guard let layout = SaveLayout(window: frame),
              [1, 2].contains(image.height / Int(frame.height)),
              image.height == Int(frame.height) * (image.height / Int(frame.height)),
              image.width == Int(frame.width) * (image.height / Int(frame.height)),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        self.layout = layout
        width = image.width
        height = image.height
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let ok = bytes.withUnsafeMutableBytes { storage -> Bool in
            guard let context = CGContext(
                data: storage.baseAddress, width: image.width, height: image.height,
                bitsPerComponent: 8, bytesPerRow: image.width * 4, space: space,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue |
                    CGBitmapInfo.byteOrder32Big.rawValue
            ) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
            return true
        }
        guard ok else { return nil }
        self.bytes = bytes
    }

    private func pixels(in frame: CGRect, _ visit: (Int, Int, Int) -> Void) -> Bool {
        guard !frame.isEmpty, layout.bounds.contains(frame)
        else { return false }
        let scale = CGFloat(height) / layout.bounds.height
        let rect = CGRect(x: frame.minX * scale, y: frame.minY * scale,
                          width: frame.width * scale, height: frame.height * scale).integral
        for y in Int(rect.minY)..<Int(rect.maxY) {
            for x in Int(rect.minX)..<Int(rect.maxX) {
                let i = (y * width + x) * 4
                guard bytes[i + 3] == 255 else { return false }
                visit(Int(bytes[i]), Int(bytes[i + 1]), Int(bytes[i + 2]))
            }
        }
        return true
    }

    func samePixels(in frame: CGRect, as other: SaveDialogImage) -> Bool {
        guard layout == other.layout, width == other.width, height == other.height,
              !frame.isEmpty, layout.bounds.contains(frame)
        else { return false }
        let scale = CGFloat(height) / layout.bounds.height
        let rect = CGRect(x: frame.minX * scale, y: frame.minY * scale,
                          width: frame.width * scale, height: frame.height * scale).integral
        for y in Int(rect.minY)..<Int(rect.maxY) {
            let begin = (y * width + Int(rect.minX)) * 4
            let end = (y * width + Int(rect.maxX)) * 4
            if !bytes[begin..<end].elementsEqual(other.bytes[begin..<end]) { return false }
        }
        return true
    }

    func labelGray(in frame: CGRect) -> Int? {
        var peak = 0
        var grayPixels = 0
        let valid = pixels(in: frame) { r, g, b in
            let light = max(r, g, b)
            peak = max(peak, light)
            if (146...152).contains(light), light - min(r, g, b) <= 2 { grayPixels += 1 }
        }
        // Inspect every pixel, including any saved-name brightness (205).
        return valid && (146...152).contains(peak) && grayPixels >= 3 ? peak : nil
    }

    func greenCount(in frame: CGRect) -> Int? {
        var count = 0
        let valid = pixels(in: frame) { r, g, b in
            if g >= 140, g - r >= 65, g - b >= 65 { count += 1 }
        }
        return valid ? count : nil
    }

    func border(in row: CGRect) -> Bool {
        // Check every point on each straight edge, inside the row. Rounded corners
        // are excluded; a partial edge or an adjacent row's border cannot pass.
        let horizontal = [row.minY, row.maxY - 3]
        let vertical = [row.minX, row.maxX - 3]
        return horizontal.allSatisfy { y in
            stride(from: row.minX + 10, to: row.maxX - 10, by: 1).allSatisfy { x in
                (greenCount(in: CGRect(x: x, y: y, width: 1, height: 3)) ?? 0) >= 1
            }
        } && vertical.allSatisfy { x in
            stride(from: row.minY + 8, to: row.maxY - 8, by: 1).allSatisfy { y in
                (greenCount(in: CGRect(x: x, y: y, width: 3, height: 1)) ?? 0) >= 1
            }
        }
    }
}

func saveRows(
    _ texts: [SaveTextEvidence], buttons: [String], image: SaveDialogImage,
    checks: SaveChecks = SaveChecks()
) -> [SaveSlotEvidence]? {
    guard checks.check("save.bankTitles", standardBankButtons(buttons)) else { return nil }
    let layout = image.layout
    var rows: [SaveSlotEvidence] = []
    for index in 0..<8 {
        let expectedY = layout.rowY(index, browser: false)
        let candidates = texts.enumerated().filter { _, text in
            abs(text.frame.minY - expectedY) <= 2 &&
                abs(text.frame.minX - layout.labelX) <= 1 &&
                text.text.range(of: #"^(?:[1-9]|[12][0-9]|3[0-2])[A-H]$"#,
                                options: .regularExpression) != nil
        }
        let prefix = "save.row.\(index + 1)"
        guard checks.check("\(prefix).label", candidates.count == 1),
              let (offset, label) = candidates.first,
              checks.check("\(prefix).columns", offset + 1 < texts.count) else { return nil }
        let name = texts[offset + 1]
        // The measured AX label and name overlap and span the full row height.
        guard checks.check("\(prefix).geometry",
                           !name.text.isEmpty && abs(label.frame.width - 50) <= 1 &&
                           (40...41).contains(label.frame.height) &&
                           abs(name.frame.minX - layout.nameX) <= 1 &&
                           abs(name.frame.width - layout.nameWidth) <= 1 &&
                           name.frame.minY == label.frame.minY &&
                           name.frame.height == label.frame.height)
        else { return nil }
        let row = saveRowFrame(label.frame, name: name.frame)
        guard checks.check("\(prefix).nonOverlapping",
                           rows.last.map({ $0.frame.maxY <= row.minY }) ?? true) else { return nil }
        let count = image.greenCount(in: row)
        guard checks.check("\(prefix).pixelsReadable", count != nil),
              let green = count else { return nil }
        // Text occupies the central band; exclude the independently observed border,
        // the overlapping AX columns, and the name frame's right-hand overhang.
        let labelText = CGRect(x: label.frame.minX + 8, y: label.frame.minY + 4,
                               width: name.frame.minX - label.frame.minX - 8,
                               height: label.frame.height - 8)
        let nameText = CGRect(x: name.frame.minX, y: name.frame.minY + 4,
                              width: row.maxX - name.frame.minX - 3,
                              height: name.frame.height - 8)
        let labelPeak = image.labelGray(in: labelText)
        let namePeak = image.labelGray(in: nameText)
        let nameStart = max(label.frame.maxX, nameText.minX)
        // The observed "Unsaved" glyphs stop around x=635. Require pixels in their
        // independent region, not a label overlap or unrelated trailing row icon.
        let nameOnly = CGRect(x: nameStart, y: nameText.minY,
                              width: min(nameText.maxX, name.frame.minX + 74) - nameStart,
                              height: nameText.height)
        // The overlapping label can never supply the independent name glyph pixels.
        let glyphPeak = image.labelGray(in: nameOnly)
        let vacant = name.text == "Unsaved" && labelPeak != nil && namePeak != nil &&
            glyphPeak != nil && abs((labelPeak ?? 0) - (namePeak ?? 0)) <= 2 &&
            abs((labelPeak ?? 0) - (glyphPeak ?? 0)) <= 2
        // Any green outside a complete single-row border is ambiguous, not unselected.
        let selected: Bool? = green == 0 ? false : (image.border(in: row) ? true : nil)
        rows.append(SaveSlotEvidence(slot: label.text, frame: row,
                                     selected: selected, vacant: vacant))
    }
    return checks.check("save.standardBank", standardBank(rows)) ? rows : nil
}


// The age includes capture latency and every check after capture, up to event posting.
let saveInputMaxAge: UInt64 = 200_000_000

func checkedSaveInput(
    capturedAt: UInt64? = nil,
    now: () -> UInt64 = { DispatchTime.now().uptimeNanoseconds },
    valid: () throws -> Bool,
    post: () throws -> Void
) rethrows -> Bool {
    guard try valid() else { return false }
    if let capturedAt {
        let current = now()
        guard current >= capturedAt, current - capturedAt <= saveInputMaxAge else { return false }
    }
    try post()
    return true
}


func checkedSaveReturn(
    texts: [SaveTextEvidence], buttons: [String], setlists: [SaveSetlistEvidence], slot: String,
    previous: SaveDialogImage, fresh: SaveDialogImage, capturedAt: UInt64,
    now: () -> UInt64 = { DispatchTime.now().uptimeNanoseconds },
    checks: SaveChecks = SaveChecks(), valid: () throws -> Bool, post: () -> Void
) rethrows -> Bool {
    // The last OCR result is only usable if the entire setlist and slot panel is unchanged.
    guard checks.check("return.panelPixelsUnchanged",
                       fresh.samePixels(in: fresh.layout.slotPanel,
                                        as: previous)),
          let rows = saveRows(texts, buttons: buttons, image: fresh, checks: checks),
          selectedSaveSlot(rows, setlists: setlists, slot: slot, checks: checks)
    else { return false }
    let posted = try checkedSaveInput(capturedAt: capturedAt, now: now, valid: {
        try checks.check("return.targetIdentity", valid())
    }, post: post)
    if !posted && checks.firstFailure == nil {
        _ = checks.check("return.captureFreshness", false)
    }
    return posted
}

func calibrationFrame(_ coordinates: [CGFloat]) throws -> CGRect? {
    guard coordinates.count == 4, coordinates.allSatisfy(\.isFinite) else {
        throw DriverError("Invalid calibration frame.")
    }
    // Match AXUIElement.frame: a nonpositive size is not a readable frame.
    guard coordinates[2] > 0, coordinates[3] > 0 else { return nil }
    return CGRect(x: coordinates[0], y: coordinates[1],
                  width: coordinates[2], height: coordinates[3])
}

func calibrationTree(_ file: URL, browser: Bool = false) throws -> [SaveElementState] {
    let dump = try String(contentsOf: file, encoding: .utf8)
    let pattern = #"^\s*(\w+|\?) \[(.*?)\] \[(.*?)\] (-?[0-9.]+) (-?[0-9.]+) (-?[0-9.]+) (-?[0-9.]+)(?: selected=\d+)?$"#
    let regex = try NSRegularExpression(pattern: pattern)
    var lines = dump.split(separator: "\n", omittingEmptySubsequences: false)
    if lines.last == "" { lines.removeLast() }
    return try lines.enumerated().map { index, line in
        let string = String(line) as NSString
        let error = DriverError("Calibration AX parse check failed: \(file.lastPathComponent), line \(index + 1).")
        guard let match = regex.firstMatch(in: string as String,
                                           range: NSRange(location: 0, length: string.length))
        else { throw error }
        func field(_ index: Int) -> String { string.substring(with: match.range(at: index)) }
        let values = (4...7).compactMap { Double(field($0)).map(CGFloat.init) }
        guard values.count == 4, values.allSatisfy(\.isFinite) else { throw error }
        let frame = browser
            ? CGRect(x: values[0], y: values[1], width: values[2], height: values[3])
            : try calibrationFrame(values)
        let role = field(1) == "?" ? "" : field(1)
        return SaveElementState(frame: frame, role: role, title: field(2), value: field(3))
    }
}
