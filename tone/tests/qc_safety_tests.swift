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

@main
struct QCSafetyTests {
    static func main() {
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
