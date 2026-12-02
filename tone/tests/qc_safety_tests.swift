import CoreGraphics
import Foundation

func require(_ condition: Bool, line: UInt = #line) {
    if !condition {
        print("Safety check failed at line \(line)")
        exit(1)
    }
}

@main
struct QCSafetyTests {
    static func main() {
        let setlists = [
            SaveSetlistEvidence(name: "My Presets", frame: .zero, selected: true),
            SaveSetlistEvidence(name: "Factory Presets", frame: .zero, selected: false)
        ]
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
