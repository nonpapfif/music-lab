import CoreGraphics
import Foundation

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
        // The archived accessibility evidence exposes names, not vacancy metadata.
        // No independent occupancy indicator has been verified.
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
    _ rows: [SaveSlotEvidence], setlists: [SaveSetlistEvidence], slot: String
) -> Bool {
    guard selectedMyPresets(setlists), exactVacantSlot(rows, slot: slot) != nil,
          rows.allSatisfy({ $0.selected != nil }) else { return false }
    return rows.filter { $0.selected == true }.map(\.slot) == [slot]
}
