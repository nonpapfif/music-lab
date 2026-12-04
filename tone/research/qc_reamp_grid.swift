import AppKit
import ApplicationServices
import Foundation

// Research-only operations on the explicitly prepared 9A scratch grid.
// The production native apply and save path are not involved.
@main
struct ReampGrid {
    @MainActor
    static func main() async {
        do {
            try await run()
        } catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(EXIT_FAILURE)
        }
    }

    @MainActor
    static func safe(_ cortex: CortexControl, slotRequired: Bool = true) async throws -> [[CGRect]] {
        _ = try cortex.requireConnection()
        try await cortex.requireCalibratedCapture()
        if slotRequired {
            guard let header = try await cortex.presetHeader(), header.slot == "9A",
                  header.name == "Unsaved"
            else { throw DriverError("Expected the unsaved experimental slot 9A.") }
        }
        let frame = try cortex.windowFrame()
        let tree = try cortex.elements()
        let master = tree.filter {
            $0.role == "AXSlider" && $0.frame.map {
                $0.midY < frame.minY + 90 && $0.midX > frame.maxX - 200
            } == true
        }
        guard master.count == 1, numericValue(master[0].valueText) == 0.5,
              !slotRequired || tree.contains(where: {
                  $0.role == "AXButton" && $0.title == "A" && $0.valueText == "On"
              })
        else { throw DriverError("Master or scene selection changed.") }
        let rows = try cortex.gridCells()
        let first = rows[0]
        let text = tree.filter {
            guard let f = $0.frame else { return false }
            return $0.role == "AXStaticText" && (first[0].minY...first[0].maxY).contains(f.midY)
        }
        func labels(_ test: (CGRect) -> Bool) -> [String] {
            text.compactMap { e -> (CGRect, String)? in
                guard let f = e.frame, test(f) else { return nil }
                return (f, e.valueText)
            }.sorted { $0.0.minY < $1.0.minY }.map(\.1)
        }
        guard labels({ (first[0].minX - 40..<first[0].minX).contains($0.maxX) }) == ["USB", "5"],
              labels({ (first[7].maxX..<first[7].maxX + 40).contains($0.minX) }) == ["USB", "3/4"]
        else { throw DriverError("The scratch grid's USB 5 -> USB 3/4 route changed.") }
        return rows
    }

    @MainActor
    static func modelLines(_ model: String) -> [String] {
        var supported = ["Guitar Amplifier " + model, "Bass Amplifier " + model, model]
        for marker in ["(M)", "(S)", "(ST)"] where model.hasSuffix(" " + marker) {
            let base = String(model.dropLast(marker.count + 1))
            supported.append("G Cab " + marker + " " + base)
            supported.append("Guitar Cabinet " + marker + " " + base)
        }
        return supported
    }

    @MainActor
    static func editorName(_ cortex: CortexControl, _ model: String, _ rows: [[CGRect]])
        async throws -> String {
        let region = try cortex.editorHeader(in: rows)
        let lines = try await cortex.lines(in: region).map(\.text)
        let supported = modelLines(model)
        let matches = lines.filter { supported.contains($0) }
        if matches.count == 1 { return matches[0] }
        // The full-window OCR sometimes resolves a glyph (e.g. C12Q) that the crop misreads.
        let full = try await cortex.lines().filter { region.contains($0.frame.center) }.map(\.text)
        let alternate = full.filter { supported.contains($0) }
        guard alternate.count == 1 else {
            throw DriverError("Expected editor model \(model), found \(lines) / \(full).")
        }
        return alternate[0]
    }

    @MainActor
    static func pageButtons(_ cortex: CortexControl, rows: [[CGRect]]) throws -> [AXUIElement] {
        let header = try cortex.editorHeader(in: rows)
        let buttons = try cortex.elements().filter {
            $0.role == "AXButton" && Int($0.title) != nil && $0.frame.map {
                header.contains($0.center)
            } == true
        }.sorted { Int($0.title)! < Int($1.title)! }
        guard buttons.isEmpty || (buttons.map { Int($0.title)! } == Array(1...buttons.count) &&
              buttons.filter { $0.valueText == "On" }.count == 1) else {
            throw DriverError("Unexpected editor page buttons.")
        }
        return buttons
    }

    @MainActor
    static func selectPage(_ cortex: CortexControl, model: String, rows: [[CGRect]],
                           page: Int) async throws {
        let buttons = try pageButtons(cortex, rows: rows)
        if buttons.isEmpty && page == 1 { return }
        guard (1...buttons.count).contains(page) else {
            throw DriverError("Missing editor page \(page).")
        }
        if buttons[page - 1].valueText != "On" {
            try await cortex.click(buttons[page - 1])
            _ = try await cortex.wait("Editor page did not change.") {
                let current = try pageButtons(cortex, rows: rows)
                guard current.count == buttons.count else { return nil as Bool? }
                return current[page - 1].valueText == "On" ? true : nil
            }
        }
        _ = try await safe(cortex)
        _ = try await editorName(cortex, model, rows)
    }

    @MainActor
    static func cabParameters(_ cortex: CortexControl, rows: [[CGRect]], page: Int,
                              tree: [AXUIElement], screenshot: (CGImage, CGRect))
        async throws -> [String: String] {
        let header = try cortex.editorHeader(in: rows)
        let window = try cortex.windowFrame()
        let mics = tree.filter {
            $0.role == "AXButton" && !$0.title.isEmpty && $0.frame.map {
                header.contains($0.center) && (180...250).contains($0.width)
            } == true
        }.sorted { $0.frame!.minX < $1.frame!.minX }
        guard mics.count == 2 else { throw DriverError("Mono cab microphone selectors unavailable.") }
        let micFrames = mics.map { $0.frame! }
        var values: [String: String] = [:]
        for (index, mic) in mics.enumerated() {
            let f = micFrames[index]
            let prefix = "mic\(index + 1)_"
            values[prefix + "name"] = mic.title
            let toggles = tree.filter {
                $0.role == "AXButton" && $0.title.isEmpty && $0.frame.map {
                    abs($0.minX - f.maxX) < 3 && abs($0.midY - f.midY) < 3 &&
                    (38...42).contains($0.width)
                } == true
            }
            let phases = tree.filter {
                $0.role == "AXButton" && $0.title.isEmpty && $0.frame.map {
                    abs($0.midX - (f.minX + 128)) < 4 &&
                    abs($0.midY - (f.midY + 149)) < 4 && (38...42).contains($0.width)
                } == true
            }
            guard toggles.count == 1, phases.count == 1, let toggle = toggles[0].frame,
                  ["On", "Off"].contains(toggles[0].valueText),
                  ["On", "Off"].contains(phases[0].valueText) else {
                throw DriverError("Cab microphone switch/phase identity is unavailable.")
            }
            func darkThumb(_ dx: CGFloat) -> Int {
                cortex.matchingPixels(in: CGRect(x: toggle.midX + dx, y: toggle.midY - 4,
                                                  width: 8, height: 8), screenshot: screenshot) {
                    max($0.redComponent, $0.greenComponent, $0.blueComponent) < 0.26
                }
            }
            let left = darkThumb(-10), right = darkThumb(5)
            guard left < 3, right >= 6 else {
                throw DriverError("Expected enabled cab microphone \(index + 1): \(left), \(right).")
            }
            values[prefix + "switch_position"] = "Right"
            values[prefix + "switch_ax"] = toggles[0].valueText
            values[prefix + "phase_ax"] = phases[0].valueText
        }
        let allowed = ["level", "position", "pan", "dist", "hpf", "lpf", "outputvolume"]
        let labels = tree.filter { $0.role == "AXStaticText" && allowed.contains(normalized($0.valueText)) }
        let sliders = tree.filter {
            $0.role == "AXSlider" && $0.frame.map {
                $0.minX >= header.minX && $0.maxX <= header.maxX &&
                $0.minY > header.minY + 45 && $0.midY < window.maxY - 40
            } == true
        }
        guard sliders.count == (page == 1 ? 8 : 11) else {
            throw DriverError("Unexpected mono cab slider count on page \(page).")
        }
        for slider in sliders {
            let f = slider.frame!
            let candidates = labels.filter {
                guard let label = $0.frame else { return false }
                return (label.minX - 3...label.maxX + 3).contains(f.midX) &&
                    label.midY < f.midY && f.midY - label.midY < 75
            }.sorted { $0.frame!.midY > $1.frame!.midY }
            guard let label = candidates.first else {
                throw DriverError("Cab slider label is unavailable.")
            }
            let control = normalized(label.valueText)
            let prefix = f.midX < micFrames[0].maxX + 40 ? "mic1_" :
                f.midX > micFrames[1].minX ? "mic2_" : ""
            let key = prefix + control
            guard values[key] == nil else { throw DriverError("Duplicate cab parameter \(key).") }
            values[key] = slider.valueText
        }
        let micKnobs = ["level", "position", "pan", "dist"]
        guard ["mic1_", "mic2_"].allSatisfy({ prefix in
            micKnobs.allSatisfy { values[prefix + $0] != nil }
        }) else { throw DriverError("Incomplete microphone knob readback.") }
        if page == 2 {
            let text = try await cortex.lines(in: CGRect(x: micFrames[0].maxX + 40,
                y: header.maxY, width: micFrames[1].minX - micFrames[0].maxX - 40,
                height: window.maxY - header.maxY - 40)).map(\.text)
            guard text.contains("HPF OFF"), text.contains("LPF OFF"),
                  numericValue(values["hpf"] ?? "") == 20,
                  numericValue(values["lpf"] ?? "") == 20000,
                  values["outputvolume"] != nil else {
                throw DriverError("Cab filter/output state could not be verified.")
            }
            values["hpf_display"] = "Off"
            values["lpf_display"] = "Off"
        }
        return values
    }

    @MainActor
    static func pageReceipt(_ cortex: CortexControl, rows: [[CGRect]],
                            destination: URL, cab: Bool, page: Int) async throws -> [String: String] {
        let sliders = try cortex.sliders(in: rows)
        var values = sliders.mapValues(\.valueText)
        let screenshot = try await cortex.screenshot()
        let tree = try cortex.elements()
        let region = try cortex.editorHeader(in: rows)
        for (index, element) in tree.enumerated() where element.role == "AXGroup" {
            guard let marker = element.frame, marker.minY > region.minY,
                  marker.minX > rows[0][0].minX - 80, (20...40).contains(marker.width),
                  (40...150).contains(marker.height), index + 2 < tree.count,
                  tree[index+1].role == "AXStaticText", let first = tree[index+1].frame,
                  abs(first.minX - marker.maxX - 10) < 3,
                  abs(first.minY - marker.minY) < 3 else { continue }
            let choices = tree[(index + 1)...].prefix { choice in
                guard choice.role == "AXStaticText", let f = choice.frame else { return false }
                return abs(f.minX - first.minX) < 2 && f.maxY <= marker.maxY + 3
            }
            guard choices.count >= 2, let last = choices.last?.frame,
                  abs(last.maxY - marker.maxY) < 4,
                  let heading = tree[..<index].reversed().first(where: {
                      $0.role == "AXStaticText"
                  }), let h = heading.frame, h.midY < first.midY,
                  h.minX <= marker.minX, h.maxX >= first.minX else {
                throw DriverError("Switch heading is unavailable.")
            }
            func ringPixels(_ f: CGRect) -> Int {
                let area = CGRect(x: f.minX - 34, y: f.minY, width: 29, height: f.height)
                return cortex.matchingPixels(in: area, screenshot: screenshot) { rgb in
                    let light = max(rgb.redComponent, rgb.greenComponent, rgb.blueComponent)
                    let dark = min(rgb.redComponent, rgb.greenComponent, rgb.blueComponent)
                    return light > 0.45 && light - dark > 0.35
                }
            }
            let counts = choices.map { ringPixels($0.frame!) }
            let selected = zip(choices, counts).filter { $0.1 >= 4 }
            guard selected.count == 1, values[normalized(heading.valueText)] == nil else {
                throw DriverError("Cannot prove \(heading.valueText) switch position (\(counts)).")
            }
            let raw = selected[0].0.valueText
            values[normalized(heading.valueText)] = ["on", "off"].contains(raw.lowercased())
                ? raw.capitalized : raw
        }
        if cab {
            values = try await cabParameters(cortex, rows: rows, page: page, tree: tree,
                                             screenshot: screenshot)
        } else {
            let window = try cortex.windowFrame()
            let popups = tree.filter {
                $0.role == "AXPopUpButton" && $0.frame.map {
                    $0.minX >= region.minX && $0.maxX <= window.maxX &&
                    $0.minY > region.minY + 45 && $0.midY < window.maxY - 40
                } == true
            }
            for popup in popups {
                let f = popup.frame!
                let headings = tree.filter {
                    $0.role == "AXStaticText" && $0.frame.map {
                        ($0.minX...$0.maxX).contains(f.midX) && $0.midY < f.midY &&
                        f.midY - $0.midY < 130
                    } == true
                }.sorted { $0.frame!.midY > $1.frame!.midY }
                guard let heading = headings.first, !popup.valueText.isEmpty,
                      values[normalized(heading.valueText)] == nil else {
                    throw DriverError("Amplifier menu readback is unavailable.")
                }
                values[normalized(heading.valueText)] = popup.valueText
            }
            let rawSliders = tree.filter {
                $0.role == "AXSlider" && $0.frame.map {
                    $0.minX >= region.minX && $0.maxX <= window.maxX &&
                    $0.minY > region.minY + 45 && $0.midY < window.maxY - 40
                } == true
            }
            guard rawSliders.count == sliders.count else {
                throw DriverError("Incomplete amplifier slider readback.")
            }
            if window.width == 1305 && window.height == 958 {
                let headings = tree.filter {
                    $0.role == "AXStaticText" && $0.frame.map {
                        $0.minX >= window.minX + 320 && $0.width > 70 &&
                        min(abs($0.minY - window.minY - 661),
                            abs($0.minY - window.minY - 792)) < 3
                    } == true
                }
                guard headings.allSatisfy({ values[normalized($0.valueText)] != nil }) else {
                    throw DriverError("An amplifier control heading was not represented in readback.")
                }
            }
        }
        guard !values.isEmpty else { throw DriverError("No editor parameters exposed.") }
        let png = NSBitmapImageRep(cgImage: screenshot.0).representation(using: .png, properties: [:])
        guard let png else { throw DriverError("Cannot encode readback image.") }
        try png.write(to: destination.appendingPathExtension("png"), options: .withoutOverwriting)
        let dump = tree.map {
            [$0.role, $0.title, $0.descriptionText, $0.valueText,
             $0.frame.map { String(describing: $0) } ?? ""].joined(separator: "\t")
        }.joined(separator: "\n")
        try Data(dump.utf8).write(to: destination.appendingPathExtension("ax.txt"),
                                   options: .withoutOverwriting)
        return values
    }

    @MainActor
    static func receipt(_ cortex: CortexControl, model: String, rows: [[CGRect]],
                        destination: URL, verifyAllPages: Bool) async throws -> [String: String] {
        _ = try await editorName(cortex, model, rows)
        let pages = max(1, try pageButtons(cortex, rows: rows).count)
        let cab = model.hasSuffix(" (M)")
        guard !cab || pages == 2 else { throw DriverError("Expected two-page mono cab editor.") }
        var values: [String: String] = [:]
        // Cab page 2 exposes every microphone control and the three extra filter/output knobs.
        // On model selection, also preserve page 1 and prove its shared microphone readback.
        let first = cab && !verifyAllPages ? 2 : 1
        for page in first...pages {
            try await selectPage(cortex, model: model, rows: rows, page: page)
            let prefix = page == first ? destination : destination.appendingPathExtension("page-\(page)")
            let actual = try await pageReceipt(cortex, rows: rows, destination: prefix,
                                               cab: cab, page: page)
            guard values.keys.allSatisfy({ actual[$0] == nil || (cab && actual[$0] == values[$0]) }) else {
                throw DriverError("Duplicate editor parameter across pages.")
            }
            values.merge(actual) { first, _ in first }
        }
        if pages > 1 && !cab { try await selectPage(cortex, model: model, rows: rows, page: 1) }
        return values
    }

    @MainActor
    static func choose(_ cortex: CortexControl, label: String, occurrence: Int? = nil) async throws {
        let win = try cortex.windowFrame()
        let pane = CGRect(x: win.minX + 65, y: win.minY + 85,
                          width: 255, height: win.height - 130)
        var previous: [String] = []
        for direction: Int32 in [480, -480] {
            for _ in 0..<32 {
                let rows = try await safe(cortex)
                if occurrence != nil {
                    try cortex.assertFrontmost("reading the two identified truncated sidebar rows")
                    guard CGWarpMouseCursorPosition(rows[0][3].center) == .success else {
                        throw DriverError("Could not move the pointer away from truncated labels.")
                    }
                    try await cortex.pause(0.1)
                }
                let lines = try await cortex.lines(in: pane)
                let matches = lines.filter { $0.text == label }
                if let occurrence, matches.count == 2 {
                    let ordered = matches.sorted { $0.frame.minY < $1.frame.minY }
                    try await cortex.click(ordered[occurrence - 1].frame.center)
                    return
                }
                if occurrence != nil && !matches.isEmpty {
                    throw DriverError("The two identified truncated model rows are not both visible.")
                }
                guard matches.count <= 1 else { throw DriverError("Ambiguous model label \(label).") }
                if let match = matches.first {
                    try await cortex.click(match.frame.center)
                    return
                }
                let current = lines.map(\.text)
                if current == previous { break }
                previous = current
                try await cortex.scroll(at: pane.center, pixels: direction)
            }
            previous = []
        }
        throw DriverError("Exact sidebar label not visible: \(label).")
    }

    @MainActor
    static func run() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard args.count >= 5 else {
            throw DriverError("Usage: LOCK_DIR RECEIPT_PREFIX read|set|select|sidebar MODEL CELL [knob=value ...]")
        }
        let lock = URL(fileURLWithPath: args[0])
        guard FileManager.default.fileExists(atPath: lock.appendingPathComponent("owner").path),
              AXIsProcessTrusted(), CGPreflightScreenCaptureAccess(), CGPreflightPostEventAccess(),
              let index = Int(args[4]), (1...2).contains(index)
        else { throw DriverError("Missing lock, permissions, or scratch cell index.") }
        let destination = URL(fileURLWithPath: args[1])
        let action = args[2], model = args[3]
        var fields = Array(args.dropFirst(5))
        let blockCount: Int
        if let first = fields.first, first.hasPrefix("--blocks="),
           let n = Int(first.dropFirst("--blocks=".count)), (index...2).contains(n) {
            blockCount = n
            fields.removeFirst()
        } else {
            blockCount = index
        }
        let cortex = try CortexControl.running()
        var rows = try await safe(cortex)
        try await cortex.activate()
        rows = try await safe(cortex)
        if action == "sidebar" {
            try await choose(cortex, label: model)
            _ = try await safe(cortex)
            print("Sidebar selection verified in scratch grid.")
            return
        }
        if action == "category" {
            guard ["AMP", "CAB", "PLUGINS"].contains(model) else {
                throw DriverError("Unsupported category.")
            }
            try await cortex.click(rows[0][index - 1].center)
            _ = try await safe(cortex)
            let win = try cortex.windowFrame()
            let pane = CGRect(x: win.minX, y: win.minY + 80, width: 325,
                              height: win.height - 125)
            let lines = try await cortex.lines(in: pane)
            if let label = lines.first(where: { $0.text == model }) {
                // A tall category list row is selectable. An existing list's header is already open.
                if label.frame.midY > win.minY + 125 {
                    try await cortex.click(label.frame.center)
                }
            } else {
                guard lines.contains(where: { ["PLUGINS", "AMP", "CAB"].contains($0.text) &&
                                               $0.frame.midY < win.minY + 125 }) else {
                    throw DriverError("Sidebar category layout not identified.")
                }
                let y = ["PLUGINS": 134.0, "AMP": 227.0, "CAB": 414.0][model]!
                try await cortex.click(CGPoint(x: win.minX + 34, y: win.minY + y))
            }
            _ = try await cortex.wait("Requested category did not open.") {
                let visible = try await cortex.lines(in: pane)
                return visible.contains(where: {
                    $0.text == model && $0.frame.midY < win.minY + 125
                }) ? true : nil
            }
            _ = try await safe(cortex)
            print("Category verified: \(model).")
            return
        }
        if action == "select" {
            var sidebarLabel: String?
            var occurrence: Int?
            var expectedOld: String?
            for field in fields {
                if field.hasPrefix("--sidebar-label="), sidebarLabel == nil {
                    sidebarLabel = String(field.dropFirst("--sidebar-label=".count))
                } else if field.hasPrefix("--sidebar-occurrence="), occurrence == nil,
                          let n = Int(field.dropFirst("--sidebar-occurrence=".count)),
                          (1...2).contains(n) {
                    occurrence = n
                } else if field.hasPrefix("--old-model="), expectedOld == nil {
                    expectedOld = String(field.dropFirst("--old-model=".count))
                } else {
                    throw DriverError("Unexpected model selection argument.")
                }
            }
            guard occurrence == nil || sidebarLabel != nil else {
                throw DriverError("A row occurrence requires an observed truncated label.")
            }
            try await cortex.click(rows[0][index - 1].center)
            _ = try await safe(cortex)
            let header = try cortex.editorHeader(in: rows)
            func modelHeader(_ line: String) -> Bool {
                line.hasPrefix("Guitar Amplifier ") || line.hasPrefix("Bass Amplifier ") ||
                line.hasPrefix("G Cab ") || line.hasPrefix("Guitar Cabinet ")
            }
            let old: [String]
            if let expectedOld {
                old = [try await editorName(cortex, expectedOld, rows)]
            } else {
                let oldFull = try await cortex.lines().filter { header.contains($0.frame.center) }
                    .map(\.text).filter(modelHeader)
                old = oldFull.count == 1 ? oldFull :
                    try await cortex.lines(in: header).map(\.text).filter(modelHeader)
            }
            try await choose(cortex, label: sidebarLabel ?? model, occurrence: occurrence)
            try await cortex.pause(0.35)
            let full = try await cortex.lines()
            let visible = full.map(\.text)
            let audition = visible.filter { $0.hasPrefix("Auditioning.") }
            if !audition.isEmpty {
                let requested = modelLines(model).map { $0 + "*" }
                guard old.count == 1 else { throw DriverError("Unexpected old editor identity.") }
                var oldForms = old
                if old[0].hasPrefix("G Cab (M) ") {
                    // The mono cab editor and replacement banner use different headings.
                    let base = old[0].dropFirst("G Cab (M) ".count)
                    oldForms.append("Cabsim Guitar (M) \(base) (M)")
                }
                // A fresh read-only OCR check can resolve an ambiguous glyph without another
                // selection action. The old and new labels must still match in full.
                _ = try await cortex.wait("Unexpected model audition identity.", seconds: 4) {
                    let current = try await cortex.lines()
                    let banners = current.map(\.text).filter { $0.hasPrefix("Auditioning.") }
                    guard banners.count == 1 else { return nil as Bool? }
                    let banner = banners[0].trimmingCharacters(in: CharacterSet(charactersIn: " |"))
                    guard banner.contains("Press Esc to cancel or Enter to accept."),
                          oldForms.contains(where: { banner.hasSuffix("(Replacing " + $0 + ")") })
                    else { return nil }
                    let editors = current.filter { header.contains($0.frame.center) }.map(\.text)
                    if editors.filter({ requested.contains($0) }).count == 1 { return true }
                    let cropped = try await cortex.lines(in: header).map(\.text)
                    return cropped.filter({ requested.contains($0) }).count == 1 ? true : nil
                }
                _ = try await safe(cortex, slotRequired: false)
                try cortex.assertFrontmost("accepting the identified scratch block audition")
                try await cortex.key(36, foreground: true)
            }
            _ = try await cortex.wait("The requested model editor did not appear.", seconds: 5) {
                try? await editorName(cortex, model, rows)
            }
        } else if action == "inspect" {
            try await cortex.click(rows[0][index - 1].center)
            _ = try await editorName(cortex, model, rows)
        } else if action == "set" {
            if (try? await editorName(cortex, model, rows)) == nil {
                try await cortex.click(rows[0][index - 1].center)
            }
            _ = try await editorName(cortex, model, rows)
            try await selectPage(cortex, model: model, rows: rows, page: 1)
            var requested: [(String, Double)] = []
            for field in fields {
                let pair = field.split(separator: "=", maxSplits: 1)
                guard pair.count == 2, let value = Double(pair[1]), value.isFinite else {
                    throw DriverError("Unknown numeric knob: \(field).")
                }
                requested.append((normalized(String(pair[0])), value))
            }
            let pages = max(1, try pageButtons(cortex, rows: rows).count)
            var locations: [String: Int] = [:]
            for page in 1...pages {
                try await selectPage(cortex, model: model, rows: rows, page: page)
                let sliders = try cortex.sliders(in: rows)
                for (name, _) in requested where sliders[name] != nil {
                    guard locations[name] == nil else {
                        throw DriverError("Ambiguous numeric knob across pages: \(name).")
                    }
                    locations[name] = page
                }
            }
            guard locations.count == requested.count else {
                throw DriverError("Unknown or repeated numeric knobs: \(fields).")
            }
            for page in 1...pages where locations.values.contains(page) {
                try await selectPage(cortex, model: model, rows: rows, page: page)
                let sliders = try cortex.sliders(in: rows)
                for (name, value) in requested where locations[name] == page {
                    guard let slider = sliders[name] else {
                        throw DriverError("The numeric knob disappeared: \(name).")
                    }
                    _ = try await safe(cortex)
                    try cortex.assertFrontmost("setting the identified knob")
                    try slider.set(kAXValueAttribute, knobWireValue(value) as CFString)
                    _ = try await cortex.wait("Knob readback mismatch: \(name)=\(value)") {
                        guard let actual = numericValue(slider.valueText), abs(actual - value) < 0.049
                        else { return nil as Double? }
                        return actual
                    }
                }
            }
        } else if action != "read" {
            throw DriverError("Unknown action.")
        }
        rows = try await safe(cortex)
        try await cortex.verifyBlockCount(blockCount, rows: rows)
        let parameters = try await receipt(cortex, model: model, rows: rows, destination: destination,
                                           verifyAllPages: action == "select")
        let json = try JSONSerialization.data(
            withJSONObject: ["slot": "9A", "name": model, "cell": index,
                             "parameters": parameters, "route": "USB 5 -> USB 3/4",
                             "master": 50, "cortex_control_version": "4.1.0"],
            options: [.prettyPrinted, .sortedKeys])
        try json.write(to: destination.appendingPathExtension("json"), options: .withoutOverwriting)
        FileHandle.standardOutput.write(json)
        print()
    }
}
