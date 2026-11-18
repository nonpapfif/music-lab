"""ToneDesk desktop interface."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any

from generate import clock
from qc_catalog import CATALOG_PATH
from qc_control import apply_native_qc
from qc_recipes import QC_PRESETS
from runtime_paths import QC_DRIVER, QC_RECALL, ROOT, SETS
from studio import DOMAINS, create

UI = json.loads((ROOT / "studio_ui.json").read_text())
KICK_BACK = SETS / "KICK BACK"


def qc_status(native: dict[str, Any]) -> list[str]:
    status = native["status"]
    lines = [UI["qc_status"][status]]
    stage = native.get("stage")
    if status != "verified" and isinstance(stage, str) and stage in UI["qc_stages"]:
        lines.append(UI["qc_stopped_at"].format(stage=UI["qc_stages"][stage]))
    error = native.get("error")
    if isinstance(error, str) and error.strip():
        lines.append(error.strip().splitlines()[0])
    for preset in native["presets"]:
        label = "qc_preset_verified" if preset["verified"] else "qc_preset_unverified"
        lines.append(UI[label].format(**preset))
    if pending := native.get("pending_preset"):
        lines.append(UI["qc_preset_unverified"].format(**pending))
    lines.append(UI["qc_listen"] if status == "verified" else UI["qc_parameter_hint"])
    return lines


class StudioApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title(UI["title"])
        root.minsize(650, 520)
        self.recording = tk.StringVar()
        self.title = tk.StringVar()
        self.channel = tk.StringVar(value="Mantra")
        self.status = tk.StringVar(value=UI["ready"])
        self.example = tk.StringVar(value=UI["example_Mantra"])
        self.hint = tk.StringVar(value=UI["vocal_hint"])
        self.channel_requests: dict[str, str] = {}
        self.visible_channel = "Mantra"
        self.output: Path | None = None
        self.native_running = False
        self.close_requested = False
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.results: queue.Queue[tuple[Path, str | None] | Exception | str] = queue.Queue()

        panel = ttk.Frame(root, padding=25)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(8, weight=1)
        ttk.Label(panel, text=UI["title"], font=("Helvetica Neue", 30, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        tools = ttk.Frame(panel)
        tools.grid(row=0, column=0, sticky="e")
        ttk.Button(tools, text=UI["sets"], command=self.show_sets).pack(side="left")
        ttk.Button(tools, text=UI["cues"], command=self.show_cues).pack(side="left", padx=6)
        ttk.Button(tools, text=UI["catalog"], command=self.show_catalog).pack(side="left")
        ttk.Label(panel, text=UI["subtitle"]).grid(row=1, column=0, sticky="w", pady=(0, 18))

        ttk.Label(panel, text=UI["input"], font=("Helvetica Neue", 13, "bold")).grid(
            row=2, column=0, sticky="w"
        )
        recording_row = ttk.Frame(panel)
        recording_row.grid(row=3, column=0, sticky="ew", pady=(4, 1))
        recording_row.columnconfigure(0, weight=1)
        ttk.Entry(recording_row, textvariable=self.recording).grid(row=0, column=0, sticky="ew")
        ttk.Button(recording_row, text=UI["browse"], command=self.choose_file).grid(
            row=0, column=1, padx=(6, 0)
        )
        ttk.Button(
            recording_row, text=UI["kick_back"], command=lambda: self.recording.set("KICK BACK")
        ).grid(row=0, column=2, padx=(6, 0))
        ttk.Label(panel, text=UI["input_hint"]).grid(row=4, column=0, sticky="w")

        channels = ttk.LabelFrame(panel, text=UI["stack"], padding=(8, 6))
        channels.grid(row=5, column=0, sticky="ew", pady=(14, 12))
        for col, name in enumerate(DOMAINS):
            ttk.Radiobutton(
                channels,
                text=UI[name],
                value=name,
                variable=self.channel,
                command=self.change_channel,
            ).grid(row=0, column=col, padx=(0, 12), sticky="w")
        ttk.Label(channels, textvariable=self.hint).grid(row=1, column=0, columnspan=3, sticky="w")

        ttk.Label(panel, text=UI["description"], font=("Helvetica Neue", 13, "bold")).grid(
            row=6, column=0, sticky="w"
        )
        ttk.Label(panel, textvariable=self.example, wraplength=590).grid(
            row=7, column=0, sticky="w", pady=(4, 1)
        )
        self.description = tk.Text(
            panel,
            wrap="word",
            height=5,
            padx=7,
            pady=7,
            font=("Helvetica Neue", 14),
            undo=True,
            highlightthickness=1,
        )
        self.description.grid(row=8, column=0, sticky="nsew")
        ttk.Label(panel, text=UI["description_hint"]).grid(row=9, column=0, sticky="w")

        names = ttk.Frame(panel)
        names.grid(row=10, column=0, sticky="ew", pady=(12, 0))
        names.columnconfigure(1, weight=1)
        ttk.Label(names, text=UI["title_label"]).grid(row=0, column=0, padx=(0, 8))
        ttk.Entry(names, textvariable=self.title).grid(row=0, column=1, sticky="ew")
        ttk.Label(names, text=UI["title_hint"]).grid(row=1, column=1, sticky="w")

        buttons = ttk.Frame(panel)
        buttons.grid(row=11, column=0, sticky="ew", pady=(14, 6))
        self.generate_button = ttk.Button(buttons, text=UI["generate"], command=self.generate)
        self.generate_button.pack(side="left")
        self.open_button = ttk.Button(
            buttons, text=UI["open"], command=self.open_folder, state="disabled"
        )
        self.open_button.pack(side="left", padx=(6, 0))
        ttk.Button(buttons, text=UI["open_cortex"], command=self.open_cortex).pack(
            side="left", padx=(6, 0)
        )
        self.permissions_button = ttk.Button(
            buttons, text=UI["qc_permissions"], command=self.request_qc_permissions
        )
        ttk.Label(panel, textvariable=self.status, wraplength=590).grid(
            row=12, column=0, sticky="ew"
        )

    def change_channel(self) -> None:
        self.channel_requests[self.visible_channel] = self.description.get("1.0", "end-1c")
        name = self.channel.get()
        self.example.set(UI[f"example_{name}"])
        self.hint.set(
            UI[{"QC": "guitar_hint", "Mantra": "vocal_hint", "MiniFreak": "synth_hint"}[name]]
        )
        if name == "QC":
            self.permissions_button.pack(side="left", padx=(6, 0))
        else:
            self.permissions_button.pack_forget()
        self.description.delete("1.0", "end")
        self.description.insert("1.0", self.channel_requests.get(name, ""))
        self.visible_channel = name

    def choose_file(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[("Audio", "*.wav *.flac *.mp3 *.aiff *.aif *.m4a *.ogg"), ("All", "*")],
        )
        if selected:
            self.recording.set(selected)

    def close(self) -> None:
        if self.native_running:
            self.close_requested = True
            self.status.set(UI["qc_close_pending"])
        else:
            self.root.destroy()

    def generate(self) -> None:
        channel = self.channel.get()
        title = self.title.get()
        reference = self.recording.get()
        description = self.description.get("1.0", "end-1c")
        self.generate_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.permissions_button.configure(state="disabled")
        self.native_running = channel == "QC"
        self.status.set(UI["working"])

        def work() -> None:
            try:
                output = create(channel, title, reference, description)
            except Exception as error:  # noqa: BLE001 - Pass worker failures to the GUI.
                self.results.put(error)
                return
            report_error = None
            if channel == "QC":
                self.results.put(UI["qc_working"])
                try:
                    apply_native_qc(output, QC_DRIVER)
                except (OSError, ValueError) as error:
                    report_error = str(error)
            self.results.put((output, report_error))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(100, self.check_result)

    def check_result(self) -> None:
        try:
            result = self.results.get_nowait()
        except queue.Empty:
            self.root.after(100, self.check_result)
            return
        if isinstance(result, str):
            if not self.close_requested:
                self.status.set(result)
            self.root.after(100, self.check_result)
            return
        self.native_running = False
        if self.close_requested:
            self.root.destroy()
            return
        self.generate_button.configure(state="normal")
        self.permissions_button.configure(state="normal")
        if isinstance(result, Exception):
            self.status.set(f"{UI['error']} {result}")
            return
        self.output, report_error = result
        self.open_button.configure(state="normal")
        try:
            report = json.loads((self.output / "Generation.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            self.status.set(f"{UI['report_error']} {error}")
            return
        status = []
        if report["channel"] == "QC":
            if report_error:
                status.append(f"{UI['qc_report_error']} {report_error}")
            else:
                status.extend(qc_status(report["native_qc"]))
        status.append(f"{UI['done']} {self.output.name}")
        if unsupported := report["unsupported"]:
            status.append(f"{UI['partial']} · " + ", ".join(unsupported))
        if report["audio"].get("audio_role") == "mix":
            status.append(UI["mix_hint"])
        if report["channel"] != "QC":
            status.append(UI["review"])
        self.status.set("\n".join(status))

    def open_cortex(self) -> None:
        if self.native_running:
            return
        result = subprocess.run(
            ["open", "-a", "Cortex Control"], check=False, capture_output=True, text=True
        )
        if result.returncode:
            self.status.set(f"{UI['no_cortex']} {result.stderr.strip()}")

    def request_qc_permissions(self) -> None:
        try:
            process = subprocess.Popen(
                [str(QC_DRIVER), "--request-permissions"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as error:
            self.status.set(f"{UI['qc_permission_error']} {error}")
            return
        self.permissions_button.configure(state="disabled")
        self.generate_button.configure(state="disabled")
        self.status.set(UI["qc_permissions_checking"])

        def check() -> None:
            if process.poll() is None:
                self.root.after(100, check)
                return
            stdout, stderr = process.communicate()
            self.permissions_button.configure(state="normal")
            self.generate_button.configure(state="normal")
            if process.returncode:
                self.status.set(f"{UI['qc_permission_error']} {stderr.strip()}")
            else:
                granted = {"Accessibility: true", "Screen Recording: true", "Input Posting: true"}
                ready = granted.issubset(stdout.splitlines())
                self.status.set(UI["qc_permissions_ready" if ready else "qc_permissions_missing"])

        self.root.after(100, check)

    def show_sets(self) -> None:
        window = tk.Toplevel(self.root)
        window.title(UI["sets"])
        window.minsize(540, 330)
        panel = ttk.Frame(window, padding=18)
        panel.pack(fill="both", expand=True)
        SETS.mkdir(parents=True, exist_ok=True)
        choices = sorted(
            (path for path in SETS.iterdir() if path.is_dir() and not path.name.startswith(".")),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        tree = ttk.Treeview(panel, show="tree", selectmode="browse")
        tree.pack(fill="both", expand=True)
        for index, path in enumerate(choices):
            tree.insert("", "end", iid=str(index), text=path.name)
        controls = ttk.Frame(panel)
        controls.pack(fill="x", pady=(8, 0))
        status = tk.StringVar()
        ttk.Label(panel, textvariable=status).pack(anchor="w", pady=(8, 0))

        def open_selected(_event: tk.Event | None = None) -> None:
            if tree.selection():
                subprocess.run(["open", str(choices[int(tree.selection()[0])])], check=True)

        def open_guide() -> None:
            if not tree.selection():
                return
            path = choices[int(tree.selection()[0])]
            for document in (path / "Guide.md", path / "Quad Cortex Settings.md"):
                if document.is_file():
                    subprocess.run(["open", str(document)], check=True)
                    return
            status.set(UI["set_guide_missing"])

        ttk.Button(controls, text=UI["open"], command=open_selected).pack(side="left")
        ttk.Button(controls, text=UI["open_guide"], command=open_guide).pack(side="left", padx=6)
        ttk.Button(controls, text=UI["cues"], command=self.show_cues).pack(side="left")
        tree.bind("<Double-Button-1>", open_selected)

    def show_cues(self) -> None:
        try:
            cues = json.loads((KICK_BACK / "effects.json").read_text())["cues"]
            presets = json.loads(QC_PRESETS.read_text())
        except (OSError, ValueError, KeyError) as error:
            self.status.set(f"{UI['no_cues']} {error}")
            return
        window = tk.Toplevel(self.root)
        window.title(UI["cues"])
        window.minsize(900, 490)
        panel = ttk.Frame(window, padding=18)
        panel.pack(fill="both", expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(0, weight=1)
        columns = ("time", "section", "guitar_preset", "lead", "backing", "synth")
        tree = ttk.Treeview(panel, columns=columns, show="headings", selectmode="browse")
        for key, width in zip(columns, (106, 140, 165, 150, 155, 135), strict=True):
            tree.heading(key, text=UI[key])
            tree.column(key, width=width)
        tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(panel, orient="vertical", command=tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        tree.configure(yscrollcommand=scrollbar.set)
        cue_help = tk.StringVar(value=UI["cue_tip"])
        for index, cue in enumerate(cues):
            tone = cue["suggested_guitar"]
            preset = presets.get(tone)
            values = (
                f"{clock(cue['start_seconds'])}–{clock(cue['end_seconds'])}",
                cue["section"],
                f"{preset['slot']} · {tone}" if preset else tone or "—",
                cue["lead"] or "—",
                cue["optional_backing"] or "—",
                cue["suggested_keyboard"] or "—",
            )
            tree.insert("", "end", iid=str(index), values=values)

        def selected_tone() -> str:
            selection = tree.selection()
            return cues[int(selection[0])]["suggested_guitar"] if selection else ""

        def selected(_event: tk.Event | None = None) -> None:
            tone = selected_tone()
            preset = presets.get(tone)
            available = preset and preset["saved_and_recalled"]
            recall_button.configure(state="normal" if available else "disabled")
            if available:
                cue_help.set(UI["cue_selected"].format(**preset))
            else:
                cue_help.set(UI["no_slot"] if tone else UI["no_guitar"])

        def recall() -> None:
            if self.native_running:
                cue_help.set(UI["qc_working"])
                return
            preset = presets.get(selected_tone())
            if not preset or not preset["saved_and_recalled"]:
                return
            try:
                result = subprocess.run(
                    [str(QC_RECALL), preset["slot"]], capture_output=True, text=True, timeout=5
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                cue_help.set(f"{UI['recall_error']} {error}")
                return
            if result.returncode:
                cue_help.set(f"{UI['recall_error']} {result.stderr.strip()}")
            else:
                cue_help.set(UI["recall_sent"].format(**preset))

        ttk.Label(panel, textvariable=cue_help).grid(row=1, column=0, sticky="w", pady=(8, 6))
        controls = ttk.Frame(panel)
        controls.grid(row=2, column=0, sticky="ew")
        recall_button = ttk.Button(
            controls, text=UI["recall"], command=recall, state="disabled"
        )
        recall_button.pack(side="left", padx=(0, 6))
        ttk.Button(controls, text=UI["open_cortex"], command=self.open_cortex).pack(side="left")
        ttk.Button(
            controls,
            text=UI["open_guide"],
            command=lambda: subprocess.run(["open", str(KICK_BACK / "Guide.md")], check=True),
        ).pack(side="left", padx=6)
        ttk.Button(
            controls,
            text=UI["open_qc_settings"],
            command=lambda: subprocess.run(
                ["open", str(KICK_BACK / "QC/Quad Cortex Settings.md")],
                check=True,
            ),
        ).pack(side="left")
        tree.bind("<<TreeviewSelect>>", selected)
        if cues:
            tree.focus("0")
            tree.selection_set("0")
            tree.focus_set()

    def show_catalog(self) -> None:
        try:
            catalog = json.loads(CATALOG_PATH.read_text())
            sheet_url = catalog.get("sheet_url")
            devices = catalog["devices"] + [
                {"name": mic["name"], "category": mic["category"], "sheet_matches": [mic]}
                for mic in catalog["sheet_only"]
            ]
        except (OSError, ValueError, KeyError) as error:
            self.status.set(f"{UI['catalog_error']} {error}")
            return
        window = tk.Toplevel(self.root)
        window.title(UI["catalog_title"])
        window.minsize(800, 405)
        panel = ttk.Frame(window, padding=18)
        panel.pack(fill="both", expand=True)
        panel.rowconfigure(2, weight=1)
        panel.columnconfigure(0, weight=1)
        query = tk.StringVar()
        ttk.Label(panel, text=UI["search"]).grid(row=0, column=0, sticky="w")
        search = ttk.Entry(panel, textvariable=query)
        search.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        search.focus_set()
        column_names = ("device", "kind", "based_on", "plugin")
        tree = ttk.Treeview(panel, columns=column_names, show="headings", selectmode="browse")
        for key, width in zip(column_names, (190, 105, 250, 150), strict=True):
            tree.heading(key, text=UI[key])
            tree.column(key, width=width)
        tree.grid(row=2, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(panel, orient="vertical", command=tree.yview)
        scrollbar.grid(row=2, column=1, sticky="ns")
        tree.configure(yscrollcommand=scrollbar.set)
        details = tk.StringVar()
        ttk.Label(panel, textvariable=details, wraplength=740).grid(
            row=3, column=0, sticky="ew", pady=(8, 4)
        )

        def refresh(*_args: str) -> None:
            tree.delete(*tree.get_children())
            details.set("")
            source_button.configure(state="disabled")
            sheet_button.configure(state="disabled")
            keywords = query.get().casefold().split()
            for index, device in enumerate(devices):
                values = tuple(
                    device.get(key) or ""
                    for key in ("name", "category", "official_basis", "required_plugin")
                )
                joined = " ".join(values).casefold()
                sheet = json.dumps(device.get("sheet_matches", []), ensure_ascii=False).casefold()
                if all(term in joined or term in sheet for term in keywords):
                    name, kind, basis, plugin = values
                    tree.insert("", "end", iid=str(index),
                                values=(name, kind, basis or UI["unlisted_basis"], plugin))

        def selected(_event: tk.Event | None = None) -> None:
            if tree.selection():
                device = devices[int(tree.selection()[0])]
                parts: list[str] = []
                matches = device.get("sheet_matches", [])
                source_button.configure(state="normal" if device.get("source_url") else "disabled")
                sheet_button.configure(state="normal" if matches and sheet_url else "disabled")
                for match in matches:
                    if match.get("based_on"):
                        parts.append(f"{UI['sheet_basis']} {match['based_on']}")
                    if match.get("match") == "editorial_cross_reference":
                        parts.append(UI["editorial_match"])
                    parts.extend(str(match[key]) for key in ("tone", "genre") if match.get(key))
                details.set(" · ".join(dict.fromkeys(parts)))

        def open_source() -> None:
            if tree.selection():
                webbrowser.open(devices[int(tree.selection()[0])]["source_url"])

        def open_sheet() -> None:
            matches = devices[int(tree.selection()[0])]["sheet_matches"]
            row = matches[0]["row"]
            webbrowser.open(f"{sheet_url}&range=A{row}:Q{row}")

        buttons = ttk.Frame(panel)
        buttons.grid(row=4, column=0, sticky="w")
        source_button = ttk.Button(buttons, text=UI["source"], command=open_source)
        source_button.pack(side="left")
        sheet_button = ttk.Button(buttons, text=UI["sheet_source"], command=open_sheet)
        sheet_button.pack(side="left", padx=6)
        query.trace_add("write", refresh)
        tree.bind("<<TreeviewSelect>>", selected)
        refresh()

    def open_folder(self) -> None:
        if self.output:
            subprocess.run(["open", str(self.output)], check=True)


if __name__ == "__main__":
    window = tk.Tk()
    StudioApp(window)
    window.mainloop()
