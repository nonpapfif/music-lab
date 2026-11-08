"""Command-line entry point for preset study and editable tone drafts."""

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

from .audio import load_native, plugin_version, render, snapshot, verify_changes
from .presets import (
    DATABASE,
    Preset,
    catalog,
    digest,
    enum_label,
    enum_value,
    parameter_definitions,
    read_preset,
    resolve_preset,
)


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def output_directory(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_relative_to(Path("/Library/Arturia")):
        raise ValueError("Outputs must not be written into the Arturia installation")
    resolved.mkdir(parents=True, exist_ok=False)
    return resolved


def saved_version(preset: Preset) -> str:
    header = preset.data[: min(start for start, _ in preset.spans.values())]
    match = re.search(rb" \d{10} \d+ (\d+\.\d+\.\d+\.\d+) ", header)
    return match[1].decode() if match else "0.0.0"


def analysis(preset: Preset, definitions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    version = saved_version(preset)
    values = {}
    for key, value in preset.values.items():
        if not key.startswith(("Osc", "Vcf", "Env_", "FX", "LFO", "CycEnv", "Mx_", "Gen_")):
            continue
        definition = definitions.get(key)
        values[key] = {
            "normalized": value,
            "label": definition["label"] if definition else key,
            "enum": enum_label(definition, value, version) if definition else None,
        }
    return {
        "name": preset.name,
        "sha256": digest(preset.data),
        "saved_version": version,
        "parameter_count": len(preset.values),
        "status": "settings_read_not_listening_reviewed",
        "enum_basis": "Installed resource lists selected by saved version; not UI-verified",
        "parameters": values,
    }


def index_library(destination: Path) -> None:
    definitions = parameter_definitions()
    rows = catalog()
    presets = []
    for row in rows:
        path = Path(row["file_path"])
        item = dict(row)
        if path.is_file():
            item["analysis"] = analysis(read_preset(path), definitions)
        else:
            item["status"] = "file_missing"
        presets.append(item)
    destination = output_directory(destination)
    write_json(destination / "catalog.json", {"source": str(DATABASE), "presets": presets})
    write_json(destination / "parameters.json", definitions)
    cards = []
    for item in presets:
        if "analysis" not in item:
            continue
        params = item["analysis"]["parameters"]
        types = []
        for key in ("Osc1_Type", "Osc2_Type", "Vcf_Type", "FX1_Type", "FX2_Type", "FX3_Type"):
            value = params.get(key, {})
            types.append(f"{key}: {value.get('enum') or value.get('normalized')}")
        cards.append(
            "<tr><td>"
            + html.escape(item["name"])
            + "</td><td>"
            + html.escape(item["category"] or "")
            + "</td><td>"
            + html.escape(item["bank"] or "")
            + "</td><td>"
            + "<br>".join(html.escape(value) for value in types)
            + "</td><td>"
            + html.escape(item["comment"] or "")
            + "</td></tr>"
        )
    body = (
        """<h1>MiniFreak preset catalog</h1>
<p>Settings analysis only. An effect type does not mean the effect is enabled.
Enum names are decoded from installed versioned resource lists, not verified by ear.</p>
<input id="search" placeholder="Search presets, engines, effects, categories" size="60">
<table><thead><tr><th>Preset</th><th>Category</th><th>Bank</th><th>Settings</th>
<th>Designer description</th></tr></thead><tbody>"""
        + "".join(cards)
        + """</tbody></table>
<script>document.querySelector('#search').addEventListener('input',e=>{
const q=e.target.value.toLowerCase();document.querySelectorAll('tbody tr').forEach(r=>{
r.hidden=!r.textContent.toLowerCase().includes(q);});});</script>"""
    )
    write_html(destination / "index.html", "MiniFreak preset catalog", body)
    print(f"Indexed {len(presets)} presets: {destination}")


def write_html(path: Path, title: str, body: str) -> None:
    page = "<!doctype html><html lang='en'><meta charset='utf-8'>"
    page += "<meta name='viewport' content='width=device-width, initial-scale=1'>"
    page += f"<title>{html.escape(title)}</title>"
    page += """<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px;
background:#f8fafb;color:#172126}table{border-collapse:collapse;width:100%;margin-top:20px}
th,td{text-align:left;vertical-align:top;border-bottom:1px solid #d6dce0;padding:12px}
article{background:white;padding:20px;margin:16px 0;border:1px solid #d6dce0;border-radius:10px}
audio{width:100%;max-width:560px}pre{white-space:pre-wrap}a{color:#075ca8}</style>"""
    path.write_text(page + "<body>" + body + "</body></html>\n", encoding="utf-8")


def save_variant(
    preset: Preset, changes: dict[str, float], destination: Path, slug: str, note: int
) -> dict[str, Any]:
    changed = preset.change(changes, name=f"Lab {slug}"[:32])
    plugin = load_native(changed)
    verify_changes(plugin, changes)
    state = snapshot(plugin)
    vst_file = destination / f"{slug}.vstpreset"
    vst_file.write_bytes(plugin.preset_data)
    # Verify persisted bytes through a fresh plugin instance before rendering.
    reloaded = load_native(read_preset(vst_file))
    verify_changes(reloaded, changes)
    result = {
        "name": slug,
        "changes": changes,
        "source_sha256": digest(preset.data),
        "preset_file": vst_file.name,
        "preset_sha256": digest(vst_file.read_bytes()),
        "state_verified": True,
        "analysis": analysis(state, parameter_definitions()),
        "audio": render(reloaded, destination / f"{slug}.wav", note),
        "hardware_verified": False,
    }
    write_json(destination / f"{slug}.json", result)
    return result


def study(source: Path, destination: Path, note: int) -> None:
    original = read_preset(source)
    plugin = load_native(original)
    current = snapshot(plugin)
    destination = output_directory(destination)
    variants: list[tuple[str, dict[str, float]]] = [("original", {})]
    variants += [(f"fx{slot}-off", {f"FX{slot}_Enable": 0.0}) for slot in (1, 2, 3)]
    variants += [
        ("all-fx-off", {f"FX{slot}_Enable": 0.0 for slot in (1, 2, 3)}),
        ("cutoff-low", {"Vcf_Cutoff": 0.25}),
        ("cutoff-high", {"Vcf_Cutoff": 0.85}),
    ]
    results = []
    for name, changes in variants:
        print(f"Rendering {name}", flush=True)
        results.append(save_variant(current, changes, destination, name, note))
    manifest = {
        "source": str(source),
        "source_sha256": digest(original.data),
        "plugin_version": plugin_version(),
        "comparison": "Same note, velocity, timing and gain; no per-file normalization",
        "limitations": [
            "Free-running modulation and random engines can vary across renders",
            "Cutoff changes are not equivalent to filter bypass",
            "Effect disable is not proof of that effect being audible in the source",
            "OSC2 processors are not independent oscillator layers",
            "Renders are software output, not hardware recordings or listening reviews",
        ],
        "variants": results,
    }
    write_json(destination / "study.json", manifest)
    body = f"<h1>{html.escape(original.name)}: sound study</h1>"
    body += "<p>Compare one change at a time. All clips share a fixed gain of 0.25.</p>"
    body += "<p>Software renders, not listening-reviewed. Random modulation can differ.</p>"
    for result in results:
        body += f"<article><h2>{html.escape(result['name'])}</h2>"
        body += f"<audio controls preload='none' src='{result['audio']['file']}'></audio>"
        body += f"<pre>{html.escape(json.dumps(result['changes'], indent=2))}</pre>"
        body += f"<a href='{result['name']}.json'>Settings and measurements</a></article>"
    write_html(destination / "index.html", original.name, body)
    print(f"Study ready: {destination}")


def build(recipe_path: Path, destination: Path) -> None:
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if not isinstance(recipe, dict) or not isinstance(recipe.get("changes"), dict):
        raise ValueError("Recipe requires a changes object")
    source = resolve_preset(recipe["source"])
    original = read_preset(source)
    current = snapshot(load_native(original))
    changes = recipe["changes"]
    current.change(changes)
    note = recipe.get("note", 60)
    if not isinstance(note, int) or isinstance(note, bool) or not 0 <= note <= 127:
        raise ValueError("Recipe note must be an integer in [0, 127]")
    destination = output_directory(destination)
    write_json(destination / "recipe.json", recipe)
    result = save_variant(current, changes, destination, "draft", note)
    result["original_source"] = str(source)
    result["original_sha256"] = digest(original.data)
    result["goal"] = recipe.get("goal", "")
    result["plugin_version"] = plugin_version()
    write_json(destination / "draft.json", result)
    print(f"Draft saved and rendered: {destination}")


def basics(destination: Path) -> None:
    source = resolve_preset("Default")
    current = snapshot(load_native(read_preset(source)))
    definitions = parameter_definitions()
    version = saved_version(current)
    dry = {f"FX{slot}_Enable": 0.0 for slot in (1, 2, 3)}
    current = current.change(dry)
    variants: list[tuple[str, dict[str, float]]] = [("dry-reference", {})]
    for label in ("Basic Waves", "SuperWave", "Two Op. FM", "KarplusStr"):
        variants.append(
            (
                "osc-" + label.lower().replace(" ", "-").replace(".", ""),
                {"Osc1_Type": enum_value(definitions["Osc1_Type"], label, version)},
            )
        )
    for label in ("LP", "BP", "HP"):
        variants.append(
            (
                "filter-" + label.lower(),
                {
                    "Vcf_Type": enum_value(definitions["Vcf_Type"], label, version),
                    "Vcf_Cutoff": 0.5,
                    "Vcf_Resonance": 0.2,
                },
            )
        )
    for label in ("Chorus", "Delay", "Reverb", "Distortion"):
        variants.append(
            (
                "effect-" + label.lower(),
                {
                    "FX1_Enable": 1.0,
                    "FX1_Type": enum_value(definitions["FX1_Type"], label, version),
                    "FX1_Param1": 0.4,
                    "FX1_Param2": 0.3,
                    "FX1_Param3": 0.3,
                },
            )
        )
    destination = output_directory(destination)
    results = []
    for name, changes in variants:
        print(f"Rendering {name}", flush=True)
        results.append(save_variant(current, changes, destination, name, 60))
    write_json(
        destination / "basics.json",
        {
            "source": str(source),
            "plugin_version": version,
            "status": "rendered_not_listening_reviewed",
            "limitations": [
                "Oscillator model changes alter the meaning of Wave, Timbre and Shape",
                "FX controls are model-dependent; identical numbers do not mean equal strength",
                "Filter comparisons share cutoff and resonance, unlike the dry reference",
            ],
            "variants": results,
        },
    )
    body = "<h1>Oscillators, filters and effects</h1>"
    body += "<p>Compare within each group. All previews use C4, velocity 90 and fixed gain.</p>"
    body += "<p>Control meanings depend on the model. These are starting examples.</p>"
    for result in results:
        body += f"<article><h2>{html.escape(result['name'])}</h2>"
        body += f"<audio controls preload='none' src='{result['audio']['file']}'></audio>"
        body += f"<pre>{html.escape(json.dumps(result['changes'], indent=2))}</pre></article>"
    write_html(destination / "index.html", "MiniFreak sound basics", body)
    print(f"Basic comparisons ready: {destination}")


def edit(source: Path, destination: Path) -> None:
    preset = read_preset(source)
    destination = output_directory(destination)
    plugin = load_native(preset)
    print("Close the plugin editor to save the edited state.", flush=True)
    plugin.show_editor()
    (destination / "edited.vstpreset").write_bytes(plugin.preset_data)
    write_json(destination / "edited.json", analysis(snapshot(plugin), parameter_definitions()))
    write_json(destination / "audio.json", render(plugin, destination / "edited.wav"))
    print(f"Edited state saved: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Index installed presets and parameter definitions")
    index.add_argument("--out", type=Path, required=True)
    basic = commands.add_parser("basics", help="Render oscillator, filter and effect comparisons")
    basic.add_argument("--out", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="Read a preset's settings")
    inspect.add_argument("preset")
    compare = commands.add_parser("study", help="Render a preset and controlled variants")
    compare.add_argument("preset")
    compare.add_argument("--out", type=Path, required=True)
    compare.add_argument("--note", type=int, default=60, choices=range(128), metavar="0..127")
    draft = commands.add_parser("build", help="Generate a draft from a JSON recipe")
    draft.add_argument("recipe", type=Path)
    draft.add_argument("--out", type=Path, required=True)
    editor = commands.add_parser("edit", help="Open the MiniFreak V editor and save on close")
    editor.add_argument("preset")
    editor.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "index":
        index_library(args.out)
    elif args.command == "basics":
        basics(args.out)
    elif args.command == "inspect":
        print(
            json.dumps(
                analysis(read_preset(resolve_preset(args.preset)), parameter_definitions()),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "study":
        study(resolve_preset(args.preset), args.out, args.note)
    elif args.command == "build":
        build(args.recipe, args.out)
    elif args.command == "edit":
        edit(resolve_preset(args.preset), args.out)


if __name__ == "__main__":
    main()
