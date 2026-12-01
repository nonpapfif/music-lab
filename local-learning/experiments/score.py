"""Compare recognition of clean and scan-degraded known-answer staff music."""

import io
from argparse import Namespace
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import resvg_py
import verovio
from common import REARRANGE_ASSETS, Json, file_hash, load, use_project
from music21 import clef, key, meter, note, stream, tie
from PIL import Image, ImageOps

PROJECT = use_project("score-analysis")

from score_pdf import inspect_score, omr

HOMR_PYTHON = REARRANGE_ASSETS / "environments/score-omr/bin/python"
HOMR_PACKAGES = HOMR_PYTHON.parents[1] / "lib/python3.12/site-packages"
MODEL_FILES = tuple(
    sorted(
        [
            *(HOMR_PACKAGES / "homr").rglob("*.onnx"),
            *(HOMR_PACKAGES / "rapidocr/models").glob("*.onnx"),
        ]
    )
)
SOURCE_FILES = ("score_pdf.py", "homr_offline.py")
DEFAULT_BASELINE = {"method": "raw"}


def fixture(case: Json, work: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(case["seed"])
    source = stream.Score()
    flute = stream.Part()
    source.append(flute)
    notes = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]
    if case["key"] == 1:
        notes[3] = "F#4"
    if case["key"] == -1:
        notes[6] = "B-4"
    for measure in range(1, 5):
        bar = stream.Measure(number=measure)
        if measure == 1:
            bar.insert(0, clef.TrebleClef())
            bar.insert(0, meter.TimeSignature("4/4"))
            bar.insert(0, key.KeySignature(case["key"]))
        durations = ([1, 1, 1, 1], [0.5, 0.5, 1, 2], [1, 1, 0.5, 0.5, 1], [1, 2, 1])[
            measure - 1
        ]
        for index, beats in enumerate(durations):
            pitch = str(rng.choice(notes))
            if (measure, index) in ((2, 3), (3, 0)):
                pitch = "G4"
            event = note.Note(pitch, quarterLength=beats)
            if (measure, index) == (2, 3):
                event.tie = tie.Tie("start")
            elif (measure, index) == (3, 0):
                event.tie = tie.Tie("stop")
            bar.append(event)
        flute.append(bar)
    xml = work / "answer.musicxml"
    source.write("musicxml", fp=str(xml), makeNotation=False)
    toolkit = verovio.toolkit()
    width = {"wide": 1900, "compact": 1620, "portrait": 1450}[case["layout"]]
    toolkit.setOptions(
        {
            "pageWidth": width,
            "pageHeight": 850,
            "scale": case["scale"],
            "adjustPageHeight": True,
            "font": case["font"],
            "header": "none",
            "footer": "none",
        }
    )
    if not toolkit.loadFile(str(xml)) or toolkit.getPageCount() != 1:
        raise ValueError("Generated score did not engrave to exactly one page")
    svg = toolkit.renderToSVG(1)
    png = resvg_py.svg_to_bytes(svg_string=svg, width=1100, background="#ffffff")
    with Image.open(io.BytesIO(png)) as raw:
        image = raw.convert("L")
    bbox = ImageOps.invert(image).getbbox()
    if bbox is None:
        raise ValueError("Generated page contains no staff")
    image = ImageOps.expand(image.crop(bbox), border=80, fill=255)
    if case["mode"] == "faded":
        ink = np.array(image, dtype=float) / 255
        shift = np.linspace(-11, 10, ink.shape[1])[None, :]
        scan = np.clip(137 + 59 * ink + shift + rng.normal(0, 2.7, ink.shape), 0, 255)
        image = Image.fromarray(scan.astype(np.uint8))
    if case["mode"] == "tilted":
        tilt = float(rng.choice([-1, 1]) * rng.uniform(12, 16))
        image = image.rotate(
            tilt, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255
        )
    path = work / "scan.png"
    image.save(path)
    return xml, path


def image_for(path: Path, settings: Json, dest: Path) -> Path:
    if settings == DEFAULT_BASELINE:
        return path
    if settings != {"method": "deskew", "maximum_degrees": 18}:
        raise ValueError("Unsupported score recognition setting")
    with Image.open(path) as image:
        test = image.copy()
        test.thumbnail((550, 420))

        def line_strength(angle: float) -> float:
            aligned = test.rotate(angle, fillcolor=255)
            ink_per_row = (np.asarray(aligned) < 165).sum(axis=1, dtype=np.float64)
            return float(np.sum(ink_per_row**2))

        limit = settings["maximum_degrees"]
        coarse = max(range(-limit, limit + 1), key=line_strength)
        refined = max(np.arange(coarse - 0.75, coarse + 0.76, 0.25), key=line_strength)
        result = (
            image
            if abs(refined) < 0.4
            else image.rotate(
                float(refined),
                resample=Image.Resampling.BICUBIC,
                expand=True,
                fillcolor=255,
            )
        )
        result.save(dest)
    return dest


def analyze(path: Path, dest: Path) -> list[Json]:
    with redirect_stdout(io.StringIO()):
        inspect_score(Namespace(musicxml=path, output=dest, midi=False))
    return load(dest / "xml-analysis.json")["parts"]


def evidence_metrics(truth: list[Json], estimate: list[Json]) -> Json:
    def flatten(parts: list[Json]) -> list[tuple]:
        return [
            (
                part["part_index"],
                event["measure_index"],
                round(event["offset_in_measure"], 4),
                int(midi),
                round(event["quarter_length"], 4),
                event["voice"] or "1",
                detail["tie"] or "none",
            )
            for part in parts
            for event in part["events"]
            for midi, detail in zip(
                event["midi_pitches"], event["pitch_details"], strict=True
            )
        ]

    def f1(want: list[tuple], actual: list[tuple], indices: tuple[int, ...]) -> float:
        expected = Counter(tuple(row[i] for i in indices) for row in want)
        found = Counter(tuple(row[i] for i in indices) for row in actual)
        count = sum((expected & found).values())
        return 2 * count / max(1, len(want) + len(actual))

    want, actual = flatten(truth), flatten(estimate)
    tie_wanted = [row for row in want if row[-1] != "none"]
    tie_predicted = [row for row in actual if row[-1] != "none"]
    metrics = {
        "pitch_position_f1": f1(want, actual, (0, 1, 2, 3)),
        "duration_f1": f1(want, actual, (0, 1, 2, 3, 4)),
        "voice_f1": f1(want, actual, (0, 1, 2, 3, 5)),
        "tie_f1": f1(tie_wanted, tie_predicted, (0, 1, 2, 3, 6)),
        "measure_count_score": 1
        - abs(
            sum(p["measure_count"] for p in truth)
            - sum(p["measure_count"] for p in estimate)
        )
        / max(
            sum(p["measure_count"] for p in truth),
            sum(p["measure_count"] for p in estimate),
            1,
        ),
    }
    return {
        "score": 0.34 * metrics["pitch_position_f1"]
        + 0.29 * metrics["duration_f1"]
        + 0.14 * metrics["voice_f1"]
        + 0.14 * metrics["tie_f1"]
        + 0.09 * metrics["measure_count_score"],
        "metrics": metrics,
        "expected_notes": want,
        "recognized_notes": actual,
    }


def recognize(image: Path, dest: Path, truth: list[Json]) -> Json:
    if len(MODEL_FILES) < 6:
        raise FileNotFoundError(
            "Local homr and RapidOCR require all cached ONNX weights"
        )
    with redirect_stdout(io.StringIO()):
        omr(Namespace(image=image, output=dest, homr_python=HOMR_PYTHON, tempo=None))
    results = analyze(dest / "crop.musicxml", dest / "analysis")
    return evidence_metrics(truth, results) | {
        "image_sha256": file_hash(image),
        "recognized_xml_sha256": file_hash(dest / "crop.musicxml"),
        "runtime_log_sha256": file_hash(dest / "homr.log"),
    }


def run(case: Json, baseline: Json, candidate: Json, folder: Path) -> Json:
    source, scan = fixture(case, folder)
    truth = analyze(source, folder / "answer")
    incumbent = image_for(scan, baseline, folder / "baseline-scan.png")
    proposed = image_for(scan, candidate, folder / "candidate-scan.png")
    original = recognize(incumbent, folder / "baseline", truth)
    repeated = recognize(incumbent, folder / "baseline-replay", truth)
    improved = recognize(proposed, folder / "candidate", truth)
    wrong = evidence_metrics(truth, [])
    if wrong["score"]:
        raise ValueError("Score evaluator accepted an intentionally empty recognition")
    return {
        "case": case,
        "input_sha256": file_hash(scan),
        "labels": {
            "musicxml_sha256": file_hash(source),
            "events": original["expected_notes"],
        },
        "baseline": original,
        "baseline_repeat": repeated,
        "candidate": improved,
        "negative_control_score": wrong["score"],
    }
