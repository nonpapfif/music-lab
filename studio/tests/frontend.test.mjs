import assert from "node:assert/strict";
import test from "node:test";
import { sourceSummary } from "../web/evidence.js";
import { formatCells, parseCells, time, uncertain } from "../web/model.js";

test("evidence rows preserve chords, rests and missing phrases", () => {
	for (const cells of [null, [[48, 55], [], [60], []]]) {
		assert.deepEqual(parseCells(formatCells(cells), 4), cells);
	}
	for (const invalid of ["10 60 61 62", "60+60 - - -", "60 - -", "60+X - - -"])
		assert.throws(() => parseCells(invalid, 4));
});
test("uncertainty filtering keeps missing and low-confidence rows", () => {
	assert.equal(uncertain({ cells: null, confidence: 1 }), true);
	assert.equal(uncertain({ cells: [[]], confidence: 0.3 }), true);
	assert.equal(uncertain({ cells: [[]], confidence: 0.9 }), false);
	assert.equal(time(65.5), "1:05.5");
});

test("partial bars accept audible steps and refuse pitches in silent padding", () => {
	assert.deepEqual(parseCells("60 -", 4, 2), [[60], [], [], []]);
	assert.deepEqual(parseCells("- - - -", 4, 2), [[], [], [], []]);
	assert.throws(() => parseCells("- - 60 -", 4, 2), /padding/);
});

test("source review shows the missing note model for the current analysis only", (t) => {
	const createElement = (tag) => ({
		tag,
		children: [],
		append(...children) {
			this.children.push(...children);
		},
		replaceChildren() {
			this.children.length = 0;
		},
	});
	globalThis.document = { createElement };
	t.after(() => {
		delete globalThis.document;
	});
	const summary = createElement("div");
	const checkpoint =
		"The Basic Pitch model checkpoint is missing. Results use the simpler DSP analysis.";
	const runtime =
		"The Basic Pitch runtime package onnxruntime is missing. Results use the simpler DSP analysis.";
	for (const [status, warning] of [
		["checkpoint_absent", checkpoint],
		["runtime_absent", runtime],
		["ready", null],
		["dsp_requested", null],
		["no_eligible_instrument", null],
		["custom_transcriber", null],
		["future_status", null],
		["checkpoint_absent", checkpoint],
		[undefined, null],
	]) {
		summary.replaceChildren();
		const source = { phrases: [] };
		if (status !== undefined) source.note_model_status = status;
		sourceSummary(source, summary, "/session");
		const paragraphs = summary.children
			.filter((node) => node.tag === "p" && node.textContent)
			.map((node) => node.textContent);
		assert.deepEqual(paragraphs, warning ? [warning] : [], String(status));
	}
});
