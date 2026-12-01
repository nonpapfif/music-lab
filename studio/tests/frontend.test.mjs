import assert from "node:assert/strict";
import test from "node:test";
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
