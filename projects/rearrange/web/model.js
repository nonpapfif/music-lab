/** @import { Phrase } from "../frontend/model.js" */

/**
 * @param {number[][] | null} cells
 * @returns {string}
 */
export function formatCells(cells) {
	return cells === null
		? "?"
		: cells.map((c) => (c.length ? c.join("+") : "-")).join(" ");
}
/**
 * @param {string} input
 * @param {number} size
 * @param {number} [audible]
 * @returns {number[][] | null}
 */
export function parseCells(input, size, audible = size) {
	if (input.trim() === "?") return null;
	const steps = input.trim().split(/\s+/);
	if (steps.length !== size && steps.length !== audible)
		throw Error(`Enter ${size} steps, or ? for missing evidence.`);
	if (steps.slice(audible).some((step) => step !== "-"))
		throw Error(
			`Only the first ${audible} steps sound in this bar. Leave padding empty.`,
		);
	while (steps.length < size) steps.push("-");
	return steps.map((s) => {
		if (s === "-") return [];
		const tokens = s.split("+");
		const notes = tokens.map(Number);
		if (
			tokens.some((n) => !/^\d+$/.test(n)) ||
			notes.some((n) => n < 12 || n > 127) ||
			new Set(notes).size !== notes.length
		)
			throw Error("Use distinct MIDI pitches from 12 to 127.");
		return notes;
	});
}
/**
 * @param {Phrase} p
 * @returns {boolean}
 */
export function uncertain(p) {
	return (
		p.review_required ||
		p.cells === null ||
		(p.confidence !== undefined && p.confidence < 0.65)
	);
}
/**
 * @param {number} value
 * @returns {string}
 */
export function time(value) {
	return `${Math.floor(value / 60)}:${(value % 60).toFixed(1).padStart(4, "0")}`;
}
