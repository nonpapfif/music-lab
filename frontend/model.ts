export interface Player {
	id: string;
	instrument: string;
	roles: string[];
	level: number;
	range: [number, number];
	polyphony: number;
	alternates?: Partial<Player>[];
	switch_rest_bars?: number;
	equipment?: string;
	simplify?: boolean;
	processor?: string;
	available_effects?: string[];
	can_sing_backing?: boolean;
	backing_range?: [number, number];
	backing_level?: number;
}
export interface Profile {
	name: string;
	players: Player[];
}
export interface Phrase {
	id: string;
	bar: number;
	role: string;
	required: boolean;
	confidence?: number;
	cells: number[][] | null;
	evidence?: string;
	effects?: unknown;
	original_cells?: number[][] | null;
	musician_edited_steps?: number[];
	importance?: number;
	instrument?: string;
	relative_bar_db?: number;
	review_required?: boolean;
	review_cue?: string;
	ranking_evidence?: unknown;
}
export interface Document {
	title: string;
	tempo: number;
	beats_per_bar: number;
	steps_per_beat: number;
	timeline: {
		bar: number;
		start: number;
		end: number;
		cell_starts?: number[];
		beats?: number[];
	}[];
	phrases: Phrase[];
	limitations?: string[];
	key_candidate?: unknown;
	first_downbeat?: {
		seconds: number;
		method: string;
		confidence?: number;
		uncertain?: boolean;
	};
	sections?: {
		name: string;
		start_bar: number;
		end_bar: number;
		evidence?: unknown;
	}[];
	tracks?: {
		name: string;
		origin: string;
		mix_relative_rms_db: number;
		bar_rms_dbfs?: number[];
		transcription_backend?: string;
		effects?: unknown;
	}[];
	tempo_candidates?: unknown[];
	chord_candidates?: unknown[];
	uncertain_regions?: unknown[];
}
export interface Variant {
	id: string;
	name: string;
	files: string[];
	players?: string[];
	staves?: Record<string, { owner: string; name: string }>;
	source_revision?: number;
	analysis_id?: string;
}
export interface Session {
	id: string;
	title: string;
	revision: number;
	status: string;
	error?: string;
	document?: Document;
	media: Record<string, string>;
	arrangements: Variant[];
	inputs?: unknown;
	backend?: string;
	bpm?: number;
	first_downbeat?: number;
	meter?: number;
	steps_per_beat?: number;
	analyses?: {
		id: string;
		revision: number;
		midi: Record<string, { kind: string; path: string }>;
	}[];
	demo?: boolean;
}
export function formatCells(cells: number[][] | null): string {
	return cells === null
		? "?"
		: cells.map((c) => (c.length ? c.join("+") : "-")).join(" ");
}
export function parseCells(
	input: string,
	size: number,
	audible = size,
): number[][] | null {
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
export function uncertain(p: Phrase): boolean {
	return (
		p.review_required ||
		p.cells === null ||
		(p.confidence !== undefined && p.confidence < 0.65)
	);
}
export function time(value: number): string {
	return `${Math.floor(value / 60)}:${(value % 60).toFixed(1).padStart(4, "0")}`;
}
