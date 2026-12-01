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
	note_model_status?: string;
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
export interface Decision {
	bar: number;
	player?: string;
	phrase: string;
	status: string;
	reason?: string;
}
export type PhraseEdit = Pick<Phrase, "bar" | "id" | "cells" | "required">;

export interface Draft {
	revision: number;
	profile: Profile;
	preset: string;
	edits: [string, PhraseEdit][];
	drafts: [string, string][];
	invalid: string[];
}

export type SessionStatus = Pick<Session, "status" | "revision" | "error">;
