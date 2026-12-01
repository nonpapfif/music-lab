/** @import { Document } from "../frontend/model.js" */

import { button, el, option } from "./dom.js";
import { time } from "./model.js";
/**
 * @param {unknown} value
 * @returns {string}
 */
export function measurements(value) {
	if (!value || typeof value !== "object") return "";
	const fields = Object.entries(value).filter(
		([key, v]) =>
			v != null &&
			key !== "limitation" &&
			(typeof v === "number" ||
				(typeof v === "string" && v !== "undetermined")),
	);
	return fields.map(([k, v]) => `${k.replaceAll("_", " ")}: ${v}`).join(" · ");
}
/**
 * @param {Document} source
 * @param {HTMLElement} target
 * @param {string} base
 */
export function sourceSummary(source, target, base) {
	if (source.first_downbeat) {
		const d = source.first_downbeat;
		target.append(
			el(
				"p",
				`First downbeat: ${d.seconds.toFixed(3)} s · ${d.method.replaceAll("_", " ")}${d.uncertain ? " · review timing" : ""}`,
			),
		);
	}
	if (source.key_candidate)
		target.append(el("p", `Key candidate · ${source.key_candidate}`));
	const status = source.note_model_status;
	if (status === "checkpoint_absent" || status === "runtime_absent") {
		const missing =
			status === "checkpoint_absent"
				? "model checkpoint"
				: "runtime package onnxruntime";
		target.append(
			el(
				"p",
				`The Basic Pitch ${missing} is missing. Results use the simpler DSP analysis.`,
			),
		);
	}
	/** @type {Map<string, number>} */
	const roles = new Map();
	for (const p of source.phrases)
		roles.set(p.role, (roles.get(p.role) ?? 0) + 1);
	target.append(
		el("p", [...roles].map(([role, n]) => `${role} (${n})`).join(" · ")),
	);
	for (const t of source.tracks ?? []) {
		const d = el("details");
		d.append(el("summary", `${t.name} · ${t.origin.replaceAll("_", " ")}`));
		d.append(
			el(
				"p",
				`RMS relative to mix: ${t.mix_relative_rms_db} dB. Transcription: ${t.transcription_backend ?? "spectral"}.`,
			),
		);
		const energy = t.bar_rms_dbfs ?? [];
		if (energy.length) {
			const strip = el("div");
			strip.className = "energy-strip";
			strip.setAttribute("role", "img");
			strip.setAttribute(
				"aria-label",
				`Bar energy from ${Math.min(...energy).toFixed(1)} to ${Math.max(...energy).toFixed(1)} dBFS`,
			);
			const stride = Math.max(1, Math.ceil(energy.length / 96));
			for (let i = 0; i < energy.length; i += stride) {
				const level = Math.max(...energy.slice(i, i + stride));
				const bar = el("span");
				bar.style.height = `${Math.max(3, Math.min(100, ((level + 72) / 72) * 100))}%`;
				bar.title = `Bars ${i + 1}–${Math.min(i + stride, energy.length)}: ${level} dBFS peak bar RMS`;
				strip.append(bar);
			}
			d.append(el("small", "Bar energy (RMS, dBFS)"), strip);
		}
		const fx = measurements(t.effects);
		if (fx) d.append(el("p", fx));
		target.append(d);
	}
	const info = el("details");
	info.append(el("summary", "Source provenance and limitations"));
	for (const text of source.limitations ?? []) info.append(el("p", text));
	const original = el("a", "Download original source evidence");
	original.href = `${base}/original`;
	info.append(original);
	target.append(info);
}
/**
 * @param {HTMLElement} target
 * @param {number} page
 * @param {number} total
 * @param {(page: number) => void} update
 */
export function pageControls(target, page, total, update) {
	const group = el("div");
	group.className = "actions";
	const prev = button("Previous", () => update(page - 1)),
		next = button("Next", () => update(page + 1));
	prev.disabled = page === 0;
	next.disabled = (page + 1) * 20 >= total;
	group.append(
		prev,
		el(
			"span",
			`${total ? page * 20 + 1 : 0}–${Math.min((page + 1) * 20, total)} of ${total}`,
		),
		next,
	);
	target.append(group);
}
/**
 * @param {Document} source
 * @param {HTMLSelectElement} picker
 * @param {string} wanted
 */
export function sectionOptions(source, picker, wanted) {
	picker.replaceChildren(
		option("all", "All sections"),
		...(source.sections ?? []).map((s, i) =>
			option(String(i), `${s.name} · bars ${s.start_bar}–${s.end_bar}`),
		),
	);
	picker.value = Array.from(picker.options).some((x) => x.value === wanted)
		? wanted
		: "all";
	const section = source.sections?.[Number(picker.value)];
	return picker.value === "all" ? undefined : section;
}
/**
 * @param {Document} source
 * @param {string} index
 */
export function sectionDetail(source, index) {
	const section = source.sections?.[Number(index)];
	if (!section || index === "all") return "";
	const bar = source.timeline.find((b) => b.bar === section.start_bar);
	return [
		bar ? `Starts ${time(bar.start)}` : "",
		measurements(section.evidence),
	]
		.filter(Boolean)
		.join(" · ");
}
