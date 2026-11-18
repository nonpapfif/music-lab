import { button, el, element, field, option } from "./dom.js";
import { formatCells, parseCells, time, uncertain } from "./model.js";
import { sourceSummary, sectionDetail, sectionOptions, measurements, pageControls, } from "./evidence.js";
import { variantCard } from "./materials.js";
import { newPlayer, roster } from "./roster.js";
const presets = element("preset"), history = element("history");
const player = element("player"), track = element("track");
const render = element("render"), retry = element("retry");
const form = element("upload");
let profiles = {}, profile, session;
let active = "", timer = 0, endAt = Infinity, frozen = false;
const edits = new Map();
let invalid = new Set(), media = {};
const drafts = new Map();
function saveDraft() {
    if (!session || !profile)
        return;
    localStorage.setItem(`rearrange.draft.${session.id}`, JSON.stringify({
        revision: session.revision,
        profile,
        preset: presets.value,
        edits: [...edits],
        drafts: [...drafts],
        invalid: [...invalid],
    }));
}
function restoreDraft(data) {
    const raw = localStorage.getItem(`rearrange.draft.${data.id}`);
    if (!raw)
        return;
    const saved = JSON.parse(raw);
    if (saved.profile) {
        profile = saved.profile;
        presets.value = saved.preset;
        roster(profile);
    }
    if (saved.revision !== data.revision)
        return;
    for (const [k, v] of saved.edits)
        edits.set(k, v);
    for (const [k, v] of saved.drafts)
        drafts.set(k, v);
    for (const k of saved.invalid)
        invalid.add(k);
}
element("lineup").addEventListener("input", saveDraft);
element("lineup").addEventListener("change", saveDraft);
element("lineup").addEventListener("click", saveDraft);
const prefix = () => `/api/runs/${encodeURIComponent(active)}`;
const message = (s, error = false) => {
    const status = element("status");
    status.textContent = s;
    status.classList.toggle("error", error);
};
let page = 0;
function busy() {
    return (frozen ||
        ["queued", "rendering", "analyzing"].includes(session?.status ?? ""));
}
function controls() {
    for (const control of element("phrases").querySelectorAll("input"))
        control.disabled = busy();
    element("reanalyze").hidden = !session?.inputs;
    element("reanalyze").disabled = busy();
    render.disabled = busy() || !session?.document || invalid.size > 0;
    retry.hidden =
        !session ||
            !!session.document ||
            !["interrupted", "failed"].includes(session.status) ||
            !(session.inputs || session.demo);
    for (const b of [
        element("demo"),
        element("analyze"),
    ])
        b.disabled = frozen;
}
async function api(url, init) {
    const r = await fetch(url, init);
    const data = await r.json();
    if (!r.ok)
        throw Error(typeof data.detail === "string" ? data.detail : "Request failed.");
    return data;
}
function report(error) {
    void fetch("/api/client-error", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            session: active,
            message: String(error).slice(0, 250),
        }),
    }).catch(() => undefined);
    message(error instanceof Error ? error.message : String(error), true);
}
async function action(f) {
    if (frozen)
        return;
    frozen = true;
    controls();
    try {
        await f();
    }
    catch (error) {
        report(error);
    }
    finally {
        frozen = false;
        controls();
    }
}
function view(name) {
    document.querySelectorAll(".view").forEach((v) => {
        v.hidden = v.id !== name;
    });
    document.querySelectorAll(".tab").forEach((b) => {
        b.classList.toggle("selected", b.dataset.view === name);
        b.setAttribute("aria-pressed", String(b.dataset.view === name));
    });
}
document.querySelectorAll(".tab").forEach((b) => {
    b.onclick = () => view(b.dataset.view ?? "lineup");
});
async function library() {
    const runs = await api("/api/runs");
    history.replaceChildren(option("", "New session"), ...runs.map((s) => option(s.id, s.title)));
    history.value = active;
}
function useProfile(key) {
    profile = structuredClone(profiles[key]);
    roster(profile);
}
function presetList() {
    presets.replaceChildren(...Object.entries(profiles).map(([k, p]) => option(k, p.name)));
}
presets.onchange = () => useProfile(presets.value);
element("add-player").onclick = () => {
    if (profile.players.length >= 16)
        return message("A lineup can include up to 16 performers.", true);
    profile.players.push(newPlayer(profile.players.length + 1));
    roster(profile);
    element("players")
        .querySelector("details:last-child")
        ?.setAttribute("open", "");
};
element("save-profile").onclick = () => {
    if (!profile.name.trim())
        return message("Give the lineup a name.", true);
    const key = `custom:${profile.name.trim()}`;
    profiles[key] = structuredClone(profile);
    try {
        localStorage.setItem("rearrange.presets", JSON.stringify(Object.fromEntries(Object.entries(profiles).filter(([k]) => k.startsWith("custom:")))));
        presetList();
        presets.value = key;
        message("Lineup saved on this browser.");
    }
    catch (error) {
        report(error);
    }
};
function listen() {
    element("listen").hidden = !Object.keys(media).length;
    const selected = track.value;
    track.replaceChildren(...Object.keys(media).map((k) => option(k, k)));
    if (selected in media)
        track.value = selected;
    if (track.value && player.getAttribute("src") !== media[track.value]) {
        endAt = Infinity;
        player.src = media[track.value];
    }
}
track.onchange = () => {
    endAt = Infinity;
    player.src = media[track.value];
};
player.ontimeupdate = () => {
    if (player.currentTime >= endAt) {
        player.pause();
        endAt = Infinity;
    }
};
async function audition(start, end) {
    track.value = "Reference";
    if (player.getAttribute("src") !== media.Reference)
        player.src = media.Reference;
    player.currentTime = start;
    endAt = end;
    try {
        await player.play();
    }
    catch (error) {
        report(error);
    }
}
function review() {
    const source = session?.document, list = element("phrases"), summary = element("source-summary");
    list.replaceChildren();
    summary.replaceChildren();
    if (!source) {
        summary.append(el("p", "Analyze a recording to review its source phrases."));
        return;
    }
    summary.append(el("p", `${source.tempo} BPM · ${source.beats_per_bar} beats per bar · ${source.timeline.length} bars · ${source.phrases.filter(uncertain).length} uncertain phrases`));
    sourceSummary(source, summary, prefix());
    for (const archive of [...(session?.analyses ?? [])].reverse()) {
        if (!Object.keys(archive.midi).length)
            continue;
        const details = el("details");
        details.append(el("summary", `Source transcription MIDI · revision ${archive.revision}`));
        for (const [name, file] of Object.entries(archive.midi)) {
            const p = el("p"), a = el("a", `${name} · ${file.kind.replaceAll("_", " ")}`);
            a.href = `${prefix()}/analysis/${archive.id}/midi/${encodeURIComponent(name)}`;
            p.append(a);
            details.append(p);
        }
        summary.append(details);
    }
    const picker = element("section");
    const section = sectionOptions(source, picker, picker.value);
    if (section)
        summary.append(el("p", sectionDetail(source, picker.value)));
    const filtered = element("filter").value === "uncertain";
    const rows = source.phrases.filter((p) => (!filtered || uncertain(p)) &&
        (!section || (p.bar >= section.start_bar && p.bar <= section.end_bar)));
    page = Math.min(page, Math.max(0, Math.ceil(rows.length / 20) - 1));
    pageControls(list, page, rows.length, (n) => {
        page = n;
        review();
    });
    for (const p of rows.slice(page * 20, page * 20 + 20)) {
        const item = edits.get(p.id) ?? { ...p };
        const row = el("details");
        row.className = "phrase";
        const header = el("summary", `Bar ${p.bar} · ${p.id}`);
        header.append(el("small", `${p.role} · ${p.cells === null ? "missing evidence" : p.confidence === undefined ? "unrated" : `${Math.round(p.confidence * 100)}% confidence`}`));
        const bar = source.timeline.find((b) => b.bar === p.bar);
        const full = source.beats_per_bar * source.steps_per_beat;
        const audible = bar?.cell_starts?.length ??
            (bar?.beats ? bar.beats.length * source.steps_per_beat : full);
        const notes = el("input");
        notes.disabled = busy();
        notes.value = drafts.get(p.id) ?? formatCells(item.cells);
        const required = el("input");
        required.type = "checkbox";
        required.disabled = busy();
        required.checked = item.required;
        const issue = el("p");
        issue.setAttribute("role", "status");
        const record = () => {
            if (busy())
                return;
            drafts.set(p.id, notes.value);
            try {
                const cells = parseCells(notes.value, full, audible);
                edits.set(p.id, {
                    id: p.id,
                    bar: p.bar,
                    cells,
                    required: required.checked,
                });
                invalid.delete(p.id);
                issue.textContent = "Edit will be included in the next arrangement.";
            }
            catch (error) {
                invalid.add(p.id);
                issue.textContent = String(error);
            }
            saveDraft();
            controls();
        };
        notes.oninput = record;
        required.onchange = record;
        row.append(header, el("p", p.evidence ?? "No evidence description."), field("Notes by step (+ chord, - rest, ? unknown)", notes), field("Required phrase", required), issue);
        if ("original_cells" in p)
            row.append(el("p", `Original notes: ${formatCells(p.original_cells ?? null)}. Edited steps: ${p.musician_edited_steps?.map((i) => i + 1).join(", ")}.`));
        if (p.review_cue)
            row.append(el("p", p.review_cue));
        if (p.importance !== undefined)
            row.append(el("p", `Importance: ${p.importance.toFixed(2)}${p.relative_bar_db === undefined ? "" : ` · Relative level: ${p.relative_bar_db} dB`}`));
        const fx = measurements(p.effects);
        if (fx)
            row.append(el("p", fx));
        if (audible < full)
            row.append(el("small", `Partial bar · enter ${audible} audible steps. Trailing steps are silent padding.`));
        if (bar)
            row.append(button(`Listen ${time(bar.start)}–${time(bar.end)}`, () => void audition(bar.start, bar.end)));
        list.append(row);
    }
}
for (const id of ["filter", "section"])
    element(id).onchange = () => {
        page = 0;
        review();
    };
function materials() {
    const target = element("materials");
    target.replaceChildren();
    if (!session?.arrangements.length) {
        target.append(el("p", "Generate an arrangement to download the score and performer parts."));
        return;
    }
    const count = session.arrangements.length;
    [...session.arrangements].reverse().forEach((v, i) => {
        const index = count - i;
        for (const f of v.files.filter((f) => f.endsWith(".wav") || f.endsWith(".flac")))
            media[`Guide ${index} · ${f}`] = `${prefix()}/variants/${v.id}/${f}`;
        target.append(variantCard(v, index, prefix(), (name, url) => {
            track.value = name;
            endAt = Infinity;
            player.src = url;
            void player.play().catch(report);
        }));
    });
}
function paint() {
    media = Object.fromEntries(Object.keys(session?.media ?? {}).map((k) => [
        k,
        `${prefix()}/media/${encodeURIComponent(k)}`,
    ]));
    review();
    materials();
    listen();
    controls();
}
async function refresh(key) {
    clearTimeout(timer);
    const url = `/api/runs/${encodeURIComponent(key)}`;
    const summary = session?.id === key
        ? await api(`${url}/status`)
        : undefined;
    const data = summary && session && summary.revision === session.revision
        ? { ...session, ...summary }
        : await api(url);
    if (key !== active)
        return;
    const changed = session?.id !== data.id || session?.revision !== data.revision;
    const fresh = session?.id !== data.id;
    const rendered = session?.status === "rendering" && data.status === "ready";
    session = data;
    if (fresh && data.inputs) {
        for (const k of [
            "backend",
            "bpm",
            "meter",
            "first_downbeat",
            "steps_per_beat",
        ]) {
            const input = form.elements.namedItem(k);
            if (input instanceof HTMLInputElement ||
                input instanceof HTMLSelectElement)
                input.value = String(data[k] ?? "");
        }
    }
    const audit = element("audit-link");
    audit.href = `${prefix()}/audit`;
    audit.hidden = !data.error;
    if (changed) {
        edits.clear();
        drafts.clear();
        invalid.clear();
        if (fresh)
            restoreDraft(data);
        else
            saveDraft();
    }
    if (changed || rendered)
        paint();
    else
        controls();
    message(data.error ||
        (data.status === "ready"
            ? `${data.title} · ${data.document?.tempo} BPM · Ready`
            : `${data.title} · ${data.status}…`), ["failed", "interrupted"].includes(data.status));
    if (rendered)
        view("exports");
    if (["analyzing", "rendering", "queued"].includes(data.status))
        timer = window.setTimeout(() => refresh(key).catch(report), 600);
}
async function open(key) {
    saveDraft();
    clearTimeout(timer);
    session = undefined;
    active = key;
    page = 0;
    element("section").value = "all";
    element("audit-link").hidden = true;
    edits.clear();
    drafts.clear();
    invalid.clear();
    player.pause();
    player.removeAttribute("src");
    player.load();
    paint();
    localStorage.setItem("rearrange.session", key);
    await library();
    if (key)
        await refresh(key);
    else
        message("Choose a reference or open the demo to begin.");
}
history.onchange = () => void open(history.value).catch(report);
element("demo").onclick = () => void action(async () => {
    const r = await api("/api/demo", { method: "POST" });
    await open(r.id);
});
element("mix").onchange = (e) => {
    element("file-name").textContent =
        e.target.files?.[0]?.name ?? "Choose recording";
};
element("add-stem").onclick = () => {
    const list = element("stems");
    if (list.children.length >= 8)
        return message("Up to eight aligned stems are supported.", true);
    const row = el("div");
    row.className = "stem";
    const name = el("input");
    name.required = true;
    name.pattern = "[a-z0-9_-]{1,40}";
    name.placeholder = "e.g. bass";
    const file = el("input");
    file.type = "file";
    file.accept = "audio/*";
    file.required = true;
    row.append(field("Stem label", name), field("Stem audio", file), button("Remove stem", () => row.remove()));
    list.append(row);
};
form.onsubmit = (e) => {
    e.preventDefault();
    void action(async () => {
        const data = new FormData(form);
        element("stems")
            .querySelectorAll(".stem")
            .forEach((row) => {
            const [name, file] = row.querySelectorAll("input");
            const audio = file.files?.[0];
            if (!audio)
                throw Error("Choose the stem recording.");
            data.append(`stem.${name.value}`, audio);
        });
        const result = await api("/api/runs", {
            method: "POST",
            body: data,
        });
        await open(result.id);
    });
};
element("reanalyze").onclick = () => void action(async () => {
    if (!session)
        return;
    const options = new FormData(form);
    await api(`${prefix()}/reanalyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            revision: session.revision,
            backend: options.get("backend"),
            meter: options.get("meter"),
            bpm: options.get("bpm"),
            first_downbeat: options.get("first_downbeat"),
            steps_per_beat: options.get("steps_per_beat"),
        }),
    });
    await refresh(active);
});
retry.onclick = () => void action(async () => {
    await api(`${prefix()}/retry`, { method: "POST" });
    await refresh(active);
});
render.onclick = () => void action(async () => {
    if (!session)
        return;
    await api(`${prefix()}/arrange`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            profile,
            edits: [...edits.values()],
            revision: session.revision,
        }),
    });
    session.status = "rendering";
    await refresh(active);
});
async function initialize() {
    profiles = await api("/api/profiles");
    Object.assign(profiles, JSON.parse(localStorage.getItem("rearrange.presets") ?? "{}"));
    presetList();
    presets.value = profiles["six-piece"]
        ? "six-piece"
        : Object.keys(profiles)[0];
    useProfile(presets.value);
    await library();
    const key = localStorage.getItem("rearrange.session");
    if (key && Array.from(history.options).some((o) => o.value === key))
        await open(key);
    else
        paint();
}
initialize().catch(report);
