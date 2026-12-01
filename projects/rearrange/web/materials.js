import { button, el } from "./dom.js";
function printable(url) {
    const a = el("a", "Open printable PDF");
    a.href = url;
    a.target = "_blank";
    a.rel = "noopener";
    return a;
}
export function variantCard(v, index, prefix, play) {
    const card = el("section");
    card.className = "variant";
    card.append(el("h3", `${index}. ${v.name}`));
    if (v.source_revision)
        card.append(el("small", `Based on source revision ${v.source_revision}`));
    if (v.analysis_id) {
        const a = el("a", "Original analysis");
        a.href = `${prefix}/original?analysis_id=${encodeURIComponent(v.analysis_id)}`;
        card.append(a);
    }
    const base = `${prefix}/variants/${v.id}/`;
    const groups = new Map();
    for (const file of v.files) {
        const part = /^(?:parts|practice)\/P(\d+)[.-]/.exec(file);
        const staff = file.startsWith("parts/") && part ? v.staves?.[`P${part[1]}`] : undefined;
        const label = part
            ? (staff?.owner ??
                v.players?.[Number(part[1]) - 1] ??
                `Performer ${part[1]}`)
            : file.startsWith("score.")
                ? "Full score"
                : file.startsWith("guide.") || file === "guide-effects.wav"
                    ? "Practice guide"
                    : file === "cues.md"
                        ? "Rehearsal cues & effects"
                        : "Source & decisions";
        let group = groups.get(label);
        if (!group) {
            group = el("div");
            group.className = "artifact-group";
            group.append(el("h4", label));
            groups.set(label, group);
        }
        const url = base + file.split("/").map(encodeURIComponent).join("/");
        const link = el("a", staff && staff.name !== staff.owner ? `${staff.name} · ${file}` : file);
        link.href = `${url}?download=true`;
        link.download = "";
        group.append(link);
        if (file.endsWith(".pdf"))
            group.append(printable(url));
        if (file.endsWith(".wav") || file.endsWith(".flac"))
            group.append(button(file === "guide-effects.wav"
                ? "Play guide with effects"
                : file === "guide.wav"
                    ? "Play dry guide"
                    : file.includes("-minus-one")
                        ? "Play without this performer"
                        : "Play guide", () => play(`Guide ${index} · ${file}`, url)));
        if (!["review.json", "cues.md"].includes(file))
            continue;
        const detail = el("details");
        detail.append(el("summary", file === "review.json"
            ? "Read arrangement decisions"
            : "Read rehearsal cues"));
        detail.ontoggle = async () => {
            if (!detail.open || detail.dataset.loaded)
                return;
            detail.dataset.loaded = "true";
            try {
                const r = await fetch(url);
                if (!r.ok)
                    throw Error("Could not read this artifact.");
                if (file === "cues.md")
                    detail.append(el("pre", await r.text()));
                else {
                    const data = (await r.json());
                    const counts = new Map();
                    const seen = new Set();
                    for (const d of data.decisions) {
                        if (seen.has(d.phrase))
                            continue;
                        seen.add(d.phrase);
                        counts.set(d.status, (counts.get(d.status) ?? 0) + 1);
                    }
                    detail.append(el("p", [...counts]
                        .map(([k, n]) => `${k.replaceAll("_", " ")}: ${n}`)
                        .join(" · ")));
                    const page = el("div");
                    const draw = (n) => {
                        page.replaceChildren();
                        for (const d of data.decisions.slice(n, n + 20))
                            page.append(el("p", `Bar ${d.bar} · ${d.phrase} → ${d.player ?? d.status.replaceAll("_", " ")}. ${d.reason ?? ""}`));
                        if (n > 0)
                            page.append(button("Earlier decisions", () => draw(n - 20)));
                        if (n + 20 < data.decisions.length)
                            page.append(button("More decisions", () => draw(n + 20)));
                    };
                    draw(0);
                    detail.append(page);
                }
            }
            catch (error) {
                detail.append(el("p", String(error)));
                delete detail.dataset.loaded;
            }
        };
        group.append(detail);
    }
    const ordered = [
        "Full score",
        "Practice guide",
        "Rehearsal cues & effects",
        ...(v.players ?? []),
        "Source & decisions",
    ];
    for (const label of new Set([...ordered, ...groups.keys()])) {
        const group = groups.get(label);
        if (group)
            card.append(group);
    }
    return card;
}
