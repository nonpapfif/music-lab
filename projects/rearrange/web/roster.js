import { button, el, element, field, input, select } from "./dom.js";
const instruments = ["guitar", "keys", "synth", "bass", "drums", "vocals"];
export function roster(profile) {
    const container = element("players");
    container.replaceChildren();
    const name = element("lineup-name");
    name.value = profile.name;
    name.oninput = () => {
        profile.name = name.value;
    };
    profile.players.forEach((player, index) => {
        const row = el("details");
        row.className = "player";
        const header = el("summary");
        function heading() {
            header.replaceChildren(document.createTextNode(player.id || "Performer"), el("small", `${player.instrument} · Level ${player.level}`));
        }
        heading();
        const fields = el("div");
        fields.className = "player-fields";
        const numeric = (title, n, min, max, set) => {
            const control = input(n, (s) => {
                set(Number(s));
                heading();
            }, "number");
            control.min = String(min);
            control.max = String(max);
            return field(title, control);
        };
        fields.append(field("Performer", input(player.id, (v) => {
            player.id = v;
            heading();
        })), field("Instrument", select(instruments, player.instrument, (v) => {
            player.instrument = v;
            heading();
        })), numeric("Skill level", player.level, 1, 5, (n) => {
            player.level = n;
        }), field("Roles (comma-separated)", input(player.roles.join(", "), (v) => {
            player.roles = v
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean);
        })), numeric("Lowest MIDI note", player.range[0], 12, 127, (n) => {
            player.range[0] = n;
        }), numeric("Highest MIDI note", player.range[1], 12, 127, (n) => {
            player.range[1] = n;
        }), numeric("Simultaneous notes", player.polyphony, 1, 116, (n) => {
            player.polyphony = n;
        }), numeric("Switch rest (bars)", player.switch_rest_bars ?? 1, 0, 16, (n) => {
            player.switch_rest_bars = n;
        }), field("Equipment", input(player.equipment ?? "", (v) => {
            if (v.trim())
                player.equipment = v.trim();
            else
                delete player.equipment;
        })));
        const singing = el("input");
        singing.type = "checkbox";
        singing.checked = player.can_sing_backing === true;
        const backing = el("div");
        backing.className = "player-fields";
        backing.hidden = !singing.checked;
        const range = player.backing_range ?? [48, 72];
        backing.append(numeric("Backing low note", range[0], 12, 127, (n) => {
            range[0] = n;
            player.backing_range = range;
        }), numeric("Backing high note", range[1], 12, 127, (n) => {
            range[1] = n;
            player.backing_range = range;
        }), numeric("Backing vocal skill", player.backing_level ?? 2, 1, 5, (n) => {
            player.backing_level = n;
        }));
        singing.onchange = () => {
            player.can_sing_backing = singing.checked;
            backing.hidden = !singing.checked;
            if (singing.checked) {
                player.backing_range = range;
                player.backing_level ??= 2;
            }
        };
        const simplify = el("input");
        simplify.type = "checkbox";
        simplify.checked = player.simplify ?? false;
        simplify.onchange = () => {
            player.simplify = simplify.checked;
        };
        fields.append(field("Effects processor", input(player.processor ?? "", (v) => {
            if (v.trim())
                player.processor = v.trim();
            else
                delete player.processor;
        })), field("Available effects (comma-separated)", input((player.available_effects ?? []).join(", "), (v) => {
            player.available_effects = v
                .split(",")
                .map((x) => x.trim())
                .filter(Boolean);
        })), field("Allow simplification", simplify), field("Can sing backing while playing", singing));
        const alternate = player.alternates?.[0];
        fields.append(field("Second instrument", select(["None", ...instruments], alternate?.instrument ?? "None", (v) => {
            const rest = player.alternates?.slice(1) ?? [];
            player.alternates =
                v === "None" ? rest : [{ ...alternate, instrument: v }, ...rest];
        })));
        const remove = button("Remove performer", () => {
            profile.players.splice(index, 1);
            roster(profile);
        });
        remove.className = "text-button";
        row.append(header, fields, backing, remove);
        container.append(row);
    });
}
export function newPlayer(n) {
    return {
        id: `Player ${n}`,
        instrument: "keys",
        roles: ["harmony"],
        level: 3,
        range: [48, 84],
        polyphony: 4,
    };
}
