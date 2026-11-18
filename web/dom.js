export function el(tag, content) {
    const node = document.createElement(tag);
    if (content !== undefined)
        node.textContent = content;
    return node;
}
export function element(id) {
    const node = document.getElementById(id);
    if (!node)
        throw Error(`Missing control ${id}`);
    return node;
}
export function option(value, label) {
    return new Option(label, value);
}
export function button(label, action) {
    const node = el("button", label);
    node.type = "button";
    node.onclick = action;
    return node;
}
export function field(title, input) {
    const label = el("label", title);
    label.append(input);
    return label;
}
export function input(value, change, type = "text") {
    const node = el("input");
    node.type = type;
    node.value = String(value);
    node.oninput = () => change(node.value);
    return node;
}
export function select(values, active, change) {
    const node = el("select");
    node.append(...values.map((v) => option(v, v)));
    node.value = active;
    node.onchange = () => change(node.value);
    return node;
}
