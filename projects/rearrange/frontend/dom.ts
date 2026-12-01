export function el<K extends keyof HTMLElementTagNameMap>(
	tag: K,
	content?: string,
) {
	const node = document.createElement(tag);
	if (content !== undefined) node.textContent = content;
	return node;
}
export function element<T extends HTMLElement>(id: string): T {
	const node = document.getElementById(id);
	if (!node) throw Error(`Missing control ${id}`);
	return node as T;
}
export function option(value: string, label: string) {
	return new Option(label, value);
}
export function button(label: string, action: () => void) {
	const node = el("button", label);
	node.type = "button";
	node.onclick = action;
	return node;
}
export function field(title: string, input: HTMLElement) {
	const label = el("label", title);
	label.append(input);
	return label;
}
export function input(
	value: string | number,
	change: (value: string) => void,
	type = "text",
) {
	const node = el("input");
	node.type = type;
	node.value = String(value);
	node.oninput = () => change(node.value);
	return node;
}
export function select(
	values: string[],
	active: string,
	change: (name: string) => void,
) {
	const node = el("select");
	node.append(...values.map((v) => option(v, v)));
	node.value = active;
	node.onchange = () => change(node.value);
	return node;
}
