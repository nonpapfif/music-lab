/** @import { ControlElement } from "../frontend/controls.js" */

/**
 * @template {keyof HTMLElementTagNameMap} K
 * @param {K} tag
 * @param {string} [content]
 */
export function el(tag, content) {
	const node = document.createElement(tag);
	if (content !== undefined) node.textContent = content;
	return node;
}
/**
 * @template {string} K
 * @param {K} id
 * @returns {ControlElement<K>}
 */
export function element(id) {
	const node = document.getElementById(id);
	if (!node) throw Error(`Missing control ${id}`);
	return /** @type {ControlElement<K>} */ (node);
}
/**
 * @param {string} value
 * @param {string} label
 */
export function option(value, label) {
	return new Option(label, value);
}
/**
 * @param {string} label
 * @param {() => void} action
 */
export function button(label, action) {
	const node = el("button", label);
	node.type = "button";
	node.onclick = action;
	return node;
}
/**
 * @param {string} title
 * @param {HTMLElement} input
 */
export function field(title, input) {
	const label = el("label", title);
	label.append(input);
	return label;
}
/**
 * @param {string | number} value
 * @param {(value: string) => void} change
 * @param {string} [type]
 */
export function input(value, change, type = "text") {
	const node = el("input");
	node.type = type;
	node.value = String(value);
	node.oninput = () => change(node.value);
	return node;
}
/**
 * @param {string[]} values
 * @param {string} active
 * @param {(name: string) => void} change
 */
export function select(values, active, change) {
	const node = el("select");
	node.append(...values.map((v) => option(v, v)));
	node.value = active;
	node.onchange = () => change(node.value);
	return node;
}
