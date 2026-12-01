interface ControlElements {
	analyze: HTMLButtonElement;
	"audit-link": HTMLAnchorElement;
	demo: HTMLButtonElement;
	filter: HTMLSelectElement;
	history: HTMLSelectElement;
	"lineup-name": HTMLInputElement;
	mix: HTMLInputElement;
	player: HTMLAudioElement;
	preset: HTMLSelectElement;
	reanalyze: HTMLButtonElement;
	render: HTMLButtonElement;
	retry: HTMLButtonElement;
	section: HTMLSelectElement;
	track: HTMLSelectElement;
	upload: HTMLFormElement;
}

export type ControlElement<K extends string> = K extends keyof ControlElements
	? ControlElements[K]
	: HTMLElement;
