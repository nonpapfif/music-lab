import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const build = mkdtempSync(join(tmpdir(), "rearrange-web-"));
try {
	execFileSync(
		process.execPath,
		[
			require.resolve("typescript/bin/tsc"),
			"-p",
			"tsconfig.json",
			"--outDir",
			build,
		],
		{ stdio: "inherit" },
	);
	const names = readdirSync(build).sort();
	const committed = readdirSync("web")
		.filter((name) => name.endsWith(".js"))
		.sort();
	if (names.join("\n") !== committed.join("\n"))
		throw Error("Browser module list is stale. Run npm run build.");
	for (const name of names) {
		if (
			!readFileSync(join(build, name)).equals(readFileSync(join("web", name)))
		)
			throw Error(`Browser module ${name} is stale. Run npm run build.`);
	}
} finally {
	rmSync(build, { recursive: true, force: true });
}
