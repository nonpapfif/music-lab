"""Create one scheduler request from preregistered case groups and local source."""

from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path

from common import canonical, file_hash, fingerprint, load
from run import HERE, evaluator_sources


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = load(args.draft)
    project = request["project"]
    spec_path = HERE / "specs" / f"{project}.json"
    spec = load(spec_path)
    bench = import_module(project)
    request["baseline"] = request.get("baseline", bench.DEFAULT_BASELINE)
    request["input"]["case_manifest_sha256"] = file_hash(spec_path)
    request["evaluation"].update(
        evaluator_id=f"{project}-{fingerprint(evaluator_sources(bench))}",
        holdout_id=f"{spec['generator']}-{fingerprint(spec['holdout'])}",
        holdout_groups=sorted(f"{spec['generator']}:{case['seed']}" for case in spec["holdout"]),
        development_groups=sorted(
            f"{spec['generator']}:{case['seed']}" for case in spec["development"]
        ),
    )
    with args.output.open("xb") as stream:
        stream.write(canonical(request) + b"\n")
    args.output.chmod(0o444)


if __name__ == "__main__":
    main()
