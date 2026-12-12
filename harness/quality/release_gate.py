#!/usr/bin/env python3
"""Release gate: every model family a release claims has passing reports.

    python3 harness/quality/release_gate.py --claims qwen4,zaya --reports DIR

DIR holds, per claimed family, the reports the checklist in `docs/QUALITY.md`
produces: `quality-<family>.json` (harness/quality/run.py) and
`soak-<family>.json` (harness/soak/run.py). The check reads the JSON only; it
never starts a model. A family passes when both reports

* validate against their own report checks,
* are real runs (`simulated` false) with `gate` true and `ok` true,
* name that family in `env.family` and use the same `env.model_sha256`,
* cover the KLD contexts the release claims (default 16k, 32k and 64k).

The exit code is 0 only when every claimed family passes, so the release
review (or a script) can refuse to publish a claim without evidence. A family
whose context length is blocked is not claimed: narrow the claim with
`--contexts`, and the release notes say which length was left out.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import families  # noqa: E402

DEFAULT_CONTEXTS = (16384, 32768, 65536)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read(path: Path) -> tuple[Any, str | None]:
    try:
        return json.loads(path.read_text()), None
    except OSError:
        return None, f"{path.name}: missing"
    except json.JSONDecodeError as exc:
        return None, f"{path.name}: not JSON ({exc})"


def check_report(kind: str, report: Any, family: str, validate) -> list[str]:
    where = f"{kind}-{family}.json"
    errors = [f"{where}: {error}" for error in validate(report)]
    if errors:
        return errors
    if report["simulated"]:
        errors.append(f"{where}: simulated run, not a quality claim")
    if not report["gate"]:
        errors.append(f"{where}: gate is false")
    if not report["ok"]:
        failed = [a["name"] for a in report["assertions"] if not a["ok"]]
        errors.append(f"{where}: failed assertions {failed}")
    reported = report["env"].get("family")
    if reported != family:
        errors.append(f"{where}: env.family is {reported!r}, claimed {family!r}")
    return errors


def check_family(family: str, reports: Path, contexts: tuple[int, ...],
                 quality_validate, soak_validate) -> list[str]:
    if family not in families.FAMILIES:
        return [f"{family}: not a supported family "
                f"({', '.join(families.FAMILIES)})"]
    errors: list[str] = []
    loaded = {}
    for kind, validate in (("quality", quality_validate), ("soak", soak_validate)):
        report, problem = _read(reports / f"{kind}-{family}.json")
        if problem:
            errors.append(problem)
            continue
        found = check_report(kind, report, family, validate)
        errors.extend(found)
        if not found:
            loaded[kind] = report
    if len(loaded) == 2:
        shas = {kind: report["env"].get("model_sha256")
                for kind, report in loaded.items()}
        if shas["quality"] != shas["soak"]:
            errors.append(f"{family}: quality and soak ran different checkpoints "
                          f"({shas['quality']} vs {shas['soak']})")
    quality = loaded.get("quality")
    if quality:
        have = set(quality["config"]["contexts"])
        missing = sorted(set(contexts) - have)
        if missing:
            errors.append(f"quality-{family}.json: contexts {missing} not covered")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--claims", required=True,
                        help="comma-separated families the release claims")
    parser.add_argument("--reports", required=True, type=Path,
                        help="directory with quality-<family>.json and soak-<family>.json")
    parser.add_argument("--contexts", default=",".join(map(str, DEFAULT_CONTEXTS)),
                        help="KLD contexts the claim covers")
    args = parser.parse_args(argv)
    claims = [name.strip() for name in args.claims.split(",") if name.strip()]
    if not claims:
        print("release gate: no family claimed", file=sys.stderr)
        return 2
    try:
        contexts = tuple(int(part) for part in args.contexts.split(",") if part)
    except ValueError:
        print("release gate: --contexts must be integers", file=sys.stderr)
        return 2
    quality = _load("quality_run", HERE / "run.py")
    soak = _load("soak_run", HERE.parent / "soak" / "run.py")
    failed = False
    for family in claims:
        errors = check_family(family, args.reports, contexts,
                              quality.validate_report, soak.validate_report)
        if errors:
            failed = True
            for error in errors:
                print(f"FAIL {family}: {error}")
        else:
            print(f"ok   {family}: quality and soak gates hold "
                  f"(contexts {', '.join(str(c) for c in contexts)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
