#!/usr/bin/env python3
"""Find which libmlx a bench binary loads, without running it.

A comparison of two MLX versions is meaningless when both arms load the same
library, for example because a DYLD_* variable in the caller's environment
overrides the rpath. dyld resolves `@rpath/libmlx.dylib` through the
LC_RPATH entries in order (with DYLD_* unset), so this reads `otool` and
repeats that search. `run.sh` unsets DYLD_* itself and then calls `check`,
which exits non-zero unless every binary of an arm resolves to that arm's
`<root>/lib/libmlx.dylib` and the two arms resolve to different files.

Usage:
    libmlx.py resolve BIN
    libmlx.py check --arm LABEL:ROOT:BIN[:BIN...] --arm LABEL:ROOT:BIN[:BIN...] [--out F]
    libmlx.py --selftest
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

LIB = "libmlx.dylib"


def otool(flag, binary):
    return subprocess.run(["otool", flag, binary], capture_output=True, text=True,
                          check=True).stdout


def parse_deps(text):
    """Install names of linked libmlx libraries from `otool -L` output."""
    deps = []
    for line in text.splitlines()[1:]:
        name = line.strip().split(" (", 1)[0]
        if os.path.basename(name).startswith("libmlx") and name.endswith(".dylib"):
            deps.append(name)
    return deps


def parse_rpaths(text):
    """LC_RPATH entries, in load-command order, from `otool -l` output."""
    rpaths, in_rpath = [], False
    for line in text.splitlines():
        words = line.split()
        if len(words) >= 2 and words[0] == "cmd":
            in_rpath = words[1] == "LC_RPATH"
        elif in_rpath and words and words[0] == "path":
            rpaths.append(line.split("path", 1)[1].rsplit(" (offset", 1)[0].strip())
            in_rpath = False
    return rpaths


def expand(rpath, binary):
    here = os.path.dirname(os.path.abspath(binary))
    for token in ("@loader_path", "@executable_path"):
        if rpath.startswith(token):
            return here + rpath[len(token):]
    return rpath


def resolve_from(deps, rpaths, binary):
    """Path dyld picks for the first libmlx dependency, or None."""
    if not deps:
        return None
    dep = deps[0]
    if dep.startswith("@rpath/"):
        for rp in rpaths:
            cand = os.path.join(expand(rp, binary), dep[len("@rpath/"):])
            if os.path.isfile(cand):
                return os.path.realpath(cand)
        return None
    cand = expand(dep, binary)
    return os.path.realpath(cand) if os.path.isfile(cand) else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve(binary):
    deps = parse_deps(otool("-L", binary))
    rpaths = parse_rpaths(otool("-l", binary))
    path = resolve_from(deps, rpaths, binary)
    return {"binary": binary, "dependency": deps[0] if deps else None,
            "rpaths": rpaths, "path": path, "sha256": sha256(path) if path else None}


def check(arms, resolver=resolve):
    """arms: [(label, root, [binaries])]. Returns (report, problems)."""
    report, problems = {}, []
    for label, root, binaries in arms:
        want = os.path.realpath(os.path.join(root, "lib", LIB))
        resolved = [resolver(b) for b in binaries]
        for r in resolved:
            if r["path"] is None:
                problems.append(f"{label}: {r['binary']} does not resolve {LIB} "
                                f"through its rpath {r['rpaths']}")
            elif r["path"] != want:
                problems.append(f"{label}: {r['binary']} resolves {r['path']}, "
                                f"expected {want}")
        report[label] = {
            "expected": want,
            "resolved": sorted({r["path"] for r in resolved if r["path"]}),
            "sha256": sorted({r["sha256"] for r in resolved if r["sha256"]}),
            "binaries": resolved,
        }
    (la, a), (lb, b) = list(report.items())[:2]
    shared = set(a["resolved"]) & set(b["resolved"])
    if shared:
        problems.append(f"arms {la} and {lb} resolve the same {LIB}: {sorted(shared)}")
    elif set(a["sha256"]) & set(b["sha256"]):
        problems.append(f"arms {la} and {lb} resolve different paths with identical "
                        f"contents of {LIB}")
    return report, problems


def selftest():
    deps = parse_deps("bin:\n\t@rpath/libmlx.dylib (compatibility version 0.0.0, "
                      "current version 0.0.0)\n\t/usr/lib/libc++.1.dylib (compatibility "
                      "version 1.0.0)\n")
    assert deps == ["@rpath/libmlx.dylib"], deps
    rp = parse_rpaths(
        "Load command 14\n      cmd LC_LOAD_DYLIB\n  cmdsize 40\n"
        "         path /not/an/rpath (offset 12)\n"
        "Load command 15\n          cmd LC_RPATH\n      cmdsize 48\n"
        "         path /first dir/lib (offset 12)\n"
        "Load command 16\n          cmd LC_RPATH\n      cmdsize 48\n"
        "         path @loader_path/../lib (offset 12)\n")
    assert rp == ["/first dir/lib", "@loader_path/../lib"], rp
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)

        def lib(root, body):
            os.makedirs(os.path.join(root, "lib"))
            with open(os.path.join(root, "lib", LIB), "w") as f:
                f.write(body)
            return root

        a = lib(os.path.join(tmp, "a"), "mlx 1")
        b = lib(os.path.join(tmp, "b"), "mlx 2")
        same = lib(os.path.join(tmp, "same"), "mlx 1")
        bin_ = os.path.join(tmp, "bin", "x")
        os.makedirs(os.path.dirname(bin_))
        # The first rpath entry without the library is skipped, like dyld does.
        rpaths = [os.path.join(tmp, "missing"), "@loader_path/../a/lib"]
        assert resolve_from(deps, rpaths, bin_) == os.path.join(a, "lib", LIB)
        assert resolve_from(deps, [os.path.join(tmp, "missing")], bin_) is None

        def fake(binary_to_root):
            def resolver(binary):
                path = os.path.join(binary_to_root[binary], "lib", LIB)
                return {"binary": binary, "dependency": "@rpath/" + LIB, "rpaths": [],
                        "path": path, "sha256": sha256(path)}
            return resolver

        mapping = {"binA": a, "binB": b, "binC": a, "binD": same}
        _, problems = check([("A", a, ["binA"]), ("B", b, ["binB"])], fake(mapping))
        assert problems == [], problems
        # B's binary resolves A's library: an A/A run dressed up as a comparison.
        _, problems = check([("A", a, ["binA"]), ("B", b, ["binC"])], fake(mapping))
        assert any("expected" in p for p in problems), problems
        assert any("resolve the same" in p for p in problems), problems
        _, problems = check([("A", a, ["binA"]), ("B", same, ["binD"])], fake(mapping))
        assert any("identical contents" in p for p in problems), problems
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("resolve")
    r.add_argument("binary")
    c = sub.add_parser("check")
    c.add_argument("--arm", action="append", required=True, help="LABEL:ROOT:BIN[:BIN...]")
    c.add_argument("--out")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.cmd == "resolve":
        print(json.dumps(resolve(args.binary), indent=1))
        return
    if args.cmd != "check" or len(args.arm) != 2:
        ap.error("check needs exactly two --arm values")
    arms = []
    for spec in args.arm:
        label, root, *bins = spec.split(":")
        arms.append((label, root, bins))
    report, problems = check(arms)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"arms": report, "problems": problems}, f, indent=1, sort_keys=True)
            f.write("\n")
    for p in problems:
        print(f"libmlx: {p}", file=sys.stderr)
    sys.exit(2 if problems else 0)


if __name__ == "__main__":
    main()
