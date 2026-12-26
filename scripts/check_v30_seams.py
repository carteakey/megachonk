#!/usr/bin/env python3
"""check_v30_seams.py: file ceiling and ordered series gate for chonk v3.0."""
import argparse, json, re, sys

NEW_OK = ("src/chonk/", "common/chonk", "ggml/src/ggml-cuda/chonk/", "ggml/src/ggml-cpu/chonk/",
          "ggml/include/ggml-chonk", "tests/chonk/", "docs/chonk/", "scripts/")
BANNED = [(r"\bphys_il\s*!=\s*il\b", "layer-ordinal gate, use VisitSchedule"),
          (r"chonk_b1_k_[a]daptive|\bb1::Controller", "deleted controller, use DraftPolicy")]

def parse(text):
    """-> {path: {'new': bool, 'add': [lines], 'del': int}}"""
    out = {}
    for b in re.split(r"(?m)^diff --git ", text)[1:]:
        path = re.match(r"a/(\S+) b/(\S+)", b).group(2)
        body = b[b.find("\n@@"):] if "\n@@" in b else ""
        out[path] = {"new": "\nnew file mode" in b,
                     "add": re.findall(r"(?m)^\+(.*)$", body),
                     "del": len(re.findall(r"(?m)^-", body))}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", help="patches/v30/series.json: [{patch, seam, files, class}] in apply order")
    ap.add_argument("--patch", help="count one cumulative patch, no series checks")
    ap.add_argument("--ceiling", type=int, default=77)
    ap.add_argument("--strict", action="store_true", help="accepted for old commands, does nothing")
    ap.add_argument("--allow", help="JSON list of upstream files that may be modified")
    a = ap.parse_args()
    err, mod, new, up = [], set(), set(), set()
    entries = [{"patch": a.patch, "class": "chonk"}] if a.patch else json.load(open(a.series))
    for e in entries:
        files = parse(open(e["patch"], encoding="utf-8", errors="replace").read())
        if "files" in e and set(e["files"]) != set(files):
            err.append(f"{e['patch']}: touches {sorted(set(files) ^ set(e['files']))} against its declaration")
        for p, f in files.items():
            (new if f["new"] else up if e["class"] == "upstream" else mod).add(p)
            err += [f"{p}: {why}" for rx, why in BANNED if any(re.search(rx, l) for l in f["add"])]
            if re.search(r"draft[-_]policy", p) and any("ggml_time_us" in l or "chrono" in l for l in f["add"]):
                err.append(f"{p}: a clock in the draft policy")
    mod -= new
    err += [f"new file outside the chonk folders: {p}" for p in sorted(new) if not p.startswith(NEW_OK)] if a.series else []
    if a.allow:
        err += [f"not in the allow list: {p}" for p in sorted(mod - set(json.load(open(a.allow))))]
    if len(mod) > a.ceiling:
        err.append(f"{len(mod)} modified upstream files, ceiling {a.ceiling}")
    print(f"modified {len(mod)}  upstream-series {len(up - mod)}  new {len(new)}  ceiling {a.ceiling}")
    print("\n".join("FAIL " + e for e in err) or "PASS")
    return bool(err)

if __name__ == "__main__":
    sys.exit(main())
