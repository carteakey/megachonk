#!/usr/bin/env python3
"""analyze_glm54_trace.py: hit rate, loop overlap and expert concentration of a CHONK_ROUTE_TRACE file.

  CHONK_ROUTE_TRACE=trace.txt llama-cli ...
  python scripts/analyze_glm54_trace.py trace.txt --emit-expert-set experts.txt
  LLAMA_CHONK_EXPERT_SET=experts.txt llama-cli ...

The format is described in src/chonk/route-trace.h. An unfinished last line (killed process) is ignored.
"""
import argparse
import re
import sys
from collections import Counter, defaultdict

ROW = re.compile(r"# row (\d+) (\S+) n_expert=(\d+) visit_weight=(\d+)$")
VISIT = re.compile(r"tok=(\d+) visit=(\d+) row=(\d+) cycle=(\d+) hits=(\d+) misses=(\d+) direct_bytes=(\d+) ids=(\d+(?:,\d+)*)$")
TOP = (16, 32, 64)


def parse(path):
    """-> rows {phys_layer: (tensor, n_expert, visit_weight)}, visits [(tok, visit, row, cycle, hits, misses, bytes, ids)]"""
    rows, visits = {}, []
    with open(path, encoding="utf-8", newline="\n") as f:
        text = f.read()
    lines = text.split("\n")
    if lines.pop():  # no newline at the end
        print(f"NOTE: ignored the unfinished last line of {path}")
    for i, line in enumerate(lines, 1):
        if m := ROW.match(line):
            rows[int(m[1])] = (m[2], int(m[3]), int(m[4]))
        elif m := VISIT.match(line):
            v = tuple(int(x) for x in m.groups()[:7]) + (tuple(int(e) for e in m[8].split(",")),)
            if v[2] not in rows:
                raise ValueError(f"line {i}: row {v[2]} has no header line")
            if max(v[7]) >= rows[v[2]][1]:
                raise ValueError(f"line {i}: expert {max(v[7])} of {rows[v[2]][1]}")
            visits.append(v)
        elif line and not line.startswith("#"):
            raise ValueError(f"line {i}: not a trace line: {line[:80]}")
    return rows, visits


def loop_overlap(visits):
    """-> {row: [shared, selected, tokens]} for each cycle after the first, against the cycle before it"""
    sets = {(v[2], v[0], v[3]): set(v[7]) for v in visits}
    res = defaultdict(lambda: [0, 0, 0])
    for (row, tok, cycle), cur in sets.items():
        prev = sets.get((row, tok, cycle - 1))
        if prev is not None:
            r = res[row]
            r[0] += len(prev & cur)
            r[1] += len(cur)
            r[2] += 1
    return res


def expert_order(freq, n_expert):
    return sorted(range(n_expert), key=lambda e: (-freq[e], e))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--threshold", type=float, default=25.0, help="overlap in percent from which a carry buffer is worth it (default: 25)")
    ap.add_argument("--emit-expert-set", metavar="OUT", help="write the experts of each row by frequency, for LLAMA_CHONK_EXPERT_SET")
    a = ap.parse_args()

    try:
        rows, visits = parse(a.trace)
    except (OSError, ValueError) as e:
        print(f"ERROR: {a.trace}: {e}", file=sys.stderr)
        return 1
    if not visits:
        print(f"ERROR: {a.trace} has no visits", file=sys.stderr)
        return 1

    n_tok = len({v[0] for v in visits})
    hits, misses, direct = (sum(v[i] for v in visits) for i in (4, 5, 6))
    print(f"tokens {n_tok}  visits {len(visits)}  rows {len(rows)}")
    print(f"hit rate {100.0*hits/max(1, hits + misses):.2f}%  ({hits} hits, {misses} misses)")
    print(f"misses/tok {misses/n_tok:.2f}  direct I/O {direct/n_tok:.0f} bytes/tok ({direct/n_tok/2**20:.2f} MiB/tok)")

    looped = sorted(r for r, (_, _, weight) in rows.items() if weight >= 2)
    overlap = loop_overlap([v for v in visits if v[2] in looped])
    print("\nloop overlap |C1 & C2| / |C2|, per token:")
    if not looped:
        print("  no row is visited more than once")
    else:
        for r in looped:
            shared, selected, n = overlap[r]
            print(f"  row {r:3d}  " + (f"{100.0*shared/selected:6.2f}%  ({shared}/{selected}, {n} pairs)" if selected else "no pairs"))
        shared, selected = (sum(o[i] for o in overlap.values()) for i in (0, 1))
        if selected:
            pct = 100.0*shared/selected
            ok = pct >= a.threshold
            print(f"  all      {pct:6.2f}%  ({shared}/{selected})")
            print(f"VERDICT: {'PASS' if ok else 'FAIL'}: {pct:.2f}% {'>=' if ok else '<'} {a.threshold:g}%, "
                  f"a cycle-1 to cycle-2 carry buffer is {'' if ok else 'not '}worth building")
        else:
            print("VERDICT: NONE: the trace has no token with both cycles")

    freq = defaultdict(Counter)
    for v in visits:
        freq[v[2]].update(v[7])
    print("\nshare of the selections that go to the most frequent experts:")
    print("  row  experts  used  " + "  ".join(f"top-{k:<3d}" for k in TOP))
    for r in sorted(freq):
        counts = sorted(freq[r].values(), reverse=True)
        total = sum(counts)
        print(f"  {r:3d}  {rows[r][1]:7d}  {len(counts):4d}  " + "  ".join(f"{100.0*sum(counts[:k])/total:6.2f}%" for k in TOP))

    if a.emit_expert_set:
        n_expert = {rows[r][1] for r in freq}
        if len(n_expert) != 1:
            print(f"ERROR: an expert set needs the same number of experts in each row, the trace has {sorted(n_expert)}", file=sys.stderr)
            return 1
        with open(a.emit_expert_set, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# experts by frequency in {n_tok} tokens, scripts/analyze_glm54_trace.py\n")
            for r in sorted(freq):
                name, n, _ = rows[r]
                f.write(" ".join([name] + [str(e) for e in expert_order(freq[r], n)]) + "\n")
        skipped = len(rows) - len(freq)
        print(f"\nwrote {len(freq)} rows to {a.emit_expert_set}" + (f", {skipped} rows without visits are not ranked" if skipped else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
