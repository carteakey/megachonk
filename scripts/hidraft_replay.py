#!/usr/bin/env python3
"""Offline gate for HiDraft: does drafting from QSA selected pages beat a recent window of the same size?

Record one trace per prompt with a qwen4exp model, greedy, -np 1:

    CHONK_QSA_TRACE_OUT=code1.qsat llama-server ... -np 1

Then replay them, naming the category of each (code, prose, qa, edit):

    python hidraft_replay.py code=code1.qsat prose=prose1.qsat qa=qa1.qsat edit=edit1.qsat ...

Both arms draft with the same copy drafter (longest suffix match) and may read the same number of context tokens:
    recent   the last BUDGET tokens
    hidraft  the pages that the target's own QSA layers scored highest at the previous step, plus a shorter recent window
tau is the number of tokens per target step: accepted draft tokens + 1.

The copy drafter stands in for a neural drafter. It measures whether the selected pages hold useful text that the
recent window misses. It does not predict the tau of an MTP head, and the selection cost is modelled, not measured.

Exit code: 0 GO, 1 NO-GO, 3 INSUFFICIENT traces, 2 bad arguments or a bad trace.
"""

import argparse
import json
import math
import os
import random
import struct
import sys
import tempfile
from bisect import bisect_right

MAGIC = 0x54415351  # "QSAT"
VERSION = 1
KIND_UBATCH = 0
KIND_LAYER = 1

PROMPT_UBATCH = 64  # a larger ubatch is prompt processing, LLAMA_QSA_TRACE_MAX_ROWS
CATEGORIES = ("code", "prose", "qa", "edit")


class TraceError(Exception):
    pass


class Session:
    """One token sequence: the committed tokens and, per position, the pages scored while decoding it."""

    def __init__(self):
        self.tokens = []
        self.rows = {}  # position -> [(kpool, blocks, scores)], one entry per QSA layer
        self.prompt_end = 0


# ---- trace ----


def read_records(path):
    with open(path, "rb") as f:
        data = f.read()
    at = 0
    while at < len(data):
        if at + 16 > len(data):
            print(f"{path}: the last record is cut off, ignored", file=sys.stderr)
            return
        magic, version, kind, size = struct.unpack_from("<4I", data, at)
        if magic != MAGIC:
            raise TraceError(f"{path}: not a QSA trace at byte {at}")
        if version != VERSION:
            raise TraceError(f"{path}: trace version {version}, expected {VERSION}")
        at += 16
        if at + size > len(data):
            print(f"{path}: the last record is cut off, ignored", file=sys.stderr)
            return
        yield kind, data[at : at + size]
        at += size


def parse_ubatch(payload):
    (n,) = struct.unpack_from("<I", payload)
    if len(payload) != 4 + 12 * n:
        raise TraceError("bad ubatch record")
    v = struct.unpack_from(f"<{3 * n}i", payload, 4)
    return v[:n], v[n : 2 * n], v[2 * n :]


def parse_layer(payload):
    il, kpool, first, n_rows, n_top = struct.unpack_from("<5I", payload)
    n = n_rows * n_top
    if len(payload) != 20 + 8 * n or kpool == 0:
        raise TraceError("bad layer record")
    blocks = struct.unpack_from(f"<{n}i", payload, 20)
    scores = struct.unpack_from(f"<{n}f", payload, 20 + 4 * n)
    return il, kpool, first, n_rows, n_top, blocks, scores


def load_sessions(path):
    """Rebuild the committed tokens. A ubatch at an earlier position replaces what followed: a rejected draft."""
    sessions = []
    cur = None
    pos = ()
    was_prompt = False
    for kind, payload in read_records(path):
        if kind == KIND_UBATCH:
            pos, _, tok = parse_ubatch(payload)
            if not pos:
                continue
            if any(b != a + 1 for a, b in zip(pos, pos[1:])) or min(tok) < 0:
                raise TraceError(f"{path}: only text with consecutive positions can be replayed")
            if cur is None or pos[0] == 0:
                cur = Session()
                sessions.append(cur)
                was_prompt = True
            if pos[0] > len(cur.tokens):
                raise TraceError(f"{path}: position {pos[0]} follows {len(cur.tokens)} tokens, the trace misses the start")
            for p in range(pos[0], len(cur.tokens)):
                cur.rows.pop(p, None)
            appended = pos[0] == len(cur.tokens)
            del cur.tokens[pos[0] :]
            cur.tokens.extend(tok)
            # the rest of a prompt that does not fill a ubatch still belongs to it
            is_prompt = len(pos) > PROMPT_UBATCH or (was_prompt and appended and len(pos) > 1)
            if is_prompt:
                cur.prompt_end = len(cur.tokens)
            was_prompt = len(pos) > PROMPT_UBATCH
        elif kind == KIND_LAYER:
            if cur is None:
                raise TraceError(f"{path}: a layer record before any ubatch")
            _, kpool, first, n_rows, n_top, blocks, scores = parse_layer(payload)
            if first + n_rows > len(pos):
                raise TraceError(f"{path}: a layer record outside its ubatch")
            for r in range(n_rows):
                row = (kpool, blocks[r * n_top : (r + 1) * n_top], scores[r * n_top : (r + 1) * n_top])
                cur.rows.setdefault(pos[first + r], []).append(row)
    return sessions


# ---- drafting ----


class SuffixIndex:
    """Where every n-gram of the committed tokens ends."""

    def __init__(self, orders):
        self.orders = orders
        self.tokens = []
        self.ends = {k: {} for k in orders}

    def extend(self, tokens):
        for t in tokens:
            self.tokens.append(t)
            n = len(self.tokens)
            for k in self.orders:
                if n >= k:
                    self.ends[k].setdefault(tuple(self.tokens[n - k :]), []).append(n)

    def draft(self, spans, n_max):
        """Copy what follows the longest match of the last tokens. spans: visible [a, b), latest first."""
        n = len(self.tokens)
        for k in self.orders:
            if n < k:
                continue
            ends = self.ends[k].get(tuple(self.tokens[n - k :]))
            if not ends:
                continue
            for a, b in spans:
                # the match and at least one token after it must be visible
                i = bisect_right(ends, min(b, n) - 1) - 1
                if i >= 0 and ends[i] - k >= a:
                    return self.tokens[ends[i] : min(ends[i] + n_max, b)]
        return []


def page_scores(rows, page_tokens):
    """Sum over the layers. Each layer is scaled to 0..1, since their score ranges differ."""
    pages = {}
    n_blocks = 0
    for kpool, blocks, scores in rows:
        used = [(b, s) for b, s in zip(blocks, scores) if b >= 0 and math.isfinite(s)]
        n_blocks += len(used)
        if not used:
            continue
        lo = min(s for _, s in used)
        hi = max(s for _, s in used)
        for b, s in used:
            page = b * kpool // page_tokens
            pages[page] = pages.get(page, 0.0) + ((s - lo) / (hi - lo) if hi > lo else 1.0)
    return pages, n_blocks


def merge_spans(spans):
    out = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(s) for s in reversed(out)]


def hidraft_spans(rows, n, args):
    """The top pages outside the short recent window. Pages that are not used go back to that window."""
    max_pages = int(args.budget * args.page_share) // args.page_tokens
    recent = max(0, n - (args.budget - max_pages * args.page_tokens))
    pages, n_blocks = page_scores(rows, args.page_tokens)
    ranked = sorted(pages, key=lambda p: (-pages[p], -p))
    picked = [p for p in ranked if (p + 1) * args.page_tokens <= recent][:max_pages]
    recent = max(0, n - (args.budget - len(picked) * args.page_tokens))
    spans = [(p * args.page_tokens, (p + 1) * args.page_tokens) for p in picked]
    return merge_spans(spans + [(recent, n)]), n_blocks


def replay(session, start, args, arm):
    """Greedy speculative decoding of the recorded tokens. Returns steps, tokens and the scored blocks per step."""
    tokens = session.tokens
    index = SuffixIndex(range(args.max_order, args.min_order - 1, -1))
    index.extend(tokens[:start])
    known = sorted(session.rows)
    n = start
    steps = blocks = no_rows = 0
    while n < len(tokens):
        spans = [(max(0, n - args.budget), n)]
        if arm == "hidraft":
            # the target has not decoded the last committed token yet, so its row must not be used
            i = bisect_right(known, n - 2) - 1
            if i >= 0:
                spans, n_blocks = hidraft_spans(session.rows[known[i]], n, args)
                blocks += n_blocks
            else:
                no_rows += 1
        draft = index.draft(spans, args.draft_max)
        accepted = 0
        while accepted < len(draft) and n + accepted < len(tokens) and draft[accepted] == tokens[n + accepted]:
            accepted += 1
        took = min(accepted + 1, len(tokens) - n)
        index.extend(tokens[n : n + took])
        n += took
        steps += 1
    return {"steps": steps, "tokens": n - start, "blocks": blocks, "no_rows": no_rows}


# ---- gate ----


def evaluate(traces, args):
    """traces: [(category, name, session)]"""
    prompts = []
    skipped = []
    for category, name, session in traces:
        start = max(session.prompt_end, args.min_context)
        n_gen = len(session.tokens) - start
        if n_gen < args.min_generated:
            skipped.append(f"{name}: {max(0, n_gen)} generated tokens above a context of {args.min_context}")
            continue
        base = replay(session, start, args, "recent")
        page = replay(session, start, args, "hidraft")
        if page["no_rows"] == page["steps"]:
            skipped.append(f"{name}: no QSA rows")
            continue
        blocks = page["blocks"] / page["steps"]
        prompts.append({
            "category": category,
            "name": name,
            "context": start,
            "generated": n_gen,
            "tau_recent": base["tokens"] / base["steps"],
            "tau_hidraft": page["tokens"] / page["steps"],
            "blocks_per_step": blocks,
            "cost_ms": (args.cost_fixed_us + blocks * args.cost_ns_per_block / 1e3) / 1e3,
        })

    def delta(items):
        return sum(p["tau_hidraft"] for p in items) / sum(p["tau_recent"] for p in items) - 1.0

    by_category = {}
    for p in prompts:
        by_category.setdefault(p["category"], []).append(p)
    categories = {c: {"prompts": len(v), "delta": delta(v)} for c, v in sorted(by_category.items())}

    reasons = []
    if len(prompts) < args.min_prompts:
        reasons.append(f"{len(prompts)} usable prompts, {args.min_prompts} needed")
    missing = [c for c in CATEGORIES if c not in categories]
    if missing:
        reasons.append("no usable prompt for: " + ", ".join(missing))
    verdict = "INSUFFICIENT" if reasons else "GO"

    result = {"prompts": prompts, "skipped": skipped, "categories": categories, "delta": None, "cost_ms": None}
    if prompts:
        result["delta"] = delta(prompts)
        result["cost_ms"] = max(p["cost_ms"] for p in prompts)
        if verdict == "GO":
            eps = 1e-9
            if result["delta"] < args.gate - eps:
                reasons.append(f"mean tau {result['delta']:+.1%}, {args.gate:+.1%} needed")
            for c, v in categories.items():
                if v["delta"] < -args.max_category_loss - eps:
                    reasons.append(f"{c} loses {-v['delta']:.1%}, at most {args.max_category_loss:.1%} allowed")
            if result["cost_ms"] >= args.max_cost_ms:
                reasons.append(f"modelled selection cost {result['cost_ms']:.3f} ms, below {args.max_cost_ms} needed")
            if reasons:
                verdict = "NO-GO"
    result["verdict"] = verdict
    result["reasons"] = reasons
    return result


def report(result):
    print(f"{'category':<10} {'context':>7} {'tokens':>6} {'recent':>7} {'hidraft':>7} {'delta':>7} {'cost ms':>8}  trace")
    for p in result["prompts"]:
        d = p["tau_hidraft"] / p["tau_recent"] - 1.0
        print(f"{p['category']:<10} {p['context']:>7} {p['generated']:>6} {p['tau_recent']:>7.3f} {p['tau_hidraft']:>7.3f} "
              f"{d:>+7.1%} {p['cost_ms']:>8.3f}  {p['name']}")
    for line in result["skipped"]:
        print(f"skipped {line}")
    for c, v in result["categories"].items():
        print(f"{c}: mean tau {v['delta']:+.1%} over {v['prompts']} prompts")
    if result["delta"] is not None:
        print(f"all: mean tau {result['delta']:+.1%}, modelled selection cost up to {result['cost_ms']:.3f} ms per step")
    print(f"verdict: {result['verdict']}" + (": " + "; ".join(result["reasons"]) if result["reasons"] else ""))
    print("note: copy drafter as a stand-in for the neural drafter, selection cost modelled")


# ---- self test ----


def write_record(f, kind, payload):
    f.write(struct.pack("<4I", MAGIC, VERSION, kind, len(payload)) + payload)


def write_ubatch(f, first, tokens, layers=()):
    n = len(tokens)
    pos = range(first, first + n)
    write_record(f, KIND_UBATCH, struct.pack(f"<I{3 * n}i", n, *pos, *([0] * n), *tokens))
    for il, kpool, i_first, rows in layers:
        n_top = len(rows[0])
        blocks = [b for row in rows for b, _ in row]
        scores = [s for row in rows for _, s in row]
        head = struct.pack("<5I", il, kpool, i_first, len(rows), n_top)
        write_record(f, KIND_LAYER, head + struct.pack(f"<{len(blocks)}i{len(scores)}f", *blocks, *scores))


def synthetic(path, copies_from, picks, n_prompt=4096, n_gen=600, seed=1):
    """A random prompt, then an answer that quotes spans of 40 tokens.

    copies_from(quote) is where the quote starts, picks(source) the position whose page the QSA rows select.
    """
    rng = random.Random(seed)
    tokens = [rng.randrange(1000, 50000) for _ in range(n_prompt)]
    source = []
    quote = 0
    while len(tokens) < n_prompt + n_gen:
        src = copies_from(quote, len(tokens))
        tokens += tokens[src : src + 40]
        source += [src] * 40
        quote += 1
    with open(path, "wb") as f:
        for i in range(0, n_prompt, 512):
            write_ubatch(f, i, tokens[i : i + 512])
        for i in range(n_prompt, len(tokens)):
            page = picks(source[i - n_prompt]) // 64 * 16
            row = [(page + b, 1.0 + 0.01 * b) for b in range(32)] + [(3, 0.5), (0, -math.inf)]
            write_ubatch(f, i, [tokens[i]], [(1, 4, 0, [row]), (5, 4, 0, [row])])


def self_test():
    parser = make_parser()
    args = parser.parse_args(["--min-generated", "100"])
    count = 0

    def check(ok, what):
        nonlocal count
        count += 1
        if not ok:
            raise SystemExit(f"self test failed: {what}")

    def fails(f, what):
        try:
            f()
        except TraceError:
            check(True, what)
        else:
            check(False, what)

    with tempfile.TemporaryDirectory() as tmp:
        def path(name):
            return os.path.join(tmp, name)

        # parsing: a rejected draft is replaced along with its rows, position 0 starts a new session
        with open(path("a"), "wb") as f:
            write_ubatch(f, 0, list(range(100)))
            write_ubatch(f, 100, [7, 8])
            row_a, row_b, row_c = [(1, 1.0)], [(2, 2.0)], [(3, 3.0)]
            write_ubatch(f, 102, [20, 21, 22], [(0, 4, 0, [row_a, row_b, row_c])])
            write_ubatch(f, 103, [31], [(0, 4, 0, [row_c])])
            write_ubatch(f, 0, [5, 6])
        first, second = load_sessions(path("a"))
        check(first.tokens == list(range(100)) + [7, 8, 20, 31], "committed tokens")
        check(first.prompt_end == 102, "prompt end")
        check(sorted(first.rows) == [102, 103], "rows of rejected tokens are dropped")
        check(first.rows[102] == [(4, (1,), (1.0,))] and first.rows[103] == [(4, (3,), (3.0,))], "row contents")
        check(second.tokens == [5, 6], "second session")

        # damaged files
        with open(path("a"), "rb") as f:
            data = f.read()
        with open(path("cut"), "wb") as f:
            f.write(data[:-3])
        stderr, sys.stderr = sys.stderr, open(os.devnull, "w")
        try:
            check(len(load_sessions(path("cut"))) == 1, "a cut off record is ignored")
        finally:
            sys.stderr.close()
            sys.stderr = stderr
        with open(path("bad"), "wb") as f:
            f.write(b"\0" * 32)
        fails(lambda: load_sessions(path("bad")), "bad magic")
        with open(path("gap"), "wb") as f:
            write_ubatch(f, 10, [1])
        fails(lambda: load_sessions(path("gap")), "missing start")

        # drafter: longest match first, latest span first, only visible text
        index = SuffixIndex(range(3, 0, -1))
        index.extend([1, 2, 3, 4, 9, 2, 3, 5, 1, 2, 3])
        check(index.draft([(0, 11)], 2) == [4, 9], "longest match")
        check(index.draft([(4, 11)], 2) == [5, 1], "a shorter match inside the window")
        check(index.draft([(0, 3)], 2) == [], "the continuation must be visible")
        check(index.draft([(0, 4)], 2) == [4], "a draft ends with its span")

        # both arms read the same number of tokens
        rows = [(4, tuple(range(0, 600, 16)), tuple(float(i) for i in range(38)))]
        for n in (2048, 2500, 4096):
            spans, n_blocks = hidraft_spans(rows, n, args)
            check(sum(b - a for a, b in spans) == args.budget, "equal budgets")
            check(n_blocks == 38 and spans[0][1] == n, "spans")
        check(hidraft_spans([], 4096, args)[0] == [(4096 - args.budget, 4096)], "no pages: the recent window")

        # no look ahead: a row of the last committed token exists in the trace, but the drafter could not have it
        s = Session()
        far = [11, 12, 13, 14, 15, 16, 17, 18]
        filler = [1000 + i for i in range(3000)]
        s.tokens = far + [500 + i for i in range(56)] + filler + far
        n = len(s.tokens) - 4
        s.rows = {n - 1: [(4, (0, 1), (1.0, 2.0))]}
        # step 1 has no usable row and drafts nothing, step 2 reads the row and copies the rest
        check(replay(s, n, args, "hidraft") == {"steps": 2, "tokens": 4, "blocks": 2, "no_rows": 1}, "no look ahead")
        s.rows = {n - 2: [(4, (0, 1), (1.0, 2.0))]}
        check(replay(s, n, args, "hidraft")["steps"] == 1, "a row of the token before it is used")

        # far quotes from the selected pages win, recent quotes with useless pages do not
        def far_quote(quote, n):
            return 64 * (3 + 5 * quote % 37)

        def near_quote(quote, n):
            return n - 900

        def traces(kind, n):
            out = []
            for i in range(n):
                p = path(f"{kind}{i}")
                if kind == "good":
                    synthetic(p, far_quote, lambda src: src, seed=i)
                else:
                    synthetic(p, near_quote, lambda src: 128, seed=i)
                out.append((CATEGORIES[i % 4], f"{kind}{i}", load_sessions(p)[0]))
            return out

        good = traces("good", 8)
        bad = traces("bad", 8)
        r = evaluate(good, args)
        check(r["verdict"] == "GO" and r["delta"] > 1.0 and r["cost_ms"] < 0.3, "selected pages pass the gate")
        r = evaluate(bad, args)
        check(r["verdict"] == "NO-GO" and r["delta"] < 0.10, "useless pages fail the gate")
        r = evaluate(good[:7] + [bad[7]], args)
        check(r["verdict"] in ("GO", "NO-GO") and r["categories"]["edit"]["prompts"] == 2, "categories")
        r = evaluate([t for t in good if t[0] != "code"] + [t for t in bad if t[0] == "code"], args)
        check(r["delta"] > 0.10 and r["categories"]["code"]["delta"] < -0.02 and r["verdict"] == "NO-GO", "a losing category blocks")
        check(evaluate(good[:7], args)["verdict"] == "INSUFFICIENT", "too few prompts")
        check(evaluate([("code", n, s) for _, n, s in good], args)["verdict"] == "INSUFFICIENT", "missing categories")
        slow = parser.parse_args(["--min-generated", "100", "--cost-ns-per-block", "100000"])
        check(evaluate(good, slow)["verdict"] == "NO-GO", "selection cost")

        # short contexts do not count: QSA selects nothing there
        synthetic(path("short"), lambda quote, n: 64, lambda src: src, n_prompt=1024, n_gen=400)
        r = evaluate([("qa", "short", load_sessions(path("short"))[0])], args)
        check(r["skipped"] and not r["prompts"] and r["delta"] is None, "short context")

    print(f"self test passed, {count} checks")


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("traces", nargs="*", metavar="CATEGORY=TRACE", help="category is one of: " + ", ".join(CATEGORIES))
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--json", metavar="PATH", help="also write the result as JSON")
    p.add_argument("--budget", type=int, default=1024, help="context tokens that the drafter reads (%(default)s)")
    p.add_argument("--page-tokens", type=int, default=64, help="tokens per page (%(default)s)")
    p.add_argument("--page-share", type=float, default=0.5, help="share of the budget for selected pages (%(default)s)")
    p.add_argument("--draft-max", type=int, default=6, help="draft length (%(default)s)")
    p.add_argument("--max-order", type=int, default=8, help="longest suffix match (%(default)s)")
    p.add_argument("--min-order", type=int, default=2, help="shortest suffix match (%(default)s)")
    p.add_argument("--min-context", type=int, default=2048, help="score tokens above this position (%(default)s)")
    p.add_argument("--min-generated", type=int, default=128, help="scored tokens a trace needs (%(default)s)")
    p.add_argument("--min-prompts", type=int, default=8, help="usable traces for a verdict (%(default)s)")
    p.add_argument("--gate", type=float, default=0.10, help="mean tau gain for GO (%(default)s)")
    p.add_argument("--max-category-loss", type=float, default=0.02, help="tau loss a category may have (%(default)s)")
    p.add_argument("--max-cost-ms", type=float, default=0.3, help="selection cost per step (%(default)s)")
    p.add_argument("--cost-ns-per-block", type=float, default=5.0, help="assumed cost of one scored block (%(default)s)")
    p.add_argument("--cost-fixed-us", type=float, default=30.0, help="assumed fixed cost of a step (%(default)s)")
    return p


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.page_tokens < 1 or args.budget < args.page_tokens or not 0 <= args.page_share <= 1:
        parser.error("the budget must hold a page and the page share is between 0 and 1")
    if not 1 <= args.min_order <= args.max_order or args.draft_max < 1:
        parser.error("bad drafter settings")
    if args.self_test:
        self_test()
        return 0
    if not args.traces:
        parser.error("no traces")

    traces = []
    for item in args.traces:
        category, sep, path = item.partition("=")
        if not sep or category not in CATEGORIES:
            parser.error(f"{item}: expected CATEGORY=TRACE with a category of {', '.join(CATEGORIES)}")
        try:
            sessions = load_sessions(path)
        except (OSError, TraceError, struct.error) as err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        for i, session in enumerate(sessions):
            traces.append((category, path if len(sessions) == 1 else f"{path}#{i}", session))

    result = evaluate(traces, args)
    report(result)
    if args.json:
        with open(args.json, "w", encoding="ascii", newline="\n") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    return {"GO": 0, "NO-GO": 1, "INSUFFICIENT": 3}[result["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
