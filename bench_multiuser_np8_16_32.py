#!/usr/bin/env python3
"""Honest -np 8/16/32 multi-user serving harness.

Measures end-to-end aggregate tok/s including prefill, p50/p95 latency,
completed == requested, and zero errors. Does not start a server.

CPU-only self-check (no GPU, no server):
    python bench_multiuser_np8_16_32.py --self-check

Live server:
    python bench_multiuser_np8_16_32.py --port 8080 --np 8 16 32 --output 64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPConnection
from statistics import median


PROMPT = (
    "Write a Python function merge_intervals(intervals) that merges overlapping "
    "closed integer intervals and handles empty input.\n\n```python\n"
)


def percentile(values, p):
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - k) + ordered[hi] * (k - lo)


def post(port, route, body, timeout):
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/" + route, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        raw = response.read(4 * 1024 * 1024 + 1)
        if response.status != 200:
            raise RuntimeError("%s HTTP %s" % (route, response.status))
        result = json.loads(raw)
        if not isinstance(result, dict) or "error" in result:
            raise RuntimeError("server error: %s" % result)
        return result
    finally:
        conn.close()


def rs_snapshot_slots(n_seq_max, n_rs_seq):
    return n_seq_max * n_rs_seq


def clamp_n_rs_seq(n_seq_max, n_rs_seq, plain_serving=False):
    if n_rs_seq == 0:
        return 0
    if n_seq_max >= 16 or (plain_serving and n_seq_max > 1):
        return min(n_rs_seq, 1)
    if n_seq_max > 1 and n_rs_seq > 2:
        return 2
    return n_rs_seq


def expert_union(ids, n_expert):
    seen = [False] * n_expert
    out = []
    for e in ids:
        if 0 <= e < n_expert and not seen[e]:
            seen[e] = True
            out.append(e)
    return out


def mmid_dispatch(ncols, cc, sm120a_tc):
    if ncols <= 0:
        return "none"
    if sm120a_tc and cc == 1200 and 16 <= ncols <= 4096:
        return "m131"
    if ncols <= 2:
        return "mmvq"
    if ncols <= 24:
        return "mmq-few"
    return "mmq"


def self_check():
    errors = []

    def expect(cond, msg):
        if not cond:
            errors.append(msg)

    expect(rs_snapshot_slots(8, 2) == 16, "np8 W=2 slots")
    expect(clamp_n_rs_seq(8, 7) == 2, "np8 clamp")
    expect(clamp_n_rs_seq(16, 7) == 1, "np16 clamp")
    expect(clamp_n_rs_seq(32, 7) == 1, "np32 clamp")
    expect(rs_snapshot_slots(16, 1) * 2 == rs_snapshot_slots(16, 2), "np16 RS half")
    expect(rs_snapshot_slots(32, 1) * 2 == rs_snapshot_slots(32, 2), "np32 RS half")
    expect(clamp_n_rs_seq(32, 0, True) == 0, "plain W=0")

    ids = []
    for slot in range(16):
        ids.extend([slot % 5, (slot + 1) % 5, 7])
    union = expert_union(ids, 32)
    expect(len(union) == 6, "np16 expert union")
    expect(len(union) < len(ids), "union smaller than per-slot sum")

    expect(mmid_dispatch(8, 860, False) == "mmq-few", "M=8 few")
    expect(mmid_dispatch(16, 890, False) == "mmq-few", "M=16 few")
    expect(mmid_dispatch(32, 900, False) == "mmq", "M=32 mmq")
    expect(mmid_dispatch(16, 1200, True) == "m131", "M=16 m131")
    expect(mmid_dispatch(32, 1200, True) == "m131", "M=32 m131")

    if errors:
        print("SELF-CHECK FAIL")
        for e in errors:
            print(" ", e)
        return 1
    print("SELF-CHECK PASS: RS np8/16/32, expert union, MMID dispatch")
    print("  RS slots W=2: np8=16 np16=32 np32=64")
    print("  RS slots clamped: np8=16 np16=16 np32=32")
    return 0


def run_np(port, np, output, timeout, requests):
    tokenize = post(port, "tokenize", {"content": PROMPT, "add_special": True}, timeout)
    prompt_n = len(tokenize["tokens"])
    count = requests if requests is not None else np

    def one(i):
        started = time.perf_counter()
        result = post(port, "completion", {
            "prompt": "Request %d: %s" % (i, PROMPT),
            "n_predict": output,
            "ignore_eos": True,
            "cache_prompt": False,
            "seed": 35028 + i,
            "temperature": 0.0,
            "stream": False,
        }, timeout)
        ended = time.perf_counter()
        timings = result.get("timings") or {}
        predicted_n = int(timings.get("predicted_n", -1))
        got_prompt_n = int(timings.get("prompt_n", -1))
        if predicted_n != output or got_prompt_n <= 0 or result.get("truncated"):
            raise RuntimeError("incomplete response for request %d" % i)
        prompt_ms = float(timings["prompt_ms"])
        predicted_ms = float(timings["predicted_ms"])
        if not (math.isfinite(prompt_ms) and math.isfinite(predicted_ms) and prompt_ms > 0 and predicted_ms > 0):
            raise RuntimeError("invalid timings for request %d" % i)
        return {
            "index": i,
            "prompt_n": got_prompt_n,
            "predicted_n": predicted_n,
            "prompt_ms": prompt_ms,
            "predicted_ms": predicted_ms,
            "service_s": ended - started,
            "e2e_tokens": got_prompt_n + predicted_n,
        }

    wall0 = time.perf_counter()
    rows = []
    errors = []
    with ThreadPoolExecutor(max_workers=np) as pool:
        futs = [pool.submit(one, i) for i in range(count)]
        for fut in as_completed(futs):
            try:
                rows.append(fut.result())
            except Exception as exc:  # noqa: BLE001 - harness must count every failure
                errors.append(str(exc))
    wall = time.perf_counter() - wall0
    completed = len(rows)
    e2e_tokens = sum(r["e2e_tokens"] for r in rows)
    latencies = [r["service_s"] for r in rows]
    report = {
        "np": np,
        "requested": count,
        "completed": completed,
        "errors": len(errors),
        "error_messages": errors,
        "wall_s": wall,
        "e2e_tokens": e2e_tokens,
        "e2e_tok_s": (e2e_tokens / wall) if wall > 0 else 0.0,
        "p50_s": percentile(latencies, 50),
        "p95_s": percentile(latencies, 95),
        "prompt_n": prompt_n,
        "output": output,
        "ok": completed == count and len(errors) == 0,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--np", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--output", type=int, default=64)
    parser.add_argument("--requests", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    if args.self_check or args.port <= 0:
        rc = self_check()
        if args.port <= 0:
            if not args.self_check:
                print("no --port given; ran --self-check only (CPU, no server)")
            return rc
        if rc != 0:
            return rc

    reports = []
    failed = False
    for np in args.np:
        if np not in (8, 16, 32) and np < 1:
            raise SystemExit("invalid --np %s" % np)
        report = run_np(args.port, np, args.output, args.timeout, args.requests)
        reports.append(report)
        print(
            "np=%d completed=%d/%d errors=%d e2e_tok/s=%.2f p50=%.3fs p95=%.3fs wall=%.3fs"
            % (report["np"], report["completed"], report["requested"], report["errors"],
               report["e2e_tok_s"], report["p50_s"], report["p95_s"], report["wall_s"])
        )
        if not report["ok"]:
            failed = True
            for msg in report["error_messages"]:
                print("  error:", msg)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(reports, fh, indent=2)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
