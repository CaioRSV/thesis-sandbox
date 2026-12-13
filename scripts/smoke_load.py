#!/usr/bin/env python3
"""Smoke-test load for the GPU stack (vLLM + TEI) on the target machine.

Runs, at the same time:
  * generation requests to vLLM (OpenAI-compatible API), in phases of
    increasing concurrency (closed loop: N workers, each sends the next
    request as soon as the previous one finishes);
  * embedding requests to TEI at a fixed Poisson arrival rate (open loop:
    requests are sent on schedule even if earlier ones are still running);
  * a GPU sampler (nvidia-smi) every few seconds.

Writes requests.csv, gpu.csv, vllm_metrics.txt and summary.json to --out,
and prints a short summary. Standard library only: no pip install needed.
"""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Talk to localhost directly, even if HTTP(S)_PROXY is set in the shell.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TICKERS = [
    "AAPL", "APLE", "MSFT", "GOOG", "GOOGL", "AMZN", "META", "MMAT", "NVDA",
    "TSLA", "NFLX", "AMD", "INTC", "ORCL", "IBM", "PETR4", "VALE3", "ITUB4",
]
SYSTEM_PROMPT = (
    "You are a financial assistant. Answer using only the market data in the "
    "context. Be concise and quote the exact price."
)
EMBED_QUERIES = [
    "what's the price of {t}", "how much is {t} trading at right now",
    "current quote for {t}", "is {t} up or down today", "{t} stock price",
    "how did {t} do today", "compare {t} and {u}", "which is higher, {t} or {u}",
]


def post(url, payload, timeout):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with OPENER.open(req, timeout=timeout) as resp:
        body = json.loads(resp.read())
    return time.perf_counter() - t0, body


def get_text(url, timeout=10):
    with OPENER.open(url, timeout=timeout) as resp:
        return resp.read().decode(errors="replace")


def make_prompt(rng):
    """RAG-style prompt: shared system prompt + a context of varying size."""
    lines = rng.randint(15, 110)  # roughly 200-1500 prompt tokens
    ctx = []
    for _ in range(lines):
        t = rng.choice(TICKERS)
        ctx.append(
            f"{t}: last={rng.uniform(5, 900):.2f} change={rng.uniform(-6, 6):+.2f}% "
            f"volume={rng.randint(10_000, 9_000_000)} ts=2026-11-{rng.randint(1, 28):02d}"
            f"T{rng.randint(10, 17):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
        )
    question = f"What is the current price of {rng.choice(TICKERS)}, and how did it move today?"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Market data:\n" + "\n".join(ctx) + "\n\nQuestion: " + question},
    ]


class Recorder:
    def __init__(self, path, t0):
        self.t0 = t0
        self.lock = threading.Lock()
        self.rows = []
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["kind", "phase", "t_start_s", "latency_s", "prompt_tokens",
                         "completion_tokens", "ok", "error"])

    def add(self, kind, phase, t_start, latency, ptok, ctok, ok, err=""):
        row = [kind, phase, round(t_start - self.t0, 4), round(latency, 4), ptok, ctok, int(ok), err[:200]]
        with self.lock:
            self.rows.append(row)
            self.w.writerow(row)

    def close(self):
        self.f.close()


def gen_once(args, rng, rec, phase):
    t_start = time.perf_counter()
    payload = {
        "model": args.model,
        "messages": make_prompt(rng),
        "max_tokens": rng.randint(64, 256),
        "temperature": 0.7,
    }
    try:
        lat, body = post(args.vllm_url + "/v1/chat/completions", payload, args.timeout)
        usage = body.get("usage") or {}
        rec.add("gen", phase, t_start, lat, usage.get("prompt_tokens", ""),
                usage.get("completion_tokens", ""), True)
    except Exception as e:  # noqa: BLE001 - every failure is data here
        rec.add("gen", phase, t_start, time.perf_counter() - t_start, "", "", False, repr(e))


def embed_once(args, text, rec):
    t_start = time.perf_counter()
    try:
        lat, body = post(args.tei_url + "/embed", {"inputs": text}, args.timeout)
        ok = isinstance(body, list) and len(body) > 0
        rec.add("embed", "rate", t_start, lat, "", "", ok, "" if ok else "bad response")
    except Exception as e:  # noqa: BLE001
        rec.add("embed", "rate", t_start, time.perf_counter() - t_start, "", "", False, repr(e))


def run_generation(args, rec, stop_all):
    levels = [int(x) for x in args.levels.split(",")]
    phase_s = args.minutes * 60 / len(levels)
    for level in levels:
        if stop_all.is_set():
            break
        print(f"  generation phase: concurrency={level} for {phase_s / 60:.1f} min", flush=True)
        end = time.perf_counter() + phase_s

        def worker(seed, level=level, end=end):
            rng = random.Random(seed)
            while time.perf_counter() < end and not stop_all.is_set():
                gen_once(args, rng, rec, str(level))

        threads = [threading.Thread(target=worker, args=(args.seed * 1000 + level * 10 + i,))
                   for i in range(level)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


def run_embeddings(args, rec, stop_all, end):
    rng = random.Random(args.seed + 7)
    pool = ThreadPoolExecutor(max_workers=64)
    next_t = time.perf_counter()
    while not stop_all.is_set():
        next_t += rng.expovariate(args.embed_rate)
        now = time.perf_counter()
        if next_t >= end:
            break
        if next_t > now:
            time.sleep(next_t - now)
        text = rng.choice(EMBED_QUERIES).format(t=rng.choice(TICKERS), u=rng.choice(TICKERS))
        pool.submit(embed_once, args, text, rec)
    pool.shutdown(wait=True)


GPU_FIELDS = ["memory.used", "memory.total", "utilization.gpu", "temperature.gpu",
              "power.draw", "clocks.sm"]


def run_gpu_sampler(path, t0, stop, interval):
    exe = shutil.which("nvidia-smi")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s"] + GPU_FIELDS)
        if not exe:
            return
        while not stop.is_set():
            try:
                out = subprocess.run(
                    [exe, "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
                if out:
                    w.writerow([round(time.perf_counter() - t0, 1)] + [v.strip() for v in out[0].split(",")])
                    f.flush()
            except Exception:  # noqa: BLE001
                pass
            stop.wait(interval)


def pct(values, p):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 4)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def summarize(rows, gpu_path, args, wall_s):
    out = {"config": vars(args), "wall_time_s": round(wall_s, 1), "generation": {}, "embeddings": {}, "gpu": {}}
    levels = [x for x in args.levels.split(",")]
    phase_s = args.minutes * 60 / len(levels)
    for level in levels:
        rs = [r for r in rows if r[0] == "gen" and r[1] == level]
        ok = [r for r in rs if r[6] == 1]
        lat = [r[3] for r in ok]
        ctoks = [num(r[5]) for r in ok if num(r[5])]
        per_req_tps = [num(r[5]) / r[3] for r in ok if num(r[5]) and r[3] > 0]
        out["generation"][f"concurrency_{level}"] = {
            "requests": len(rs), "errors": len(rs) - len(ok),
            "latency_p50_s": pct(lat, 50), "latency_p95_s": pct(lat, 95), "latency_p99_s": pct(lat, 99),
            "per_request_tokens_per_s_p50": pct(per_req_tps, 50),
            "aggregate_tokens_per_s": round(sum(ctoks) / phase_s, 1) if ctoks else None,
            "prompt_tokens_p50": pct([num(r[4]) for r in ok if num(r[4])], 50),
        }
    es = [r for r in rows if r[0] == "embed"]
    eok = [r for r in es if r[6] == 1]
    elat = [r[3] for r in eok]
    out["embeddings"] = {
        "requests": len(es), "errors": len(es) - len(eok),
        "achieved_rate_per_s": round(len(es) / wall_s, 2) if wall_s else None,
        "latency_p50_ms": round(pct(elat, 50) * 1000, 1) if elat else None,
        "latency_p95_ms": round(pct(elat, 95) * 1000, 1) if elat else None,
        "latency_p99_ms": round(pct(elat, 99) * 1000, 1) if elat else None,
    }
    counts = {}
    for r in rows:
        if r[6] == 0:
            key = f"{r[0]}: {r[7]}"
            counts[key] = counts.get(key, 0) + 1
    out["error_types"] = dict(sorted(counts.items(), key=lambda kv: -kv[1]))
    cols = {k: [] for k in GPU_FIELDS}
    try:
        with open(gpu_path) as f:
            for rec in csv.DictReader(f):
                for k in GPU_FIELDS:
                    v = num(rec.get(k))
                    if v is not None:
                        cols[k].append(v)
    except OSError:
        pass
    g = out["gpu"]
    g["samples"] = len(cols["memory.used"])
    if cols["memory.used"]:
        g["memory_used_max_mib"] = max(cols["memory.used"])
        g["memory_total_mib"] = max(cols["memory.total"]) if cols["memory.total"] else None
    if cols["temperature.gpu"]:
        g["temperature_max_c"] = max(cols["temperature.gpu"])
    if cols["clocks.sm"]:
        g["sm_clock_min_mhz"] = min(cols["clocks.sm"])
        g["sm_clock_max_mhz"] = max(cols["clocks.sm"])
        g["sm_clock_p50_mhz"] = pct(cols["clocks.sm"], 50)
    if cols["power.draw"]:
        g["power_max_w"] = max(cols["power.draw"])
    if cols["utilization.gpu"]:
        g["utilization_p50_pct"] = pct(cols["utilization.gpu"], 50)
    return out


def print_summary(s):
    print("\n=== Generation (vLLM) ===")
    print(f"{'concurrency':>11} {'reqs':>5} {'errs':>5} {'p50 s':>7} {'p95 s':>7} {'p99 s':>7} "
          f"{'tok/s/req':>9} {'tok/s total':>11}")
    for name, g in s["generation"].items():
        def f(v, w):
            return f"{v:>{w}}" if v is not None else f"{'-':>{w}}"
        print(f"{name.split('_')[1]:>11} {g['requests']:>5} {g['errors']:>5} {f(g['latency_p50_s'], 7)} "
              f"{f(g['latency_p95_s'], 7)} {f(g['latency_p99_s'], 7)} "
              f"{f(g['per_request_tokens_per_s_p50'] and round(g['per_request_tokens_per_s_p50'], 1), 9)} "
              f"{f(g['aggregate_tokens_per_s'], 11)}")
    e = s["embeddings"]
    print("\n=== Embeddings (TEI) ===")
    print(f"requests={e['requests']} errors={e['errors']} rate={e['achieved_rate_per_s']}/s "
          f"p50={e['latency_p50_ms']}ms p95={e['latency_p95_ms']}ms p99={e['latency_p99_ms']}ms")
    print("\n=== GPU ===")
    print(json.dumps(s["gpu"], indent=2))
    if s["error_types"]:
        print("\n=== Errors (count x type) ===")
        for err, n in list(s["error_types"].items())[:15]:
            print(f"{n:>6} x {err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vllm-url", default="http://localhost:8000")
    ap.add_argument("--tei-url", default="http://localhost:8080")
    ap.add_argument("--model", required=True, help="model name as served by vLLM")
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--levels", default="1,2,4,8", help="generation concurrency phases")
    ap.add_argument("--embed-rate", type=float, default=10, help="embedding requests per second")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--gpu-interval", type=float, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--skip-embed", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    rec = Recorder(os.path.join(args.out, "requests.csv"), t0)
    stop_gpu, stop_all = threading.Event(), threading.Event()
    gpu_path = os.path.join(args.out, "gpu.csv")
    sampler = threading.Thread(target=run_gpu_sampler, args=(gpu_path, t0, stop_gpu, args.gpu_interval), daemon=True)
    sampler.start()

    end = t0 + args.minutes * 60
    threads = []
    if not args.skip_embed:
        threads.append(threading.Thread(target=run_embeddings, args=(args, rec, stop_all, end)))
    if not args.skip_gen:
        threads.append(threading.Thread(target=run_generation, args=(args, rec, stop_all)))
    for t in threads:
        t.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        print("interrupted, stopping…")
        stop_all.set()
        for t in threads:
            t.join()
    wall = time.perf_counter() - t0
    stop_gpu.set()
    sampler.join(timeout=15)
    rec.close()

    if not args.skip_gen:
        try:
            with open(os.path.join(args.out, "vllm_metrics.txt"), "w") as f:
                f.write(get_text(args.vllm_url + "/metrics"))
        except Exception as e:  # noqa: BLE001
            print(f"could not read vLLM /metrics: {e!r}")

    summary = summarize(rec.rows, gpu_path, args, wall)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print_summary(summary)
    total = len(rec.rows)
    errors = sum(1 for r in rec.rows if r[6] == 0)
    if total == 0 or errors / total > 0.05:
        print(f"\nFAIL: {errors}/{total} requests failed")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
