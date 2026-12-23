"""Latency benchmark for the FastAPI POST /score endpoint.

Starts a local uvicorn server, warms it up, sends 1,000 single-transaction requests,
reports p50, p95, p99, mean latency, throughput (req/s), and CPU info.
If p95 > 50 ms, automatically compares SCORING_N_JOBS=1 vs default.
"""

from __future__ import annotations

import argparse
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import FEATURE_COLUMNS, load_raw_data, remove_duplicates_and_split


def get_cpu_info() -> str:
    """Return a readable CPU description on macOS or Linux."""
    if sys.platform == "darwin":
        try:
            brand = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            ncpu = subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip()
            return f"{brand} ({ncpu} logical cores)"
        except Exception:
            pass
    return f"{platform.processor() or platform.machine()} ({os.cpu_count()} logical cores)"


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_health(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/health", timeout=2.0)
            if r.status_code == 200:
                return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"Server at {base_url} did not become healthy within {timeout_s}s.")


def run_benchmark(
    payloads: list[dict[str, float]],
    n_requests: int = 1000,
    warmup: int = 50,
    scoring_n_jobs: str | None = None,
) -> dict[str, float]:
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    if scoring_n_jobs is not None:
        env["SCORING_N_JOBS"] = scoring_n_jobs

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_health(base_url)
        with httpx.Client(base_url=base_url, timeout=10.0) as client:
            # Warm-up (not recorded)
            for i in range(warmup):
                r = client.post("/score", json=payloads[i % len(payloads)])
                r.raise_for_status()

            lat_ms = np.empty(n_requests, dtype=np.float64)
            server_lat_ms = np.empty(n_requests, dtype=np.float64)
            t_start = time.perf_counter()
            for i in range(n_requests):
                payload = payloads[i % len(payloads)]
                t0 = time.perf_counter()
                r = client.post("/score", json=payload)
                lat_ms[i] = (time.perf_counter() - t0) * 1000.0
                r.raise_for_status()
                server_lat_ms[i] = float(r.json()["latency_ms"])
            total_s = time.perf_counter() - t_start
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    return {
        "n_requests": n_requests,
        "p50_ms": float(np.percentile(lat_ms, 50)),
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "p99_ms": float(np.percentile(lat_ms, 99)),
        "mean_ms": float(np.mean(lat_ms)),
        "server_p50_ms": float(np.percentile(server_lat_ms, 50)),
        "server_p95_ms": float(np.percentile(server_lat_ms, 95)),
        "req_per_sec": float(n_requests / total_s),
        "total_s": float(total_s),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark POST /score latency.")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    args = parser.parse_args()

    raw_df = load_raw_data(PROJECT_ROOT / "data" / "creditcard.csv")
    split = remove_duplicates_and_split(raw_df, train_frac=0.60, val_frac=0.20)
    payloads = split.val.iloc[:200][FEATURE_COLUMNS].to_dict(orient="records")

    print(f"CPU: {get_cpu_info()}")
    print(f"Benchmarking {args.requests} single POST /score requests (warmup={args.warmup})...")

    res_default = run_benchmark(payloads, n_requests=args.requests, warmup=args.warmup, scoring_n_jobs=None)
    print(
        f"\nDefault (model n_jobs from artifact):\n"
        f"  HTTP round-trip: p50={res_default['p50_ms']:.3f} ms | p95={res_default['p95_ms']:.3f} ms | "
        f"p99={res_default['p99_ms']:.3f} ms | mean={res_default['mean_ms']:.3f} ms\n"
        f"  Server-only:     p50={res_default['server_p50_ms']:.3f} ms | p95={res_default['server_p95_ms']:.3f} ms\n"
        f"  Throughput:      {res_default['req_per_sec']:.1f} req/s ({res_default['total_s']:.2f}s total)"
    )

    if res_default["p95_ms"] > 50.0:
        print("\np95 > 50 ms — comparing with SCORING_N_JOBS=1...")
        res_one = run_benchmark(payloads, n_requests=args.requests, warmup=args.warmup, scoring_n_jobs="1")
        print(
            f"SCORING_N_JOBS=1:\n"
            f"  HTTP round-trip: p50={res_one['p50_ms']:.3f} ms | p95={res_one['p95_ms']:.3f} ms | "
            f"p99={res_one['p99_ms']:.3f} ms | mean={res_one['mean_ms']:.3f} ms\n"
            f"  Server-only:     p50={res_one['server_p50_ms']:.3f} ms | p95={res_one['server_p95_ms']:.3f} ms\n"
            f"  Throughput:      {res_one['req_per_sec']:.1f} req/s ({res_one['total_s']:.2f}s total)"
        )


if __name__ == "__main__":
    main()
