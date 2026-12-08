#!/usr/bin/env python3
"""Run Baseline and LDF benchmarks concurrently and sample shared A100 resources."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time
from pathlib import Path


def cpu_counters() -> tuple[int, int]:
    with open("/proc/stat", encoding="utf-8") as stream:
        values = [int(value) for value in stream.readline().split()[1:]]
    return sum(values), values[3] + (values[4] if len(values) > 4 else 0)


def memory_used_gib() -> float:
    values = {}
    with open("/proc/meminfo", encoding="utf-8") as stream:
        for line in stream:
            key, raw = line.split(":", 1)
            values[key] = int(raw.strip().split()[0])
    return (values["MemTotal"] - values["MemAvailable"]) / 1024**2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", required=True)
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--ldf-dir", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("baseline", Path(args.baseline_dir)),
        ("ldf", Path(args.ldf_dir)),
    ]
    children = {}
    logs = {}
    gpu_util = []
    gpu_memory_mib = []
    cpu_util = []
    ram_used_gib = []
    stop_sampler = threading.Event()

    def sample_resources() -> None:
        previous_total, previous_idle = cpu_counters()
        while not stop_sampler.is_set():
            try:
                raw = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                     "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2,
                ).strip().splitlines()[0]
                util, memory = (float(item.strip()) for item in raw.split(",", 1))
                gpu_util.append(util)
                gpu_memory_mib.append(memory)
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                pass
            try:
                total, idle = cpu_counters()
                delta_total, delta_idle = total - previous_total, idle - previous_idle
                if delta_total > 0:
                    cpu_util.append(100.0 * (1.0 - delta_idle / delta_total))
                previous_total, previous_idle = total, idle
                ram_used_gib.append(memory_used_gib())
            except (OSError, KeyError, ValueError):
                pass
            stop_sampler.wait(0.5)

    try:
        for name, repo in specs:
            output_path = out_dir / f"parallel_{name}.json"
            log_path = out_dir / f"parallel_{name}.log"
            logs[name] = log_path.open("w", encoding="utf-8")
            script = repo / "scripts" / "benchmark_colab_training.py"
            cmd = [
                args.python, str(script),
                "--data-root", args.data_root,
                "--steps", str(args.steps),
                "--warmup", str(args.warmup),
                "--workers", "2",
                "--precision", "fp32",
                "--json-out", str(output_path),
            ]
            children[name] = subprocess.Popen(cmd, stdout=logs[name], stderr=subprocess.STDOUT)

        sampler = threading.Thread(target=sample_resources, daemon=True)
        started = time.perf_counter()
        sampler.start()
        while any(child.poll() is None for child in children.values()):
            failed = {name: child.returncode for name, child in children.items()
                      if child.poll() not in (None, 0)}
            if failed:
                raise RuntimeError(f"Parallel benchmark process failed: {failed}")
            time.sleep(0.2)
        elapsed = time.perf_counter() - started
        stop_sampler.set()
        sampler.join(timeout=3)
        for log in logs.values():
            log.close()

        if any(child.returncode != 0 for child in children.values()):
            raise RuntimeError("A parallel benchmark process failed; inspect parallel_*.log")
        per_model = {
            name: json.loads((out_dir / f"parallel_{name}.json").read_text(encoding="utf-8"))
            for name, _ in specs
        }
        solo_files = (
            out_dir / "baseline_solo_w2.json",
            out_dir / "ldf_solo_w2.json",
        )
        solo_data = [json.loads(path.read_text(encoding="utf-8")) for path in solo_files]
        serial_epoch_min = sum(data["est_epoch_minutes"] for data in solo_data)
        parallel_epoch_min = max(data["est_epoch_minutes"] for data in per_model.values())
        summary = {
            "gpu": per_model["baseline"]["gpu"],
            "capability": per_model["baseline"]["capability"],
            "precision": "fp32",
            "steps_per_model": args.steps,
            "optimizer_steps_per_model": args.steps // 2,
            "wall_seconds": round(elapsed, 3),
            "combined_microsteps_per_second": round(2 * args.steps / elapsed, 4),
            "combined_optimizer_steps_per_second": round(args.steps / elapsed, 4),
            "mean_gpu_util_pct": round(sum(gpu_util) / len(gpu_util), 1) if gpu_util else None,
            "peak_gpu_memory_used_mib": max(gpu_memory_mib) if gpu_memory_mib else None,
            "mean_system_cpu_pct": round(sum(cpu_util) / len(cpu_util), 1) if cpu_util else None,
            "mean_system_ram_used_gib": round(sum(ram_used_gib) / len(ram_used_gib), 2) if ram_used_gib else None,
            "peak_system_ram_used_gib": round(max(ram_used_gib), 2) if ram_used_gib else None,
            "estimated_sequential_pair_minutes_per_epoch": round(serial_epoch_min, 2),
            "estimated_parallel_pair_minutes_per_epoch": round(parallel_epoch_min, 2),
            "solo_model_epoch_minutes": {
                "baseline": solo_data[0]["est_epoch_minutes"],
                "ldf": solo_data[1]["est_epoch_minutes"],
            },
            "parallel_model_epoch_minutes": {
                name: data["est_epoch_minutes"] for name, data in per_model.items()
            },
            "per_model": per_model,
        }
        summary_path = out_dir / "parallel_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0
    except BaseException:
        stop_sampler.set()
        for child in children.values():
            if child.poll() is None:
                child.terminate()
        for log in logs.values():
            if not log.closed:
                log.close()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
