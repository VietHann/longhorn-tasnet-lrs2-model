#!/usr/bin/env python3
"""Validate GitHub Release backups, generate charts, and update README dashboard."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [
    {
        "key": "baseline",
        "label": "Longhorn-TasNet S (Baseline)",
        "run_id": "baseline-a100-fp32-seed1306-v1",
        "source_repo": "VietHann/longhorn-tasnet-libri",
        "branch": "colab-a100-lrs2-s",
        "yaml": "hparams/WSJ0Mix/lrs2-S-a100.yaml",
        "config_sha256": "eafedd515761180da121eb2f9dcb400a2b4e39ec49b0c4b4705d8457b26f7d5d",
        "dataset_fingerprint": "a81fb57621932ef5dd77146a49a60a5af5e44441d5b9ffe8620d502d3c56818e",
        "color": "#2563eb",
    },
    {
        "key": "ldf",
        "label": "Longhorn-TasNet S + LDF",
        "run_id": "ldf-a100-fp32-seed1306-v1",
        "source_repo": "VietHann/longhorn-tasnet-libri2",
        "branch": "colab-a100-lrs2-s-ldf",
        "yaml": "hparams/WSJ0Mix/lrs2-S-a100-ldf.yaml",
        "config_sha256": "8438750cec80814245950ff62fa8c44353ab3b7b3501491fcb550c9152c66a40",
        "dataset_fingerprint": "a81fb57621932ef5dd77146a49a60a5af5e44441d5b9ffe8620d502d3c56818e",
        "color": "#dc2626",
    },
]

HEARTBEAT_STALE_MINUTES = 45


def run_gh(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], check=check, text=True, capture_output=True, timeout=180)


def parse_iso(ts: str | None) -> dt.datetime | None:
    if not ts:
        return None
    try:
        return dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_duration(seconds: float | int | None) -> str:
    if seconds is None:
        return "—"
    sec = max(0, int(float(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def truthful_status(manifest: dict | None) -> str:
    if not manifest:
        return "Chưa có dữ liệu"
    raw_status = manifest.get("status", "unknown")
    hb = parse_iso(manifest.get("heartbeat_at"))
    now = dt.datetime.now(dt.timezone.utc)
    if raw_status == "completed":
        return "Hoàn tất"
    if raw_status == "stopped":
        return "Đã dừng an toàn (chờ resume)"
    if raw_status == "running":
        if hb is None:
            return "Không rõ (thiếu heartbeat)"
        age_min = (now - hb).total_seconds() / 60.0
        if age_min <= HEARTBEAT_STALE_MINUTES:
            return "Đang chạy (heartbeat còn mới)"
        return "Không xác nhận đang chạy (heartbeat đã quá 45 phút)"
    return str(raw_status)


def read_csv_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_eval_avg(path: Path) -> dict | None:
    if not path.is_file():
        return None
    for row in read_csv_rows(path):
        if row.get("snt_id") == "avg":
            return row
    return None


def collect_run_from_releases(run_cfg: dict, releases: list[dict], repo_root: Path, github_repo: str) -> dict:
    run_id = run_cfg["run_id"]
    prefix = f"{run_id}-"
    matching = sorted(
        (r for r in releases if r["tagName"].startswith(prefix)),
        key=lambda r: r.get("publishedAt") or "",
        reverse=True,
    )
    run_dir = repo_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "cfg": run_cfg,
        "manifest": None,
        "best_metric": None,
        "environment": None,
        "metrics_rows": [],
        "alpha_rows": [],
        "eval_avg": None,
        "latest_release": None,
        "best_release": None,
        "final_release": None,
        "validation": {"valid": False, "reason": "No GitHub releases found yet", "checked_tag": None},
    }

    if not matching:
        # Fallback to any committed local run_manifest if present (never fabricate).
        manifest_path = run_dir / "run_manifest.json"
        if manifest_path.is_file():
            info["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
        return info

    # Inspect newest releases to locate latest, best, and final verified assets.
    for idx, rel in enumerate(matching[:25]):
        tag = rel["tagName"]
        with tempfile.TemporaryDirectory(prefix="gh-inspect-") as tmp:
            tmp_dir = Path(tmp)
            p = run_gh([
                "release", "download", tag, "--repo", github_repo,
                "--pattern", "SHA256SUMS.json",
                "--pattern", "run_manifest.json",
                "--pattern", "metrics.csv",
                "--pattern", "best_metric.json",
                "--pattern", "environment.json",
                "--pattern", "alpha_history.csv",
                "--pattern", "alpha_history.png",
                "--pattern", "evaluation_results.csv",
                "--dir", str(tmp_dir),
            ], check=False)
            sums_file = tmp_dir / "SHA256SUMS.json"
            if p.returncode != 0 or not sums_file.is_file():
                continue
            try:
                sums = json.loads(sums_file.read_text(encoding="utf-8"))
            except ValueError:
                continue
            required_artifacts = {
                "latest_checkpoint.pt", "best_checkpoint.pt", "best_model.pt",
                "run_manifest.json", "training_config.yaml", "environment.json",
                "metrics.csv", "train_log.txt",
            }
            if not isinstance(sums, dict) or not required_artifacts.issubset(sums):
                continue
            if any(
                not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value.lower())
                for value in sums.values()
            ):
                continue

            assets_result = run_gh(["release", "view", tag, "--repo", github_repo, "--json", "assets"], check=False)
            if assets_result.returncode != 0:
                continue
            try:
                assets = {asset["name"]: asset for asset in json.loads(assets_result.stdout).get("assets", [])}
            except (ValueError, KeyError, TypeError):
                continue

            # GitHub reports SHA-256 for each release asset. Verify every downloaded
            # metadata file against that digest and bind the archive to the tag hash.
            metadata_ok = True
            for name in ("SHA256SUMS.json", "run_manifest.json", "metrics.csv", "best_metric.json",
                         "environment.json", "alpha_history.csv", "alpha_history.png", "evaluation_results.csv"):
                local_file = tmp_dir / name
                if not local_file.is_file():
                    continue
                reported = assets.get(name, {}).get("digest", "")
                if reported != f"sha256:{sha256_file(local_file)}":
                    metadata_ok = False
                    break
            archive = assets.get("training-artifacts.zip", {})
            archive_digest = archive.get("digest", "")
            tag_suffix = tag.removeprefix(prefix)
            archive_digest_ok = bool(
                archive_digest.startswith("sha256:")
                and len(archive_digest) == len("sha256:") + 64
                and tag_suffix == archive_digest.removeprefix("sha256:")[:20]
            )
            if not metadata_ok or not archive_digest_ok:
                continue

            has_latest = "latest_checkpoint.pt" in sums
            has_best = "best_model.pt" in sums or "best_checkpoint.pt" in sums
            has_final = "final_model.pt" in sums or "final_checkpoint.pt" in sums

            if info["latest_release"] is None and has_latest:
                manifest_file = tmp_dir / "run_manifest.json"
                manifest = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else None
                valid_manifest = (
                    isinstance(manifest, dict)
                    and manifest.get("run_id") == run_id
                    and manifest.get("precision") == "fp32"
                    and manifest.get("tf32_disabled") is True
                    and len(str(manifest.get("source_commit", ""))) == 40
                    and manifest.get("config_sha256") == run_cfg["config_sha256"]
                    and manifest.get("dataset_fingerprint") == run_cfg["dataset_fingerprint"]
                )
                if not (valid_manifest and has_latest):
                    continue
                info["latest_release"] = rel
                info["manifest"] = manifest
                info["validation"] = {
                    "valid": True,
                    "checked_tag": tag,
                    "has_latest_checkpoint": has_latest,
                    "has_best_model": has_best,
                    "has_final_model": has_final,
                    "release_asset_sha256_ok": True,
                    "metadata_asset_sha256_ok": True,
                    "manifest_run_id_ok": manifest.get("run_id") == run_id if isinstance(manifest, dict) else False,
                    "fp32_tf32_ok": (
                        manifest.get("precision") == "fp32" and manifest.get("tf32_disabled") is True
                    ) if isinstance(manifest, dict) else False,
                    "artifact_count": len(sums),
                }
                for fname in (
                    "SHA256SUMS.json",
                    "run_manifest.json",
                    "metrics.csv",
                    "best_metric.json",
                    "environment.json",
                    "alpha_history.csv",
                    "alpha_history.png",
                    "evaluation_results.csv",
                ):
                    src = tmp_dir / fname
                    if src.is_file():
                        (run_dir / fname).write_bytes(src.read_bytes())

            if info["best_release"] is None and has_best:
                info["best_release"] = rel
            if info["final_release"] is None and has_final:
                info["final_release"] = rel
            if info["latest_release"] and info["best_release"] and (info["final_release"] or idx >= 5):
                break

    if (run_dir / "best_metric.json").is_file():
        info["best_metric"] = json.loads((run_dir / "best_metric.json").read_text(encoding="utf-8"))
    if (run_dir / "environment.json").is_file():
        info["environment"] = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    info["metrics_rows"] = read_csv_rows(run_dir / "metrics.csv")
    info["alpha_rows"] = read_csv_rows(run_dir / "alpha_history.csv")
    info["eval_avg"] = read_eval_avg(run_dir / "evaluation_results.csv")
    (run_dir / "validation_report.json").write_text(
        json.dumps(info["validation"], indent=2) + "\n", encoding="utf-8"
    )
    return info


def _float_series(rows: list[dict], x_key: str, y_key: str) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for row in rows:
        try:
            x = float(row[x_key])
            y = float(row[y_key])
        except (KeyError, ValueError, TypeError):
            continue
        xs.append(x)
        ys.append(y)
    return xs, ys


def generate_charts(runs_data: dict[str, dict], repo_root: Path) -> dict[str, bool]:
    charts_dir = repo_root / "assets" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated = {}

    # 1. Loss comparison (Train & Valid)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    has_loss = False
    for key in ("baseline", "ldf"):
        d = runs_data[key]
        rows = d["metrics_rows"]
        color = d["cfg"]["color"]
        label = d["cfg"]["label"]
        tx, ty = _float_series(rows, "epoch", "train_loss")
        vx, vy = _float_series(rows, "epoch", "valid_loss")
        if tx:
            axes[0].plot(tx, ty, marker="o", markersize=3, linewidth=1.8, color=color, label=label)
            has_loss = True
        if vx:
            axes[1].plot(vx, vy, marker="o", markersize=3, linewidth=1.8, color=color, label=label)
            has_loss = True
    for ax, title in zip(axes, ("Train Loss (PIT -SI-SNR)", "Validation Loss (PIT -SI-SNR)")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        if has_loss:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "Chưa có dữ liệu epoch hoàn tất", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(charts_dir / "comparison_loss.png")
    plt.close(fig)
    generated["loss"] = has_loss

    # 2. SI-SNR & SI-SNRi comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    has_sisnr = False
    for key in ("baseline", "ldf"):
        d = runs_data[key]
        rows = d["metrics_rows"]
        color = d["cfg"]["color"]
        label = d["cfg"]["label"]
        sx, sy = _float_series(rows, "epoch", "valid_si_snr")
        ix, iy = _float_series(rows, "epoch", "valid_si_snri")
        if sx:
            axes[0].plot(sx, sy, marker="o", markersize=3, linewidth=1.8, color=color, label=label)
            has_sisnr = True
        if ix:
            axes[1].plot(ix, iy, marker="o", markersize=3, linewidth=1.8, color=color, label=label)
            has_sisnr = True
    for ax, title in zip(axes, ("Validation SI-SNR (dB)", "Validation SI-SNRi (dB)")):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("dB")
        ax.grid(True, alpha=0.3)
        if has_sisnr:
            ax.legend()
        else:
            ax.text(0.5, 0.5, "Chưa có dữ liệu validation", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(charts_dir / "comparison_sisnr.png")
    plt.close(fig)
    generated["sisnr"] = has_sisnr

    # 3. Learning Rate
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    has_lr = False
    for key in ("baseline", "ldf"):
        d = runs_data[key]
        lx, ly = _float_series(d["metrics_rows"], "epoch", "lr")
        if lx:
            ax.plot(lx, ly, marker="o", markersize=3, linewidth=1.8, color=d["cfg"]["color"], label=d["cfg"]["label"])
            has_lr = True
    ax.set_title("Learning Rate Schedule")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.grid(True, alpha=0.3)
    if has_lr:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Chưa có dữ liệu LR", ha="center", va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(charts_dir / "comparison_lr.png")
    plt.close(fig)
    generated["lr"] = has_lr

    # 4. LDF Alpha History
    ldf_alpha_rows = runs_data["ldf"]["alpha_rows"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=140)
    ex, ey = _float_series(ldf_alpha_rows, "epoch", "alpha")
    sx, sy = _float_series(ldf_alpha_rows, "global_step", "alpha")
    if ex:
        axes[0].plot(ex, ey, marker="o", markersize=3, linewidth=2, color="#2563eb", label="alpha (forward)")
        axes[0].plot(ex, [1.0 - v for v in ey], linestyle="--", linewidth=1.5, color="#dc2626", label="1 - alpha (backward)")
        axes[0].legend()
    else:
        axes[0].text(0.5, 0.5, "Chưa có dữ liệu alpha", ha="center", va="center", transform=axes[0].transAxes)
    if sx:
        axes[1].plot(sx, sy, marker="o", markersize=3, linewidth=2, color="#2563eb", label="alpha (forward)")
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "Chưa có dữ liệu alpha theo step", ha="center", va="center", transform=axes[1].transAxes)
    for ax, title, xlabel in (
        (axes[0], "LDF Alpha vs Epoch", "Epoch"),
        (axes[1], "LDF Alpha vs Global Step", "Global Step"),
    ):
        ax.axhline(0.5, color="#6b7280", linestyle=":", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Weight")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(charts_dir / "ldf_alpha_history.png")
    plt.close(fig)
    generated["alpha"] = bool(ex)

    return generated


def render_readme(runs_data: dict[str, dict], github_repo: str) -> str:
    def rel_link(rel: dict | None) -> str:
        if not rel:
            return "Chưa có"
        tag = rel["tagName"]
        url = rel.get("url") or f"https://github.com/{github_repo}/releases/tag/{tag}"
        return f"[{tag}]({url})"

    def fmt(val, suffix=""):
        if val is None or val == "":
            return "—"
        return f"{val}{suffix}"

    sections = []
    for key in ("baseline", "ldf"):
        d = runs_data[key]
        cfg = d["cfg"]
        m = d["manifest"] or {}
        last_row = d["metrics_rows"][-1] if d["metrics_rows"] else {}
        best_m = d["best_metric"] or {}
        cur_ep = m.get("current_epoch", 0)
        tot_ep = m.get("total_epochs", 200)
        pct = round((float(cur_ep) / float(tot_ep)) * 100.0, 2) if tot_ep else 0.0
        last_ep_metrics = m.get("last_epoch_metrics") or {}
        lr = last_row.get("lr") or last_ep_metrics.get("lr")
        tr_loss = last_row.get("train_loss") or last_ep_metrics.get("train_loss")
        val_sisnr = last_row.get("valid_si_snr") or last_ep_metrics.get("valid_si_snr")
        best_ep = best_m.get("epoch") or m.get("best_epoch")
        best_val = best_m.get("valid_si_snr") or m.get("best_valid_si_snr")

        rows = [
            ("Trạng thái", truthful_status(d["manifest"])),
            ("Run ID", f"`{cfg['run_id']}`"),
            ("Source Repo / Branch", f"[{cfg['source_repo']}](https://github.com/{cfg['source_repo']}/tree/{cfg['branch']}) (`{cfg['branch']}`)"),
            ("Epoch hiện tại", f"{cur_ep} / {tot_ep} ({pct}%)"),
            ("Global step", fmt(m.get("global_step"))),
            ("Learning rate", fmt(lr)),
            ("Train loss", fmt(tr_loss)),
            ("Validation SI-SNR", fmt(val_sisnr, " dB")),
            ("Best epoch", fmt(best_ep)),
            ("Best validation SI-SNR", fmt(best_val, " dB")),
            ("GPU / Peak VRAM", f"{fmt(m.get('gpu_name'))} / {fmt(m.get('peak_vram_gib'), ' GiB')}"),
            ("Thời gian training", format_duration(m.get("elapsed_s"))),
            ("Heartbeat gần nhất", fmt(m.get("heartbeat_at"))),
            ("Release mới nhất (latest)", rel_link(d["latest_release"])),
            ("Release best model", rel_link(d["best_release"])),
            ("Release final model", rel_link(d["final_release"])),
        ]
        if key == "ldf":
            rows.append(("Alpha hiện tại (forward)", fmt(m.get("alpha"))))
            rows.append(("Best alpha", fmt(best_m.get("alpha") or m.get("best_alpha"))))
        table = "\n".join(f"| {k} | {v} |" for k, v in rows)
        sections.append(f"### {cfg['label']}\n\n| Thông số | Giá trị |\n|---|---|\n{table}")

    # Test evaluation summary (only if measured)
    eval_lines = []
    for key in ("baseline", "ldf"):
        d = runs_data[key]
        avg = d["eval_avg"]
        if avg:
            eval_lines.append(
                f"| {d['cfg']['label']} | {avg.get('si-snr', '—')} | {avg.get('si-snr_i', '—')} | {avg.get('sdr', '—')} | {avg.get('sdr_i', '—')} |"
            )
        else:
            eval_lines.append(f"| {d['cfg']['label']} | Chưa đánh giá | Chưa đánh giá | Chưa đánh giá | Chưa đánh giá |")
    eval_table = "\n".join(eval_lines)

    return f"""# Longhorn-TasNet S (Baseline vs LDF) — LRS2-2mix A100 Registry

> GitHub Actions cập nhật dashboard sau release/checkpoint mới và đánh giá heartbeat mỗi 15 phút. Các metric chỉ lấy từ release có manifest, config, dataset fingerprint, checksum và checkpoint completeness hợp lệ.

## 1. Cấu hình nghiên cứu cố định (A100 FP32)

- **Dataset:** LRS2-2mix (`16000 Hz`, 20.000 train / 5.000 valid / 3.000 test)
- **Precision:** Strict `FP32` (`tf32_disabled = True`, không dùng FP16/BF16)
- **Epochs:** `200`, `seed = 1306`, `batch_size = 1`, `grad_accumulation_factor = 2` (effective batch = `2`)
- **Optimizer & Schedule:** Adam `lr = 1e-4`, `weight_decay = 0`, `clip_grad_norm = 5`, `n_warmup_step = 13900` optimizer steps + Cosine decay (`percent_lr = 0.01`)
- **Kiến trúc chung:** `N_encoder_out = 256`, `out_channels = 256`, `kernel_size = 16`, `kernel_stride = 8`, `n_mamba = 16`, `ssm_dim = 16`, `mamba_expand = 2`, `mamba_conv = 4`, `rms_norm = True`, `activation_checkpointing = False`
- **Khác biệt kiến trúc được kiểm nghiệm:** LDF thêm `use_scalar_gate = True` (một scalar gate học chung cho 16 block, khởi tạo `alpha = 0.5`, `y = alpha * y_forward + (1 - alpha) * y_backward`). Cấu hình single-GPU tắt các nhánh DDP; mã logging/checkpoint có phần instrument khác nhau, còn loss, optimizer, scheduler, dữ liệu và augmentation trong đường train single-GPU đã được đối chiếu.

---

## 2. Trạng thái training trực tiếp

{sections[0]}

{sections[1]}

---

## 3. Kết quả đánh giá trên tập Test (LRS2-2mix tt)

| Model | SI-SNR (dB) | SI-SNRi (dB) | SDR (dB) | SDRi (dB) |
|---|---|---|---|---|
{eval_table}

---

## 4. Biểu đồ so sánh Training & LDF Alpha History

### Train & Validation Loss
![Comparison Loss](assets/charts/comparison_loss.png)

### Validation SI-SNR & SI-SNRi
![Comparison SI-SNR](assets/charts/comparison_sisnr.png)

### Learning Rate Schedule
![Comparison LR](assets/charts/comparison_lr.png)

### LDF Alpha History
![LDF Alpha History](assets/charts/ldf_alpha_history.png)

---

## 5. Quản lý, Backup & Resume trên Colab runtime mới

```bash
git clone https://github.com/{github_repo}.git /content/longhorn-tasnet-lrs2-model
cd /content/longhorn-tasnet-lrs2-model
bash scripts/setup_all.sh
bash scripts/resume_all.sh
```

Kiểm tra trạng thái / backup / dừng an toàn:

```bash
bash scripts/status.sh
bash scripts/backup_all.sh
bash scripts/stop_all.sh
```

Xem chi tiết kiến trúc và bàn giao tại [docs/AGENT_HANDOFF.md](docs/AGENT_HANDOFF.md).
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--github-repo", default=os.environ.get("GITHUB_REPOSITORY", "VietHann/longhorn-tasnet-lrs2-model"))
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    raw = run_gh(["release", "list", "--repo", args.github_repo, "--limit", "1000", "--json", "tagName,publishedAt"]).stdout
    releases = json.loads(raw) if raw.strip() else []

    runs_data = {
        cfg["key"]: collect_run_from_releases(cfg, releases, repo_root, args.github_repo)
        for cfg in RUNS
    }
    generate_charts(runs_data, repo_root)
    (repo_root / "README.md").write_text(render_readme(runs_data, args.github_repo), encoding="utf-8")
    print("Dashboard updated successfully.")


if __name__ == "__main__":
    main()
