# Longhorn-TasNet LRS2 — Model Registry

Private repository for Baseline and LDF A100 experiments. No training results have been recorded here yet.

| Experiment | Source branch | Run ID |
|---|---|---|
| Baseline S | [colab-a100-lrs2-s](https://github.com/VietHann/longhorn-tasnet-libri/tree/colab-a100-lrs2-s) | baseline-a100-fp32-seed1306-v1 |
| LDF S | [colab-a100-lrs2-s-ldf](https://github.com/VietHann/longhorn-tasnet-libri2/tree/colab-a100-lrs2-s-ldf) | ldf-a100-fp32-seed1306-v1 |

Both runs: LRS2 16 kHz, FP32 (TF32 disabled), 200 epochs, seed 1306, Adam 1e-4, warmup 13900 optimizer steps, microbatch 1, gradient accumulation 2. LDF alone has a learned shared scalar gate. Activation checkpointing is disabled initially on both.

Checkpoint binaries belong in Releases, not Git history. Separate release prefixes and Google Drive directories are required. Do not resume old FP16 or LibriMix runs into these new experiments. A100 runtime verification and automated Actions/dashboard are pending.
