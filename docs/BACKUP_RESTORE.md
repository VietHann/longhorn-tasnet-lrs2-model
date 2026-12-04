# Hệ thống Checkpoint & Backup tập trung lên GitHub Releases

## 1. Phân tách Run ID & Thư mục Google Drive

| Model | Run ID | Thư mục Google Drive | Prefix GitHub Release |
|---|---|---|---|
| Baseline S | `baseline-a100-fp32-seed1306-v1` | `/content/drive/MyDrive/Longhorn-LRS2/baseline/runs/baseline-a100-fp32-seed1306-v1/` | `baseline-a100-fp32-seed1306-v1-` |
| LDF S | `ldf-a100-fp32-seed1306-v1` | `/content/drive/MyDrive/Longhorn-LRS2/ldf/runs/ldf-a100-fp32-seed1306-v1/` | `ldf-a100-fp32-seed1306-v1-` |

Hai thí nghiệm hoàn toàn tách biệt thư mục Drive, prefix Release, PID file và log file. Tuyệt đối không dùng chung Run ID hay checkpoint với thí nghiệm FP16/LibriMix trước đây.

## 2. Danh sách Artifacts được lưu & backup

- **Checkpoints & Weights:** `latest_checkpoint.pt`, `best_checkpoint.pt`, `best_model.pt`, `final_checkpoint.pt`, `final_model.pt`
- **Metadata & Metrics:** `best_metric.json`, `run_manifest.json`, `metrics.csv`, `environment.json`, `training_config.yaml`, `train_log.txt`, `evaluation_results.csv`, `test_results.csv`
- **Riêng LDF:** `alpha_history.txt`, `alpha_history.csv`, `alpha_checkpoints.csv`, `alpha_history.png`

## 3. Tần suất lưu Checkpoint & Upload GitHub

- **Checkpoint local trên Drive (atomic write + `fsync`):**
  - Định kỳ mỗi **5 phút** (`checkpoint_interval_seconds: 300`) tại optimizer boundary an toàn (`should_step == True`).
  - Sau mỗi epoch hoàn chỉnh (`epoch_complete=True`).
  - Khi validation SI-SNR dương cải thiện (`best_checkpoint.pt` + `best_model.pt` + `best_metric.json`).
  - Khi nhận tín hiệu `SIGTERM`/`SIGINT` (`_checkpoint_signal`).
  - Khi kết thúc 200 epoch (`final_checkpoint.pt` + `final_model.pt` được lưu trước khi evaluation nạp lại best checkpoint).
- **Backup lên GitHub Releases (`VietHann/longhorn-tasnet-lrs2-model`, private):**
  - Chạy bằng worker độc lập (`scripts/github_backup_worker.py`), có file lock chống chạy trùng, không block GPU training.
  - Tần suất mỗi **15 phút** nếu hash artifacts thay đổi, ngay khi có best model mới, sau epoch, khi dừng an toàn và khi hoàn thành.
  - Đóng gói `training-artifacts.zip` + `SHA256SUMS.json` + các metadata nhẹ (`run_manifest.json`, `metrics.csv`, `best_metric.json`, `environment.json`, `alpha_history.*`).
  - Xác minh SHA-256 trước khi tạo Release và xác minh lại asset name/size trên GitHub sau khi upload.
  - Giữ tối đa **10 snapshot gần nhất** cho mỗi run (và bảo vệ tag chứa `best_model.pt` / `final_model.pt` gần nhất); không bao giờ xóa backup của run kia hoặc xóa bản hợp lệ cuối cùng.
  - Lỗi mạng/GitHub chỉ ghi vào `github_backup_worker.log`, không làm dừng training.

## 4. Lệnh backup thủ công

```bash
cd /content/longhorn-tasnet-lrs2-model
bash scripts/backup_all.sh
```
