# Cấu trúc Dữ liệu (Dataset Overview)

Bộ dữ liệu gốc được thu thập từ nền tảng Kaggle: **Top 10 S&P 500 Stocks (2010–2026 Analysis)**, bao gồm dữ liệu giao dịch hàng ngày (OHLCV) giai đoạn `2010-01-04` đến `2026-02-13` (35.765 quan sát).

## Phân bố thư mục

- **`raw/sp500_top10_stocks_raw.csv`** (`4.2 MB`): Dữ liệu chuỗi thời gian gốc gồm 8 trường chuẩn (`Date`, `Ticker`, `Open`, `High`, `Low`, `Close`, `Adj_Close`, `Volume`).
- **`processed/aapl_splits/`** (`~4.9 MB`): Tập dữ liệu mã mục tiêu `AAPL` sau khi qua pipeline kiểm định chất lượng và trích xuất đặc trưng kỹ thuật, chia theo đúng trật tự thời gian (không xáo trộn nhằm chống rò rỉ dữ liệu):
  - `aapl_train_split.csv`: `2010-01-04` → `2021-04-12` (2.837 phiên, ~70%)
  - `aapl_val_split.csv`: `2021-04-13` → `2023-09-11` (608 phiên, ~15%)
  - `aapl_test_split.csv`: `2023-09-12` → `2026-02-12` (608 phiên, ~15%)
- **`meta_features/`**: Các dự báo Out-of-Fold từ các mô hình cơ sở ở **Level 0** (ARIMA, LSTM/GRU) dùng làm ma trận đặc trưng đầu vào $Z = [\hat{y}_{\text{ARIMA}}, \hat{y}_{\text{LSTM}}, \hat{y}_{\text{GRU}}]$ cho mô hình **Level 1 (Ridge Regression Meta-Learner)**.

## Tái tạo toàn bộ bảng 84 đặc trưng trên tất cả các mã cổ phiếu

Để giữ dung lượng kho lưu trữ GitHub gọn nhẹ (tránh các tệp CSV trung gian > 50 MB), tập đặc trưng đầy đủ cho toàn bộ danh mục có thể được tái tạo trực tiếp từ dữ liệu gốc bằng lệnh:

```bash
python -m src.preprocessing \
  --input data/raw/sp500_top10_stocks_raw.csv \
  --output data/processed/stock_processed_final.csv
```
