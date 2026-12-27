# DỰ BÁO GIÁ CHỨNG KHOÁN BẰNG KỸ THUẬT TỔ HỢP PHÂN TẦNG
### *Stock Price Forecasting via Two-Level Heterogeneous Stacking Ensemble*

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Ridge%20Stacking-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Statsmodels](https://img.shields.io/badge/Statsmodels-ARIMA-2C5BB4)](https://www.statsmodels.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

**Tác giả:** Hàng Hỷ Vinh  
**Báo cáo nghiên cứu toàn văn:** [DỰ BÁO GIÁ CHỨNG KHOÁN BẰNG KỸ THUẬT TỔ HỢP PHÂN TẦNG (PDF)](docs/DỰ-BÁO-GIÁ-CHỨNG-KHOÁN-BẰNG-KỸ-THUẬT-TỔ-HỢP-PHÂN-TẦNG.pdf)

---

## 1. Tổng quan Dự án (Executive Summary)

Chuỗi thời gian giá cổ phiếu mang bản chất **không dừng (non-stationary)**, nhiễu cao, phân phối lệch phải có đuôi dày và chịu tác động đan xen giữa xu hướng tuyến tính dài hạn lẫn các cú sốc phi tuyến ngắn hạn. Việc chỉ dựa vào một họ mô hình đơn lẻ thường dẫn đến đánh đổi giữa độ chệch (bias) và phương sai (variance): các mô hình thống kê cổ điển nắm bắt tốt cấu trúc tự tương quan tuyến tính nhưng phản ứng trễ tại các điểm đảo chiều, trong khi mạng nơ-ron học sâu biểu diễn mạnh các quan hệ phi tuyến nhưng nhạy cảm với cấu hình siêu tham số.

Dự án này xây dựng một quy trình nghiên cứu định lượng đầu-cuối (**End-to-End Quantitative Forecasting Pipeline**) ứng dụng **Kỹ thuật Học Tổ hợp Phân tầng 2 mức (Two-Level Stacking Ensemble)** trên dữ liệu lịch sử 16 năm (`2010–2026`, `35.765` bản ghi) của nhóm cổ phiếu vốn hóa hàng đầu thuộc chỉ số **S&P 500**:

- **Tầng cơ sở (Level-0 Base Learners):** Phối hợp đa dạng họ mô hình gồm **ARIMA$(p, d, q)$** dự báo cuốn chiếu (Rolling Forecast) để trích xuất thành phần tuyến tính, song hành cùng hai kiến trúc mạng hồi quy có cổng **LSTM** và **GRU** (tối ưu qua **162 cấu hình Grid Search**) để học phụ thuộc phi tuyến dài–ngắn hạn.
- **Tầng tổng hợp (Level-1 Meta-Learner):** Sử dụng **Ridge Regression (điều chuẩn $L_2$)** học trọng số kết hợp tối ưu trên các dự báo *Out-of-Fold (OOF)* tuân thủ nghiêm ngặt trật tự thời gian, giúp triệt tiêu hiện tượng đa cộng tuyến giữa các dự báo thành phần và ngăn chặn hoàn toàn rò rỉ dữ liệu tương lai (*look-ahead bias*).

> [!IMPORTANT]
> **Điểm nhấn kết quả trên tập Test độc lập (Mã mục tiêu AAPL, giai đoạn 2023–2026):**
> - **Giảm 20,8% sai số RMSE** so với mô hình học sâu đơn lẻ tốt nhất (`3,806 USD` so với `4,807 USD` của LSTM và `5,424 USD` của GRU) và **giảm 68,4%** so với ARIMA (`12,052 USD`).
> - Đạt **MAPE = 1,344%**, hệ số xác định **$R^2 = 0,985$**, độ chính xác dự báo chiều biến động **Directional Accuracy (DA) = 76,92%**, và sai số mô phỏng biên độ dao động thấp nhất (**V-RMSE = 3,734**).

---

## 2. Kiến trúc Hệ thống (System Architecture)

![Kiến trúc tổng thể mô hình tổ hợp phân tầng](assets/architecture_stacking_overview.png)

Luồng xử lý dữ liệu và huấn luyện mô hình được thiết kế thành bốn khối module tách biệt từ dữ liệu thô đến dự báo hợp nhất:

```mermaid
flowchart LR
    subgraph S1["1. Data & Feature Pipeline"]
        RAW["S&P 500 OHLCV (2010–2026)"] --> QC["Kiểm định Logic & Winsorization"]
        QC --> FE["Trích xuất 84 Đặc trưng Kỹ thuật"]
        FE --> SPLIT["Chia chuỗi Thời gian (Train / Val / Test)"]
    end

    subgraph S2["2. Level-0 Base Learners"]
        SPLIT --> ARIMA["ARIMA(p, d, q) (Log + Rolling 20 phiên)"]
        SPLIT --> LSTM["LSTM(64) (30 Timesteps • Grid Search)"]
        SPLIT --> GRU["GRU(64) (Update & Reset Gates)"]
    end

    subgraph S3["3. Out-of-Fold Meta Matrix"]
        ARIMA --> OOF["Vector dự báo z = [ŷ_ARIMA, ŷ_LSTM, ŷ_GRU]"]
        LSTM --> OOF
        GRU --> OOF
    end

    subgraph S4["4. Level-1 Meta-Learner"]
        OOF --> RIDGE["Ridge Regression (Điều chuẩn phạt L2)"]
        RIDGE --> OUT["Dự báo Giá Đóng cửa ŷ(t+1)"]
    end
```

---

## 3. Tóm tắt Phương pháp Nghiên cứu (Methodology)

### 3.1. Thu thập, Kiểm định Chất lượng & Kỹ thuật Đặc trưng (84 biến)

Bộ dữ liệu gốc **Top 10 S&P 500 Stocks (2010–2026 Analysis)** từ Kaggle gồm `35.765` quan sát giao dịch theo ngày với 8 trường cơ bản (`Date`, `Ticker`, `Open`, `High`, `Low`, `Close`, `Adj_Close`, `Volume`). Quy trình tiền xử lý tại [`src/preprocessing.py`](src/preprocessing.py) thực thi 4 lớp chuẩn hóa:

1. **Kiểm định toàn vẹn dữ liệu (`Data Integrity Audit`):**
   - Kiểm tra ràng buộc logic thị trường: $\text{Low}_t \le \{\text{Open}_t, \text{Close}_t\} \le \text{High}_t$ và $\text{Volume}_t \ge 0$ (phát hiện và loại bỏ bản ghi sai lệch logic, giữ `35.764` quan sát sạch).
   - Kiểm tra tính duy nhất của khóa chính `(Ticker, Date)` và rà soát khoảng cách phiên giao dịch (`date_diff > 1` do ngày nghỉ lễ/cuối tuần).
2. **Nhận diện ngoại lai & Cắt ngưỡng biên (`Outlier Capping`):**
   - Kết hợp phương pháp khoảng tứ phân vị $[Q_1 - 1,5\,\text{IQR},\; Q_3 + 1,5\,\text{IQR}]$ và điểm chuẩn hóa $|Z\text{-score}| > 3$ theo từng mã cổ phiếu.
   - Áp dụng **Winsorization** ở ngưỡng phân vị `[1%, 99%]` trên chuỗi lợi suất thay vì xóa dòng, giúp giảm tác động của các cú sốc cực đoan mà vẫn bảo toàn tính liên tục của chuỗi thời gian.
3. **Xây dựng không gian đặc trưng tài chính & thời gian:**

| Nhóm đặc trưng | Các biến tiêu biểu | Ý nghĩa định lượng |
| :--- | :--- | :--- |
| **Lợi suất (Returns)** | `Return`, `Log_Return`, `Return_winsorized` | Tỷ suất sinh lợi đơn và logarit $\ln(\text{Close}_t / \text{Close}_{t-1})$ phản ánh biến thiên tương đối. |
| **Thời gian & Chu kỳ** | `Year`, `Month`, `Quarter`, `WeekOfYear`, `Month_sin/cos`, `WeekOfYear_sin/cos` | Mã hóa lượng giác $\sin(2\pi m/12), \cos(2\pi m/12)$ bảo toàn khoảng cách tuần hoàn cuối năm – đầu năm. |
| **Biên độ Giá trong phiên** | `Price_Range`, `Daily_Change`, `Daily_Change_Pct`, `HL_Pct`, `OC_Pct` | Đo cường độ dao động nội phiên (intraday spread) và áp lực mua/bán giữa mở cửa – đóng cửa. |
| **Làm trơn Xu hướng** | `Close_MA_{5,10,20}`, `Close_Median_{5,10,20}`, `Close_EMA_{5,10,20}`, `Close_MA_Gap_{w}` | Lọc nhiễu ngắn hạn và đo độ lệch tương đối của giá hiện tại so với đường xu hướng trung bình động. |
| **Biến động & Thanh khoản trượt** | `Rolling_Volatility_{5,10,20}`, `Rolling_Return_Mean_{w}`, `Volume_MA_{w}`, `Volume_Ratio_{w}` | Đo rủi ro biến động cục bộ và đột biến khối lượng giao dịch $\text{Volume}_t / \text{Volume\_MA}_N$. |
| **Động lượng & Biến trễ** | `Momentum_{5,10,20}`, `Close_Lag_{1,2,3,5}`, `Return_Lag_{1,2,3,5}`, `Volume_Lag_{1,2,3,5}` | Nắm bắt quán tính xu hướng và cấu trúc tự tương quan nhiều bước trễ trước khi dự báo `Target_Close_t+1`. |

4. **Phân tích Khám phá (EDA) & Chuẩn hóa không rò rỉ:**
   - Phân rã chuỗi thời gian cộng tính, bộ lọc **Hodrick–Prescott** ($y_t = \tau_t + c_t$) và lược đồ **ACF/PACF** xác nhận chuỗi giá có xu hướng tăng dài hạn mạnh, không dừng, tự tương quan suy giảm chậm và **không có tính mùa vụ cố định** (cơ sở lựa chọn ARIMA thay vì SARIMA).
   - Các bộ biến đổi `MinMaxScaler` / `Z-score` được **khớp (`fit`) độc lập chỉ trên tập Train** rồi mới ánh xạ (`transform`) sang Validation và Test.

---

### 3.2. Giao thức Tổ hợp Theo Thời gian Chống Rò rỉ Dữ liệu (Temporal OOF Protocol)

Khác với dữ liệu bảng tĩnh có thể dùng K-Fold ngẫu nhiên, dữ liệu chứng khoán bắt buộc bảo toàn quan hệ nhân quả theo thời gian (`shuffle=False`). Dự án áp dụng giao thức tạo đặc trưng Meta hai vòng nghiêm ngặt:

![Giao thức tạo đặc trưng Meta theo thời gian](assets/temporal_stacking_protocol.png)

- **Vòng 1 (Sinh tập `Meta-Train`):** Các mô hình Level 0 huấn luyện trên phần đầu chuỗi lịch sử (`Train`) và dự báo ra ngoài mẫu trên giai đoạn kế tiếp (`Validation`, `2021–2023`) để tạo ma trận huấn luyện cho Meta-Learner.
- **Vòng 2 (Sinh tập `Meta-Test`):** Tập lịch sử được mở rộng (`Train + Validation`, `2010–2023`) để dự báo độc lập trên tập `Test` hoàn toàn chưa từng xuất hiện (`2023–2026`). Mô hình Level-1 Ridge Regression chỉ đánh giá **duy nhất một lần** trên tập `Meta-Test` này.

---

### 3.3. Thiết kế các Mô hình Cơ sở ở Level 0

#### (a) Mô hình Thống kê Cổ điển — Rolling ARIMA$(p, d, q)$
Triển khai tại [`src/models/arima_forecaster.py`](src/models/arima_forecaster.py) và [`notebooks/02_level0_arima_rolling.ipynb`](notebooks/02_level0_arima_rolling.ipynb):
- **Ổn định phương sai & Kiểm định tính dừng:** Biến đổi logarit tự nhiên $\tilde{y}_t = \ln(y_t)$ kết hợp kiểm định nghiệm đơn vị **Augmented Dickey–Fuller (ADF, $\alpha = 0,05$)** để xác định bậc sai phân $d$.
- **Tối ưu bậc mô hình:** Duyệt từng bước (*stepwise search*) trên không gian $p, q \in [0, 3]$ bằng `auto_arima` nhằm cực tiểu hóa tiêu chí thông tin **AIC**:

$$y'_t = c + \sum_{i=1}^{p} \phi_i y'_{t-i} + \sum_{j=1}^{q} \theta_j \varepsilon_{t-j} + \varepsilon_t$$

- **Dự báo cuốn chiếu (Rolling Forecast):** Dự báo từng phiên $t+1$, cập nhật quan sát thực tế mới vào lịch sử và **huấn luyện lại định kỳ sau mỗi 20 phiên giao dịch** (`refit_interval = 20`) nhằm thích ứng với sự dịch chuyển chế độ thị trường mà vẫn tối ưu chi phí tính toán, sau đó hàm mũ hóa $\hat{y}_t = \exp(\hat{\tilde{y}}_t)$ về đơn vị USD.

#### (b) Mạng Nơ-ron Hồi quy Học sâu — LSTM & GRU (Grid Search 162 cấu hình)
Triển khai tại [`src/models/rnn_forecaster.py`](src/models/rnn_forecaster.py) và [`notebooks/03_level0_lstm_gru_grid_search.ipynb`](notebooks/03_level0_lstm_gru_grid_search.ipynb):
- **Kiến trúc mạng chuẩn hóa:** Cửa sổ trượt 3 chiều `(samples, time_steps, features)` (ghép nối `time_steps` phiên cuối của tập Train làm ngữ cảnh mở đầu cho tập Test) đưa qua tầng hồi quy `LSTM(64)` hoặc `GRU(64)` $\rightarrow$ `Dropout(0.2)` $\rightarrow$ `Dense(32, ReLU)` $\rightarrow$ `Dense(1)`.
- **Cơ chế cổng bộ nhớ:**
  - **LSTM** duy trì đường truyền trạng thái tế bào tuyến tính $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ điều phối bởi ba cổng quên ($f_t$), cổng vào ($i_t$) và cổng ra ($o_t$), giúp bảo toàn gradient qua chuỗi dài.
  - **GRU** tinh gọn cấu trúc còn hai cổng cập nhật ($z_t$) và đặt lại ($r_t$) trên một trạng thái ẩn duy nhất $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$, giảm số lượng tham số và tăng tốc độ hội tụ.
- **Tối ưu hóa siêu tham số (162 tổ hợp):** Duyệt toàn diện qua `model` $\in \{\text{LSTM}, \text{GRU}\}$, `time_steps` $\in \{10, 20, 30\}$, `optimizer` $\in \{\text{SGD}, \text{Adam}, \text{RMSprop}\}$, `batch_size` $\in \{8, 16, 32\}$, `learning_rate` $\in \{10^{-2}, 10^{-3}, 10^{-4}\}$ cùng bộ ba callback `EarlyStopping(patience=30)`, `ReduceLROnPlateau(factor=0.5, patience=10)` và `ModelCheckpoint` với hạt giống ngẫu nhiên cố định (`seed=42`).

---

### 3.4. Tầng Tổ hợp Level 1 — Meta-Learner Ridge Regression

Triển khai tại [`src/models/ridge_stacking.py`](src/models/ridge_stacking.py) và [`notebooks/04_level1_ridge_stacking.ipynb`](notebooks/04_level1_ridge_stacking.ipynb):

Do dự báo của ARIMA, LSTM và GRU cùng nhắm tới một chuỗi giá mục tiêu nên có độ tương quan cao (đa cộng tuyến mạnh). Hồi quy OLS thông thường dễ sinh hệ số bất ổn định và quá khớp; vì vậy **Ridge Regression** với thành phần phạt chuẩn $L_2$ ($\lambda = 1,0$) được chọn làm Meta-Learner:

$$J(w) = \sum_{i=1}^{n} \left(y_i - \hat{y}_{\text{final}, i}\right)^2 + \lambda \sum_{j=1}^{3} w_j^2, \qquad \hat{y}_{\text{final}} = w_0 + w_1 \hat{y}_{\text{ARIMA}} + w_2 \hat{y}_{\text{LSTM}} + w_3 \hat{y}_{\text{GRU}}$$

---

### 3.5. Hệ thống Chỉ số Đánh giá Đa chiều

Bên cạnh các thước đo độ lớn sai số truyền thống (**MSE**, **RMSE**, **MAE**, **MAPE**, **$R^2$**), dự án đánh giá thêm hai chỉ số chuyên biệt cho giao dịch định lượng tại [`src/metrics.py`](src/metrics.py):

- **Directional Accuracy (DA — Độ chính xác xu hướng):** Tỷ lệ phiên dự báo đúng chiều tăng/giảm của giá đóng cửa:

$$\text{DA} = \frac{1}{n - 1} \sum_{t=2}^{n} \mathbb{I}\Big(\operatorname{sgn}(y_t - y_{t-1}) = \operatorname{sgn}(\hat{y}_t - \hat{y}_{t-1})\Big)$$

- **Volatility RMSE (V-RMSE — Sai số biên độ biến động):** Đo mức độ mô hình tái hiện trung thực cường độ dao động thực tế quanh mức trung bình thay vì chỉ làm phẳng đường dự báo.

---

## 4. Kết quả Thực nghiệm (Experimental Results)

### 4.1. Bảng Đối sánh Hiệu năng Cuối cùng trên Tập Test (Mã mục tiêu: AAPL)

| Hạng | Mô hình | Tầng | MSE ↓ | RMSE (USD) ↓ | MAE (USD) ↓ | MAPE (%) ↓ | $R^2$ ↑ | DA (%) ↑ | V-RMSE ↓ |
| :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **Ridge Stacking** | **Level 1** | **14,486** | **3,806** | **2,924** | **1,344** | **0,985** | **76,92** | **3,734** |
| 2 | LSTM (`ts=30, Adam`) | Level 0 | 23,110 | 4,807 | 3,946 | 1,732 | 0,976 | 75,74 | 3,772 |
| 3 | GRU (`ts=20, Adam`) | Level 0 | 29,421 | 5,424 | 4,516 | 2,011 | 0,970 | 74,56 | 3,858 |
| 4 | ARIMA (Rolling 20 phiên) | Level 0 | 145,258 | 12,052 | 9,430 | 4,288 | 0,852 | 48,52 | 7,631 |

![Dashboard tổng hợp kết quả thực nghiệm](assets/benchmark_dashboard.png)

### 4.2. Phân tích Trọng số Meta-Learner & Quỹ đạo Dự báo

Trọng số thực tế trích xuất từ mô hình đã huấn luyện [`models/level1_meta/ridge_meta_learner.pkl`](models/level1_meta/ridge_meta_learner.pkl):

| Thành phần đầu vào | Trọng số học được ($w_j$) | Diễn giải động học |
| :--- | ---: | :--- |
| Dự báo của **GRU** ($\hat{y}_{\text{GRU}}$) | **`+0,625216`** | Đóng góp tỷ trọng cao nhất nhờ phản ứng nhạy và ổn định với biến động ngắn hạn ($V\text{-RMSE}$ tốt). |
| Dự báo của **LSTM** ($\hat{y}_{\text{LSTM}}$) | **`+0,464395`** | Bổ sung khả năng ghi nhớ phụ thuộc dài hạn với cửa sổ 30 phiên giao dịch. |
| Dự báo của **ARIMA** ($\hat{y}_{\text{ARIMA}}$) | **`-0,041273`** | Hiệu chỉnh nhẹ độ trễ quán tính tuyến tính từ cơ chế Rolling Forecast, đóng vai trò mốc đối chứng thống kê. |
| Hệ số chệch (**Intercept** $w_0$) | **`-4,992144`** | Cân bằng mức nền trên thang giá USD thực tế. |

#### Dự báo cuối cùng của Ridge Stacking so với giá thực tế AAPL (Tập Test 2023–2026)
![Dự báo cuối cùng của Ridge Stacking so với giá thực tế AAPL trên tập Test](assets/final_ridge_stacking_forecast.png)

#### Đối sánh quỹ đạo dự báo giữa Ridge Stacking và 3 mô hình cơ sở Level 0
![So sánh quỹ đạo dự báo giữa Ridge Stacking và 3 mô hình cơ sở Level 0](assets/base_learners_vs_ridge_stacking.png)

---

## 5. Cấu trúc Kho Mã nguồn (Repository Structure)

```text
.
├── README.md                                  # Tổng quan dự án, kiến trúc, phương pháp & kết quả
├── LICENSE                                    # Giấy phép MIT (Hàng Hỷ Vinh)
├── requirements.txt                           # Danh sách thư viện Python & phiên bản phụ thuộc
├── .gitignore                                 # Quy tắc loại trừ tệp tạm, cache & kho lưu trữ nháp cục bộ
│
├── assets/                                    # Hình minh họa kiến trúc & dashboard kết quả trên README
│   ├── architecture_stacking_overview.png
│   ├── temporal_stacking_protocol.png
│   ├── benchmark_dashboard.png
│   ├── final_ridge_stacking_forecast.png
│   └── base_learners_vs_ridge_stacking.png
│
├── docs/                                      # Báo cáo khoa học chi tiết
│   └── DỰ-BÁO-GIÁ-CHỨNG-KHOÁN-BẰNG-KỸ-THUẬT-TỔ-HỢP-PHÂN-TẦNG.pdf
│
├── data/                                      # Dữ liệu gốc, tập chia thời gian AAPL & đặc trưng tầng Meta
│   ├── README.md
│   ├── raw/sp500_top10_stocks_raw.csv
│   ├── processed/aapl_splits/                 # Tập Train / Val / Test theo trật tự thời gian
│   └── meta_features/                         # Dự báo Out-of-Fold từ Level 0 cho Level 1
│
├── src/                                       # Mã nguồn Python module hóa chuẩn PEP8
│   ├── preprocessing.py                       # Kiểm định chất lượng, Winsorization & 84 đặc trưng
│   ├── metrics.py                             # Bộ 8 chỉ số đánh giá sai số & xu hướng tài chính
│   └── models/
│       ├── arima_forecaster.py                # Kiểm định ADF, Log-ARIMA & Rolling Forecast 20 phiên
│       ├── rnn_forecaster.py                  # Mạng LSTM/GRU 3D sequence & Grid Search 162 cấu hình
│       └── ridge_stacking.py                  # Tầng tổ hợp Level-1 Ridge Regression (L2)
│
├── notebooks/                                 # Jupyter Notebooks thực nghiệm tuần tự theo từng giai đoạn
│   ├── 01_data_cleaning_and_eda.ipynb
│   ├── 02_level0_arima_rolling.ipynb
│   ├── 03_level0_lstm_gru_grid_search.ipynb
│   ├── 04_level1_ridge_stacking.ipynb
│   └── experiments/transformer_exploration.ipynb
│
├── models/                                    # Trọng số mô hình đã huấn luyện (.keras, .pkl, .pth)
│   ├── level0_rnn/best_by_ticker/
│   ├── level1_meta/ridge_meta_learner.pkl
│   └── experiments/transformer_model.pth
│
└── results/                                   # Bảng số liệu thực nghiệm CSV & đồ thị dự báo chi tiết
    ├── metrics/
    └── figures/
```

---

## 6. Hướng dẫn Cài đặt & Tái lập Thực nghiệm (Quickstart)

### Bước 1: Thiết lập môi trường
```bash
git clone https://github.com/HyVinh/DU-BAO-GIA-CHUNG-KHOAN-BANG-KY-THUAT-TO-HOP-PHAN-TANG.git
cd "DU-BAO-GIA-CHUNG-KHOAN-BANG-KY-THUAT-TO-HOP-PHAN-TANG"

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Chạy pipeline tiền xử lý & trích xuất đặc trưng từ dữ liệu gốc
```bash
python -m src.preprocessing \
  --input data/raw/sp500_top10_stocks_raw.csv \
  --output data/processed/stock_processed_final.csv
```

### Bước 3: Khám phá & chạy lại các thực nghiệm qua Jupyter Notebook
```bash
jupyter lab notebooks/
```
Thứ tự thực thi khuyến nghị:
1. `01_data_cleaning_and_eda.ipynb` — Kiểm định dữ liệu, xử lý ngoại lai & phân tích EDA.
2. `02_level0_arima_rolling.ipynb` — Huấn luyện cuốn chiếu ARIMA 2 vòng sinh đặc trưng OOF.
3. `03_level0_lstm_gru_grid_search.ipynb` — Tìm kiếm lưới siêu tham số cho LSTM & GRU.
4. `04_level1_ridge_stacking.ipynb` — Kiểm tra trọng số `ridge_meta_learner.pkl` & đối sánh hiệu năng tổng hợp.

---

## 7. Tác giả & Bản quyền

- **Tác giả:** Hàng Hỷ Vinh
- **Giấy phép:** Phát hành dưới giấy phép [MIT License](LICENSE).
