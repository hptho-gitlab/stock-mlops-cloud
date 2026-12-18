# 📘 Tổng Quan Dự Án Chính Thức — Tài Liệu Cung Cấp Ngữ Cảnh (v3, Tiếng Việt)

**Mục đích của tài liệu:** Đây là tài liệu tham chiếu ngữ cảnh có tính thẩm quyền cao nhất cho dự án. Bất kỳ mô hình AI, cộng tác viên hoặc người phản biện nào đọc tài liệu này đều phải có khả năng tái cấu trúc đầy đủ phạm vi, kiến trúc, các ràng buộc và lộ trình triển khai của dự án mà không cần giải thích bổ sung. Mọi phát biểu dưới đây phải được xem là **ràng buộc bắt buộc của dự án**, không phải gợi ý. Phiên bản này (v3) thay thế hoàn toàn các phiên bản trước đó; mọi hướng dẫn cũ xung đột với tài liệu này đều không còn hiệu lực.

---

## 1. Thông Tin Chung Về Dự Án (Project Metadata)

| Trường thông tin | Giá trị |
|---|---|
| **Tên đề tài** | Building an Automated Stock Data Pipeline and Integrating AI for Analysis and Monitoring on Cloud Infrastructure *(Xây dựng đường ống dữ liệu chứng khoán tự động và tích hợp AI để phân tích và giám sát trên hạ tầng đám mây)* |
| **Tác giả** | Hà Phúc Thọ — Sinh viên năm cuối ngành Công nghệ Thông tin, Trường Đại học Thủ Dầu Một (TDMU) |
| **Loại tài liệu** | Khóa luận Tốt nghiệp (Đại học, chuyên ngành CNTT) |
| **Định hướng nghề nghiệp** | Data Engineer / Cloud Engineer |
| **Trọng tâm cốt lõi** | Kỹ thuật Dữ liệu (Data Engineering), Cloud/DevOps và MLOps ứng dụng (Applied MLOps). Tầng AI bao gồm duy nhất các **mô hình Học máy / Học sâu tự huấn luyện (custom-trained Machine Learning / Deep Learning)** do chính tác giả huấn luyện, đánh giá, đóng gói, quản lý phiên bản và phục vụ suy luận bên trong hệ thống. |
| **Ràng buộc bắt buộc về sử dụng AI** | ✅ **Bắt buộc:** Tự huấn luyện, đánh giá, đóng gói, quản lý phiên bản và triển khai phục vụ các mô hình ML/DL cho đúng hai mục đích: (1) dự báo giá cổ phiếu kèm so sánh định lượng giữa các mô hình (XGBoost so với LSTM), và (2) phát hiện bất thường hạ tầng theo hướng AIOps (Isolation Forest). <br>❌ **Nghiêm cấm:** Gọi BẤT KỲ API AI tạo sinh hoặc API sinh văn bản lưu trữ bên ngoài nào của bên thứ ba (thuộc bất kỳ nhà cung cấp nào) cho bất kỳ mục đích gì, cũng như mọi hình thức tương tác mô hình dựa trên chỉ thị văn bản cho phân tích thị trường hoặc AIOps. Không có bất kỳ khóa API nhà cung cấp AI nào tồn tại trong dự án này. Mọi đề xuất thay thế mô hình tự huấn luyện bằng một dịch vụ AI lưu trữ bên ngoài đều nằm ngoài phạm vi và phải bị từ chối. |

---

## 2. Đặt Vấn Đề & Giải Pháp Đề Xuất

### Đặt vấn đề
Các nhà đầu tư cá nhân và sinh viên nghiên cứu thị trường tài chính thiếu một hệ thống tự lưu trữ (self-hosted), minh bạch và tự động hóa để thu thập dữ liệu thị trường chứng khoán hằng ngày, làm sạch dữ liệu một cách đáng tin cậy, tính toán các chỉ báo kỹ thuật và đưa ra các dự báo có thể đo lường, tái lập được — mà không phụ thuộc vào các bảng điều khiển đóng của bên thứ ba hoặc thao tác bảng tính thủ công. Chỉ riêng dữ liệu giá thô là chưa đủ để hỗ trợ ra quyết định, và một kết quả dự báo chỉ thực sự đáng tin cậy khi được so sánh với mô hình cơ sở (baseline) và được đánh giá theo đúng kỷ luật chuỗi thời gian (không rò rỉ dữ liệu — Data Leakage). Bên cạnh đó, phần lớn các đồ án dữ liệu của sinh viên chỉ dừng lại ở "một notebook chạy được trên máy cá nhân" mà chưa giải quyết các bài toán vận hành thực tế: đóng gói container (containerization), triển khai lên đám mây, bảo mật mạng, triển khai và quản lý phiên bản mô hình (MLOps), sao lưu – phục hồi sau thảm họa, hay giám sát sức khỏe hạ tầng.

### Giải pháp
Xây dựng một đường ống dữ liệu (data pipeline) kết hợp MLOps hoàn chỉnh (end-to-end) triển khai trên nền tảng đám mây với các năng lực sau:

1. **Trích xuất (Extract)** dữ liệu OHLCV thị trường chứng khoán Hoa Kỳ cho 7 mã cổ phiếu công nghệ thanh khoản cao (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`) thông qua HTTPS API của `yfinance` — thực hiện nạp bù lịch sử 5 năm một lần ban đầu, sau đó chạy lô hằng ngày (daily batch) tự động sau khi thị trường Hoa Kỳ đóng cửa.
2. **Biến đổi (Transform)** dữ liệu thô bằng Pandas (làm sạch, khử trùng lặp, chuẩn hóa kiểu dữ liệu) và thực hiện **kỹ thuật đặc trưng (Feature Engineering)** (SMA, EMA, RSI, MACD, Bollinger Bands, tỷ suất sinh lời trễ — lagged returns, biến động khối lượng giao dịch).
3. **Huấn luyện ngoại tuyến (Offline Training)** (trên GPU máy trạm cá nhân của tác giả, RTX 3050) hai mô hình dự báo cạnh tranh trên cùng một tập dữ liệu — **XGBoost** (mô hình cơ sở dạng bảng dựa trên cây quyết định) và **LSTM** (mô hình chuỗi Học sâu PyTorch) — áp dụng phân chia dữ liệu nghiêm ngặt theo trình tự thời gian và chỉ khớp bộ chuẩn hóa (scaler) trên tập huấn luyện.
4. **Đánh giá (Evaluate)** định lượng cả hai mô hình (RMSE, MAE, MAPE, Directional Accuracy) và **đóng gói (Package)** chúng (LSTM → `ONNX`; XGBoost + bộ chuẩn hóa → `joblib`), nạp các artifact đã đánh phiên bản từ Docker volume cục bộ `./models/` ở Tier 1 và phát hành lên **Model Registry trên AWS S3** ở Tier 2.
5. **Phục vụ suy luận (Serve)** các mô hình trong môi trường sản xuất thông qua **Batch Inference** hằng ngày gọn nhẹ trên EC2 (`onnxruntime` + `joblib`, không cài đặt framework Học sâu nặng), ghi kết quả dự báo và theo dõi sai số thực tế so với dự báo vào PostgreSQL.
6. **Trực quan hóa (Visualize)** dữ liệu giá, chỉ báo kỹ thuật, lớp phủ dự báo, lịch sử sai số mô hình và trạng thái sức khỏe hệ thống thông qua bảng điều khiển trực tiếp Streamlit + Plotly.
7. **Vận hành tự động** không cần can thiệp thủ công theo lịch trình cố định hằng ngày.
8. **Triển khai với các tiêu chuẩn bảo mật cấp độ sản xuất** (phân đoạn mạng VPC, nguyên tắc đặc quyền tối thiểu IAM Role, quản lý bí mật, sao lưu tự động, giám sát và cảnh báo).
9. **Phát hiện bất thường hạ tầng** bằng mô hình học không giám sát **Isolation Forest** (scikit-learn) được huấn luyện trên hành vi vận hành bình thường của hệ thống, sử dụng 100% dữ liệu đo lường nội bộ (chỉ số máy chủ/container, chỉ số CloudWatch, các view chẩn đoán của PostgreSQL) và gửi cảnh báo tới quản trị viên qua Telegram.

### Ý nghĩa & Định vị (Positioning)
Dự án này thể hiện **năng lực của Data Engineer / Cloud Engineer được mở rộng với MLOps ứng dụng**. Điểm khác biệt so với một đồ án sinh viên thông thường nằm ở sự kết hợp giữa các mô hình tự huấn luyện thực thụ với kỷ luật hạ tầng chặt chẽ: mô hình hóa chuỗi thời gian không rò rỉ dữ liệu (no Data Leakage), so sánh mô hình bài bản, phục vụ suy luận gọn nhẹ dựa trên `ONNX` dưới giới hạn RAM khắt khe, quản lý phiên bản mô hình qua Model Registry trên S3, cô lập bằng Docker, phân đoạn mạng VPC, phân quyền tối thiểu IAM, sao lưu tự động và vòng lặp AIOps giữ toàn bộ dữ liệu đo lường bên trong VPC. AI là một sản phẩm kỹ thuật nội bộ cấp một — không phải dịch vụ thuê ngoài.

---

## 3. Kiến Trúc Hệ Thống (Luồng ETL, MLOps & Đám Mây)

### 3.1 Luồng Dữ Liệu Logic & MLOps

**(a) Luồng vận hành hằng ngày — ETL + Feature Engineering + Batch Inference + Registry/Backup + Dashboard**

```
                 [yfinance API]  (HTTPS — 7 tickers: AAPL, MSFT, NVDA,
                       │          GOOGL, AMZN, META, TSLA)
                       ▼
        [Extractor — Python]  ── initial 5-year backfill (~1,250 days/ticker)
                       │         + daily batch after US close
                       │         (supports target_date parameter for backfill/testing)
                       ▼
                raw OHLCV data
                       │
                       ▼
    [Transformer — Pandas]  clean → dedupe → standardize dtypes
                        │
                        ▼
    [Loader — psycopg2/SQLAlchemy] ──► [PostgreSQL]  (upsert new-day clean OHLCV)
                        │
                        ▼
    [Read trailing lookback window FROM PostgreSQL]
       last 60–100 trading days per ticker (warm-up history, not only today's row)
                        │
                        ▼
    [Feature Engineering — Pandas]  SMA, EMA, RSI, MACD, Bollinger Bands,
                        │            lagged returns, volume change
                        │            (computed over the full window → no NaNs
                        │             for the latest day; only new rows persisted)
                        ▼
    [Loader] ──► [PostgreSQL]  (indicators for the new trading day)
                        │
                        ▼
    [Batch Inference — onnxruntime + joblib]
         ▲              │  1. load versioned artifacts (Tier 1: local ./models/
         │              │     Docker volume; Tier 2: pulled from S3 registry)
         │              │  2. apply TRAIN-fitted scalers (joblib)
         │              │  3. XGBoost (joblib) on the latest feature row
         │              │     + LSTM (ONNX) on the exact last 30 trading-day sequence
         │              ▼
         │     predictions (XGBoost & LSTM) + actual-vs-predicted error tracking
         │              │
         │              ▼
  [Model artifacts]              [PostgreSQL]  ◄── read-only queries ──┐
   Tier 1: ./models/ volume      (predictions, eval metrics,           │
   Tier 2: S3 Model Registry      AIOps telemetry)             [Streamlit + Plotly Dashboard]
           s3://<bucket>/models/
                                       │                      ──► End User (Browser, 80/443)
                                       ▼
                    [Backup Job] ── pg_dump ──► [AWS S3 — DB Backups] (Tier 2)
```

**(b) Vòng lặp Huấn luyện & Đánh giá Ngoại tuyến trên GPU Cục bộ (máy trạm của tác giả, RTX 3050 — KHÔNG chạy trên EC2)**

```
 [PostgreSQL / exported OHLCV + indicators dataset]
                       │
                       ▼
        [Chronological Split — Train | Validation | Test]
        (NO random shuffling; time order strictly preserved)
                       │
                       ▼
        [Fit MinMaxScaler / StandardScaler on TRAIN split ONLY]
        (apply fitted scaler to Validation and Test — no future leakage)
                       │
          ┌────────────┴─────────────┐
          ▼                          ▼
 [XGBoost — tabular features]   [LSTM — PyTorch, GPU,
  (tree-based ML baseline)       rolling window e.g. 30 trading days]
          │                          │
          └────────────┬─────────────┘
                       ▼
        [Evaluation on identical Test set]
        RMSE · MAE · MAPE · Directional Accuracy
                       │
                       ▼
        [Package]  LSTM ──► ONNX (.onnx)
                   XGBoost + scalers ──► joblib (.joblib)
                       │
                       ▼
         [Tier 1: copy versioned artifacts + metrics ──► ./models/<version>/
                  (local Docker volume mounted into the inference container)]
         [Tier 2: publish the same artifacts ──► AWS S3 Model Registry
                  s3://<bucket>/models/<version>/]
                        │
                        ▼
         (production daily pipeline loads the approved version)
```

**(c) Luồng AIOps Song song — Isolation Forest → Telegram Webhook (100% bên trong VPC)**

```
 [psutil — host/container CPU, RAM, disk]   [AWS CloudWatch — EC2 CPU (+ RAM/Disk
                                                 via optional Agent)]
                   │                                  │
                   │     [PostgreSQL diagnostic views: pg_stat_activity,
                   │      pg_stat_database — active connections,
                   │      long-running queries, locks]
                   │                  │               │
                   └──────────────────┼───────────────┘
                                      ▼
                    [AIOps Monitor — Python, periodic]
                       feature vector from internal telemetry
                                      │
                                      ▼
                  [Isolation Forest — scikit-learn, trained on
                   normal operating behavior, runs LOCALLY in container]
                                      │
                                      ▼
                      anomaly_score  vs.  threshold  →  is_anomaly flag
                                       │
                                       ▼
                    [Write EVERY record to PostgreSQL — ALWAYS, before branching:
                     telemetry features + anomaly_score + is_anomaly]
                                       │              └──► Streamlit dashboard:
                                       │                   full AIOps anomaly history
           (or CloudWatch Alarm fires) │
                                       ▼
                             is_anomaly == true?
                        ┌──────no──────┴──────yes──────┐
                        ▼                              ▼
                 (no alert; continue           [Structured Alert: anomaly_score
                  next sampling cycle)          + offending CPU/RAM/DB metrics]
                                                        │
                                                        ▼
                                          [Telegram Webhook] ──► Admin
                                          (diagnosis/alerting only; recovery
                                           follows the documented Runbook)
```

### 3.2 Tầng Điều Phối (Orchestration Layer)
- **Tác vụ lô hằng ngày (ETL → Feature Engineering → Batch Inference → Load → Backup)** được kích hoạt bởi **cron (Tier 1)** và sau đó nâng cấp lên **Apache Airflow (Tier 2)** dưới dạng một DAG duy nhất, tuyệt đối không thực thi thủ công. Airflow vận hành với executor tối giản (`LocalExecutor` hoặc `SequentialExecutor`) nhằm bảo vệ ngân sách 2 GB RAM. Tại thời điểm bắt đầu bước suy luận, các artifact mô hình được nạp từ Docker volume cục bộ `./models/` (Tier 1) hoặc tải về từ S3 Model Registry (Tier 2). Trước bước Feature Engineering, DAG đọc cửa sổ dữ liệu lịch sử gần nhất (trailing lookback window) từ PostgreSQL (xem mục 3.4 #14).
- **Quá trình huấn luyện mô hình KHÔNG được điều phối trên EC2.** Đây là quy trình ngoại tuyến được kích hoạt thủ công trên máy trạm có GPU của tác giả; chỉ các artifact đã được đánh phiên bản mới được bàn giao sang môi trường vận hành (volume cục bộ `./models/` ở Tier 1; S3 Model Registry ở Tier 2).
- **Phát hiện bất thường AIOps** chạy liên tục/định kỳ (một vòng lặp lập lịch gọn nhẹ trong container riêng) độc lập với lịch trình ETL hằng ngày, đồng thời được củng cố thêm bởi **AWS CloudWatch Alarms** (ngưỡng CPU của EC2; RAM/Disk chỉ giám sát qua CloudWatch nếu cài đặt CloudWatch Agent tùy chọn) như một tuyến phát hiện thứ hai. Cả hai tuyến đều dẫn tới cùng cơ chế gửi cảnh báo qua Telegram Webhook.

### 3.3 Kiến Trúc Triển Khai Vật Lý / Đám Mây

```
                           ┌──────────────────────────────────────────────────────────────────────────────┐
                           │                                  AWS VPC                                     │
                           │                                                                              │
Internet ──HTTPS───►       │  Public Subnet                                                               │
(80/443 → Nginx/Caddy;     │  ┌────────────────────────────────────────────────────────────────────────┐  │
 22 → author IP only)      │  │ EC2 Instance (t3.small, 2 GB RAM + 2–4 GB Swap)                        │  │
                           │  │ Docker Compose — internal bridge network                               │  │
                           │  │                                                                        │  │
                           │  │ ┌──────────────────────┐        ┌──────────────────────────────┐       │  │
                           │  │ │ Nginx / Caddy        │ :8501  │ Streamlit + Plotly Dashboard │       │  │
                           │  │ │ reverse proxy 80/443 ├───────►│ (internal port 8501 only)    │       │  │
                           │  │ └──────────────────────┘        └──────────────┬───────────────┘       │  │
                           │  │                                                                        │  │
                           │  │ ┌──────────────────────┐        ┌──────────────────────────────┐       │  │
                           │  │ │ Extractor / ETL      │        │ Apache Airflow (Tier 2)      │       │  │
                           │  │ │ + Batch Inference    │        │ LocalExecutor/SequentialExec.│       │  │
                           │  │ │ (onnxruntime, joblib,│        └──────────────────────────────┘       │  │
                           │  │ │  XGBoost)            │                                               │  │
                           │  │ └──────────┬───────────┘        ┌──────────────────────────────┐       │  │
                           │  │            │                    │ AIOps Monitor                │       │  │
                           │  │            │                    │ (Isolation Forest + psutil)  │       │  │
                           │  │            │                    └──────────────────────────────┘       │  │
                           │  │ Tier 1: ./models/ volume  |  Tier 2: S3 Model Registry via IAM role    │  │
                           │  └────────────┬───────────────────────────────────────────────────────────┘  │
                           │               │ (internal VPC route, no NAT)                                 │
                           │  Private Subnet ▼                                                            │
                           │  ┌────────────────────────────────────────────────────────────────────────┐  │
                           │  │ AWS RDS (PostgreSQL)                                                   │  │
                           │  │ — OHLCV + indicators, predictions, eval metrics,                       │  │
                           │  │   AIOps telemetry + anomaly history                                    │  │
                           │  │ — no public endpoint, no internet egress, no NAT Gateway               │  │
                           │  │ — 5432 allowed from EC2 Security Group only                            │  │
                           │  │ — least-priv. PG roles (RW: ETL/Infer/AIOps; RO: Streamlit)            │  │
                           │  └────────────────────────────────────────────────────────────────────────┘  │
                           │                                                                              │
                           │  [AWS CloudWatch] ── EC2 CPU metrics / alarms ──► AIOps Monitor              │
                           └──────────────────────────────────────────────────────────────────────────────┘
                             │                         │
                             ▼ (daily, IAM role)       ▼ (alerts, outbound HTTPS)
            [AWS S3]                       [Telegram Webhook] ──► Admin
             ├─ DB Backups (pg_dump): backups/
             └─ Model Registry: s3://<bucket>/models/  (Tier 2: versioned ONNX + joblib
                artifacts pulled by EC2 for inference)

   Offline (outside AWS): author's local workstation (RTX 3050) trains models.
   Tier 1: artifacts are copied into the EC2 ./models/ Docker volume (no AWS keys needed).
   Tier 2: artifacts are published to the S3 Model Registry and pulled via the IAM role.
   Outbound from EC2 is used only for: yfinance (HTTPS), S3, CloudWatch, Telegram.
```

### 3.4 Các Quyết Định Kiến Trúc Cốt Lõi (bắt buộc bảo toàn bởi mọi cộng tác viên / trợ lý AI sau này)
1. **Cô lập cơ sở dữ liệu thông qua AWS RDS trong Private Subnet**, không dùng Postgres tự lưu trữ trong một Docker network "riêng tư". RDS không bao giờ cần kết nối Internet đi ra ngoài, do đó **không cần NAT Gateway** — đạt được phân đoạn mạng thực sự mà không tốn chi phí hay độ phức tạp của NAT.
2. **Mọi dịch vụ còn lại** (Extractor/ETL + Batch Inference, Airflow, Streamlit, AIOps Monitor) chạy dưới dạng Docker container trên **một EC2 `t3.small` duy nhất trong Public Subnet**, giao tiếp với nhau qua mạng Docker bridge nội bộ.
3. **Toàn bộ AI là mô hình ML/DL tự huấn luyện nội bộ.** Dự báo = XGBoost so với LSTM; AIOps = Isolation Forest. **Không gọi bất kỳ API AI / sinh văn bản lưu trữ bên ngoài nào**, và không có bất kỳ khóa API nào như vậy tồn tại trong dự án.
4. **Huấn luyện ngoại tuyến, phục vụ suy luận gọn nhẹ.** Việc huấn luyện diễn ra trên GPU RTX 3050 cục bộ của tác giả. Mô hình LSTM được xuất sang định dạng **`ONNX`** và thực thi qua `onnxruntime`; XGBoost và các bộ chuẩn hóa được lưu trữ qua `joblib`. **Tuyệt đối KHÔNG cài đặt PyTorch/TensorFlow trong container sản xuất trên EC2.**
5. **S3 đảm nhận vai trò kép (Tier 2):** vừa là nơi lưu trữ bản sao lưu cơ sở dữ liệu hằng ngày, vừa là **Model Registry có quản lý phiên bản** (`s3://<bucket>/models/`), chỉ được truy cập thông qua IAM Role của EC2. Ở **Tier 1**, đường ống nạp các artifact đã xuất từ Docker volume cục bộ (`./models/`), nhờ vậy EC2 không cần lưu khóa AWS tĩnh trong `.env`. Ở cả hai cấp độ, đường ống luôn sử dụng bộ artifact được ghim phiên bản cố định — không bao giờ dùng bản "mới nhất chưa kiểm chứng".
6. **Kỷ luật chống rò rỉ dữ liệu (Data Leakage) là bắt buộc:** chỉ chia tập Train/Validation/Test theo trình tự thời gian (tuyệt đối không xáo trộn ngẫu nhiên); chỉ khớp `MinMaxScaler`/`StandardScaler` trên tập huấn luyện (Train split); các chuỗi cửa sổ trượt và đặc trưng trễ chỉ được phép dùng thông tin quá khứ; cả hai mô hình được so sánh trên cùng một tập kiểm thử (Test set) giống hệt nhau.
7. **Kỷ luật bộ nhớ EC2 (2 GB RAM):** bổ sung **2–4 GB Swap RAM**, sử dụng `onnxruntime` cho suy luận, chạy Airflow với `LocalExecutor`/`SequentialExecutor` và tránh chạy đồng thời các tác vụ nặng để ngăn ngừa lỗi tràn bộ nhớ (OOM kill).
8. **AIOps ngoại tuyến:** Isolation Forest chạy 100% cục bộ trong container trên EC2. Do AWS RDS không cung cấp tệp nhật ký cục bộ `/var/log`, sức khỏe cơ sở dữ liệu được đọc từ các view chẩn đoán của PostgreSQL (`pg_stat_activity`, `pg_stat_database`). Không có chỉ số hay nhật ký nội bộ nào rời khỏi VPC ngoại trừ thông báo cảnh báo có cấu trúc gửi tới Telegram.
9. **Loại trừ hoàn toàn PySpark.** Khối lượng dữ liệu (7 mã cổ phiếu × dữ liệu OHLCV hằng ngày) không đòi hỏi xử lý phân tán; Pandas là hoàn toàn đủ.
10. **Không xử lý luồng thời gian thực (real-time streaming).** Chỉ vận hành theo lô hằng ngày (daily batch).
11. **Phương thức trích xuất chính dựa trên API** (`yfinance`). Thu thập dữ liệu web (Selenium/BeautifulSoup) chỉ là phương án dự phòng tùy chọn ở Tier 3, tuyệt đối không phải luồng chính.
12. **Chỉ sử dụng dữ liệu định lượng.** Không thu thập dữ liệu văn bản/định tính và không phân tích cảm xúc tin tức dưới bất kỳ hình thức nào.
13. **AIOps chỉ thực hiện chẩn đoán và cảnh báo** — không tự động khắc phục sự cố (no automated remediation).
14. **Cửa sổ dữ liệu lịch sử cho lượt chạy hằng ngày (Trailing lookback window):** tác vụ lô hằng ngày tuyệt đối KHÔNG tính toán chỉ báo từ duy nhất một dòng dữ liệu mới. Bước Feature Engineering và Batch Inference phải đọc trước lịch sử gần nhất từ PostgreSQL (ví dụ 60–100 ngày giao dịch gần nhất cho mỗi mã cổ phiếu), nhờ đó các chỉ báo trượt (SMA, EMA, RSI, MACD, Bollinger Bands) tính toán trọn vẹn không bị giá trị NaN ở ngày mới nhất và LSTM luôn nhận được chính xác chuỗi đầu vào 30 ngày giao dịch. Chỉ những dòng của ngày giao dịch mới được ghi lưu vào cơ sở dữ liệu.

---

## 4. Ngăn Xếp Công Nghệ Chi Tiết (Exact Technology Stack)

| Danh mục | Công cụ | Ghi chú |
|---|---|---|
| **Trích xuất — Định lượng** | Python, `yfinance` (HTTPS API) | 7 mã cổ phiếu: AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA. Nạp bù 5 năm ban đầu (~1,250 ngày giao dịch/mã) + lô hằng ngày sau giờ đóng cửa thị trường Mỹ; tham số `target_date` phục vụ nạp bù/kiểm thử. Selenium/BeautifulSoup chỉ dành làm dự phòng Tier 3. |
| **Biến đổi (Transformation)** | Pandas | Làm sạch, khử trùng lặp, chuẩn hóa kiểu dữ liệu. Loại trừ hoàn toàn PySpark. |
| **Kỹ thuật đặc trưng (Feature Engineering)** | Pandas (+ tính toán chỉ báo kỹ thuật: SMA, EMA, RSI, MACD, Bollinger Bands, tỷ suất sinh lời trễ, biến động khối lượng) | Thực thi bên trong tầng Transform; chỉ tính toán từ dữ liệu OHLCV đã làm sạch. |
| **ML — Mô hình dạng bảng** | XGBoost | Mô hình cơ sở dựa trên cây quyết định / đại diện tối ưu cho dữ liệu bảng; lưu trữ bằng `joblib`. |
| **ML — Học sâu (Huấn luyện)** | PyTorch (**chỉ trên máy trạm cục bộ**, GPU RTX 3050) | Mô hình LSTM với cửa sổ trượt (ví dụ: 30 ngày giao dịch). KHÔNG cài đặt trên EC2. |
| **ML — Phục vụ suy luận (Serving)** | `ONNX` + `onnxruntime` (EC2); `joblib` | LSTM được xuất sang ONNX; XGBoost + các bộ chuẩn hóa được nạp qua `joblib`. Suy luận lô gọn nhẹ trên CPU. |
| **ML — Tiền xử lý / Đánh giá** | scikit-learn (`MinMaxScaler`/`StandardScaler`, các thước đo đánh giá) | Bộ chuẩn hóa chỉ khớp trên tập huấn luyện. Thước đo: RMSE, MAE, MAPE, Directional Accuracy. |
| **Model Registry** | Tier 1: Docker volume cục bộ (`./models/`); Tier 2: AWS S3 (`s3://<bucket>/models/`) | Lưu trữ artifact ONNX/joblib có phiên bản + siêu dữ liệu đánh giá. Tier 1 không cần thông tin xác thực AWS; Tier 2 tái sử dụng S3 bucket cùng với bản sao lưu DB thông qua IAM Role của EC2. |
| **AI — Phát hiện bất thường AIOps** | scikit-learn `IsolationForest`, `psutil`, các view PostgreSQL (`pg_stat_activity`, `pg_stat_database`), chỉ số CloudWatch | Học không giám sát, huấn luyện trên hành vi bình thường; chạy cục bộ trong container; không có kết nối ra ngoài nào khác ngoài cảnh báo Telegram. |
| **Lưu trữ (Cơ sở dữ liệu)** | PostgreSQL — container hóa (Tier 1) → AWS RDS (Tier 2) | Lưu OHLCV + chỉ báo, dự báo XGBoost/LSTM, chỉ số đánh giá/theo dõi mô hình, dữ liệu đo lường & nhật ký bất thường AIOps. |
| **Trực quan hóa** | Streamlit + Plotly | Biểu đồ nến/giá, chỉ báo kỹ thuật, lớp phủ dự báo XGBoost vs. LSTM, theo dõi RMSE/MAE/MAPE theo thời gian, trạng thái sức khỏe AIOps. |
| **Điều phối (Orchestration)** | Cron (Tier 1) → Apache Airflow (Tier 2, `LocalExecutor`/`SequentialExecutor`) | Cron kiểm chứng logic trước; Airflow điều phối luồng ETL → suy luận → nạp dữ liệu → sao lưu. |
| **Container hóa** | Docker, Docker Compose | Extractor/ETL + Batch Inference, Airflow, Streamlit, AIOps Monitor, reverse proxy Nginx/Caddy (và Postgres ở Tier 1). |
| **Đám mây / Tính toán** | AWS EC2 `t3.small` (2 GB RAM) + 2–4 GB Swap RAM | Một máy chủ duy nhất chứa toàn bộ các container không phải DB. |
| **Đám mây / Cơ sở dữ liệu** | AWS RDS (PostgreSQL) | Đặt trong Private Subnet, không có điểm cuối công khai (no public endpoint). |
| **Đám mây / Lưu trữ** | AWS S3 | Sao lưu DB hằng ngày (`backups/`) + Model Registry có phiên bản (`models/`) — Tier 2. |
| **Bảo mật — Mạng** | AWS VPC, Security Group, tách Public/Private Subnet | Mở công khai cổng 80/443 (reverse proxy Nginx/Caddy → Streamlit `8501`); cổng 22 chỉ mở cho IP tác giả; cổng 5432 chỉ cho phép từ EC2 Security Group. Không dùng NAT Gateway. |
| **Bảo mật — Bí mật** | Tệp `.env` + `.gitignore` | Thông tin đăng nhập DB, Telegram Bot Token, cấu hình AWS. Không ghi cứng thông tin bí mật trong mã nguồn. |
| **Bảo mật — Truy cập** | IAM Role (đặc quyền tối thiểu) | EC2 → S3 đọc/ghi trên `backups/` + `models/` (Tier 2). Truy cập EC2 → RDS được kiểm soát bởi Security Group + các vai trò PostgreSQL, không dùng xác thực cơ sở dữ liệu qua IAM. |
| **Giám sát** | AWS CloudWatch (CPU EC2 mặc định + Alarms) | Tier 2; tuyến phát hiện thứ hai và nguồn dữ liệu đo lường. RAM/Disk không phải chỉ số mặc định của EC2: thu thập cục bộ qua `psutil` hoặc tùy chọn qua CloudWatch Agent. |
| **Cảnh báo** | Telegram Webhook | Cảnh báo bất thường có cấu trúc (điểm bất thường + các chỉ số vi phạm). |
| **CI/CD (tùy chọn)** | GitHub Actions | Chỉ áp dụng ở Tier 3. |
| **Quản lý mã nguồn** | Git / GitHub | `.env`, thông tin xác thực và khóa `.pem` bị loại trừ qua `.gitignore`; các tệp nhị phân mô hình lớn lưu trên S3, không đẩy lên Git. |

---

## 5. Bảo Mật & Tuân Thủ (Phòng Thủ Theo Chiều Sâu — Defense in Depth)

### 5.1 Tầng Mạng (Network Layer)
- **Phân đoạn VPC:**
  - Public Subnet → một máy chủ EC2 `t3.small` duy nhất (các container Extractor/ETL + Batch Inference, Airflow, Streamlit, AIOps Monitor).
  - Private Subnet → AWS RDS (PostgreSQL): không có điểm cuối công khai, **không có NAT Gateway** (RDS không cần kết nối Internet đi ra ngoài).
- **Security Group (danh sách cho phép nghiêm ngặt — strict allow-list):**
  - Inbound **80/443** — mở ra Internet, được tiếp nhận/định tuyến bởi một container reverse proxy gọn nhẹ (**Nginx** hoặc **Caddy**) tới cổng nội bộ `8501` của Streamlit; bản thân cổng `8501` không bao giờ mở công khai.
  - Inbound **22 (SSH)** — chỉ giới hạn cho địa chỉ IP đã biết của tác giả.
  - Inbound **5432** — chỉ giới hạn từ Security Group của máy chủ EC2; tuyệt đối không mở `0.0.0.0/0`.
  - Outbound HTTPS từ EC2 — chỉ cần thiết cho `yfinance`, S3, CloudWatch và Telegram; không có đường đi vào (inbound path) nào bị mở ra từ đây.
- **Mạng nội bộ Docker:** các container giao tiếp qua mạng bridge nội bộ; các cổng cơ sở dữ liệu không được ánh xạ ra máy chủ vật lý nếu có thể tránh.

### 5.2 Định Danh & Truy Cập (Identity & Access)
- **IAM Role theo nguyên tắc đặc quyền tối thiểu:**
  - Role gắn cho máy chủ EC2 (**áp dụng ở Tier 2**, cùng lúc với S3 Model Registry): **chỉ đọc/ghi trên đúng S3 bucket được chỉ định**, bao gồm bản sao lưu DB (`backups/`) và Model Registry (`models/`); giới hạn chính sách (policy) vào đúng các tiền tố này. Ở Tier 1, mô hình được đọc từ volume cục bộ `./models/` và không lưu khóa AWS trong `.env`.
  - **Kiểm soát truy cập EC2 → RDS ở tầng mạng kết hợp tầng cơ sở dữ liệu, không dùng xác thực DB qua IAM:** tính cô lập của RDS được thực thi bởi Security Group (cổng 5432 chỉ mở từ EC2 SG) kết hợp với **các vai trò PostgreSQL đặc quyền tối thiểu** lưu thông tin đăng nhập trong `.env`: một vai trò đọc-ghi cho ETL / Batch Inference / AIOps, và một **vai trò chỉ đọc (read-only) cho Streamlit**. IAM Role của EC2 được giới hạn bổ sung chỉ có quyền đọc CloudWatch phục vụ AIOps.
  - Máy trạm huấn luyện mô hình sử dụng một thông tin xác thực tách biệt, tối thiểu, chỉ được phép ghi artifact vào tiền tố `models/`.
  - Không sử dụng khóa AWS root hoặc admin dài hạn bên trong bất kỳ container hay kịch bản nào.

### 5.3 Phòng Chống Rò Rỉ Dữ Liệu (Data Leakage Prevention)
- **Quản lý bí mật:** thông tin đăng nhập DB, Telegram Bot Token và cấu hình AWS được lưu trong tệp `.env`. Không có bất kỳ khóa nhà cung cấp AI bên thứ ba nào tồn tại trong dự án này.
- **Thực thi `.gitignore`:** `.env`, `*.pem` và mọi tệp chứa thông tin xác thực đều bị loại trừ khỏi hệ thống quản lý phiên bản.
- **Bắt buộc HTTPS:** toàn bộ lưu lượng ra ngoài (`yfinance`, S3, Telegram, truy cập dashboard) đều sử dụng HTTPS/TLS.
- **Suy luận ML ngoại tuyến 100% cục bộ:** XGBoost, LSTM (`ONNX`) và Isolation Forest đều thực thi bên trong các container trên EC2. Không có bất kỳ đặc trưng thị trường, kết quả dự báo, chỉ số DB hay nhật ký nào được gửi tới bất kỳ nhà cung cấp AI bên ngoài nào.
- **Biên giới dữ liệu AIOps:** dữ liệu đo lường (`psutil`, CloudWatch, các view chẩn đoán PostgreSQL) nằm hoàn toàn bên trong VPC; luồng truyền ra ngoài duy nhất là thông báo cảnh báo có cấu trúc gửi tới Telegram Webhook.
- **Vệ sinh tính toàn vẹn mô hình:** chỉ nạp artifact từ kho lưu trữ mô hình chính thức của dự án (volume cục bộ `./models/` ở Tier 1, S3 Model Registry ở Tier 2); ở Tier 2 chính sách IAM giới hạn quyền truy cập vào tiền tố `models/`.
- **Phòng chống rò rỉ thống kê (ML Data Leakage):** phân chia dữ liệu theo trình tự thời gian và chỉ khớp bộ chuẩn hóa trên tập huấn luyện (xem mục 3.4 #6).

### 5.4 Sao Lưu & Phục Hồi (Backup & Recovery)
- **Sao lưu cơ sở dữ liệu tự động hằng ngày:** `pg_dump` (hoặc snapshot tự động của RDS) → AWS S3. Phạm vi bao gồm dữ liệu OHLCV, chỉ báo, dự báo, chỉ số đánh giá và dữ liệu đo lường/nhật ký bất thường AIOps.
- **Độ bền vững của Model Registry (Tier 2):** các artifact `ONNX`/`joblib` được đánh phiên bản trên S3 cho phép quay lui (rollback) về một phiên bản mô hình trước đó (ở Tier 1, các phiên bản cũ được giữ trong `./models/<version>/` và trên máy trạm của tác giả).
- **Mục tiêu phục hồi:** khôi phục cơ sở dữ liệu về trạng thái ngày gần nhất khi xảy ra mất dữ liệu, hỏng dữ liệu hoặc sự cố dạng mã độc tống tiền, đồng thời triển khai lại một phiên bản mô hình tốt đã được kiểm chứng.

### 5.5 Ứng Phó Sự Cố (Hỗ Trợ Bởi AIOps, Ở Mức Tài Liệu Hóa, Không Mô Phỏng Tấn Công Trực Tiếp)
- **Giám sát:** `psutil` (CPU, RAM, Disk của máy chủ/container), CloudWatch (CPU EC2 mặc định; RAM/Disk chỉ có nếu cài đặt CloudWatch Agent tùy chọn) và các view chẩn đoán của PostgreSQL được lấy mẫu liên tục.
- **Phát hiện & ghi nhật ký:** Isolation Forest chấm điểm từng vector đo lường. **Mọi bản ghi — dù bình thường hay bất thường — đều được ghi vào PostgreSQL trước tiên** (gồm các đặc trưng + `anomaly_score` + cờ `is_anomaly`), nhờ đó bảng điều khiển Streamlit có thể hiển thị đầy đủ lịch sử bất thường AIOps. Chỉ sau khi đã ghi nhật ký, nếu điểm số vượt ngưỡng (`is_anomaly = true`) — hoặc khi CloudWatch Alarm kích hoạt — hệ thống mới gửi cảnh báo qua Telegram.
- **Cảnh báo:** kịch bản AIOps gửi một thông điệp có cấu trúc qua Telegram Webhook chứa điểm bất thường (`anomaly_score`) cùng các chỉ số CPU/RAM/DB vi phạm (ví dụ: số kết nối đang hoạt động, truy vấn chạy lâu, khóa bảng — locks).
- **Giới hạn phạm vi:** chỉ chẩn đoán và cảnh báo — **không tự động khắc phục**.
- **Runbook (tài liệu bàn giao bằng văn bản, không phải diễn tập thực chiến):**
  1. Tiếp nhận và phân loại cảnh báo trên Telegram.
  2. Kiểm tra các chỉ số vi phạm (tải máy chủ, áp lực bộ nhớ/swap, phiên làm việc/khóa trên DB) và quyết định hướng xử lý.
  3. Nếu nghi ngờ bị xâm nhập, cô lập máy chủ EC2 bằng cách chỉnh sửa Security Group để chặn toàn bộ lưu lượng đi vào (inbound).
  4. Xoay vòng (rotate) toàn bộ thông tin xác thực nghi ngờ bị lộ (giá trị `.env`, khóa IAM, Telegram Bot Token).
  5. Phục hồi cơ sở dữ liệu từ bản sao lưu S3 gần nhất và triển khai lại phiên bản mô hình tốt đã biết (từ `./models/` ở Tier 1 hoặc từ S3 Model Registry ở Tier 2) nếu cần thiết.
- **Ràng buộc tường minh:** ứng phó sự cố được chứng minh thông qua tài liệu hóa, cảnh báo tự động và phát hiện bất thường không giám sát. **Không thực hiện mô phỏng tấn công trực tiếp (ví dụ: thử nghiệm DDoS thật)** — nội dung này chủ động được loại khỏi phạm vi để phù hợp với quỹ thời gian khóa luận.

---

## 6. Lộ Trình Thực Thi Phân Cấp (Tiered Execution Roadmap)

### 🟢 Tier 1 — MVP Cốt Lõi (bắt buộc hoàn thiện đầy đủ; là sản phẩm tối thiểu để bảo vệ)
1. Trích xuất dữ liệu OHLCV cho 7 mã cổ phiếu cố định qua `yfinance` (nạp bù 5 năm + lô hằng ngày với tham số `target_date`) — dùng API, không dùng scraping.
2. Biến đổi dữ liệu bằng Pandas (xử lý giá trị rỗng, chuẩn hóa kiểu dữ liệu, khử trùng lặp).
3. Thực hiện Feature Engineering (SMA, EMA, RSI, MACD, Bollinger Bands, tỷ suất sinh lời trễ, biến động khối lượng).
4. Huấn luyện ngoại tuyến trên GPU cục bộ và so sánh **XGBoost so với LSTM** với cách chia theo trình tự thời gian và bộ chuẩn hóa chỉ khớp trên tập huấn luyện; báo cáo các chỉ số RMSE, MAE, MAPE và Directional Accuracy.
5. Xuất LSTM sang `ONNX` và lưu XGBoost + bộ chuẩn hóa qua `joblib`; lưu các artifact đã đánh phiên bản vào thư mục cục bộ `./models/`, gắn dưới dạng Docker volume vào container suy luận (EC2 không cần lưu khóa AWS tĩnh trong `.env`).
6. Triển khai Batch Inference hằng ngày gọn nhẹ (`onnxruntime` + `joblib`) và ghi kết quả dự báo cùng bảng theo dõi sai số thực tế so với dự báo vào PostgreSQL.
7. Xây dựng bảng điều khiển Streamlit + Plotly đọc trực tiếp từ PostgreSQL (biểu đồ nến, chỉ báo, lớp phủ dự báo, theo dõi sai số).
8. Lập lịch chạy tự động hằng ngày bằng cron.
9. Docker hóa mọi thành phần; điều phối cục bộ bằng Docker Compose (PostgreSQL chạy trong container).
10. Triển khai toàn bộ hệ thống lên một máy chủ AWS EC2 `t3.small` kèm 2–4 GB Swap RAM.
11. Cấu hình Security Group: chỉ mở công khai cổng 80/443 (cổng 22 cho IP tác giả; cơ sở dữ liệu không bao giờ mở công khai).
12. Áp dụng quản lý bí mật qua `.env` + `.gitignore` ngay từ đầu dự án.

### 🟡 Tier 2 — Nâng Cấp (chỉ thực hiện sau khi Tier 1 đã chạy ổn định)
1. Thay thế cron bằng Apache Airflow (`LocalExecutor`/`SequentialExecutor`) để điều phối luồng ETL → suy luận → nạp dữ liệu → sao lưu.
2. Di trú PostgreSQL từ container sang AWS RDS đặt trong Private Subnet (không cần NAT Gateway).
3. Tự động hóa sao lưu `pg_dump` hằng ngày lên S3 (`backups/`).
4. Phát hành và tải các artifact mô hình có quản lý phiên bản thông qua **AWS S3 Model Registry** (`models/`), thay thế cho volume cục bộ `./models/`.
5. Cấu hình cảnh báo AWS CloudWatch cho các ngưỡng CPU của EC2 (RAM/Disk qua `psutil` hoặc CloudWatch Agent tùy chọn).
6. Xây dựng bộ giám sát AIOps: thu thập dữ liệu đo lường từ `psutil` + CloudWatch + `pg_stat_activity`/`pg_stat_database`, huấn luyện Isolation Forest trên hành vi bình thường và chấm điểm liên tục.
7. Kết nối cảnh báo bất thường (điểm số + các chỉ số vi phạm) tới Telegram Webhook; hoàn thiện văn bản Runbook.
8. Hiển thị trạng thái sức khỏe hệ thống AIOps và toàn bộ lịch sử bất thường trên bảng điều khiển Streamlit.
9. Áp dụng **IAM Role đặc quyền tối thiểu** cho EC2 (chỉ đọc/ghi S3 trên `backups/` + `models/`), gắn liền với S3 Model Registry. Quyền truy cập RDS được kiểm soát bởi Security Group + các vai trò PostgreSQL đặc quyền tối thiểu.

### 🔵 Tier 3 — Mục Tiêu Mở Rộng (chỉ làm khi Tier 1 + Tier 2 hoàn thành vượt tiến độ)
1. Thiết lập CI/CD với GitHub Actions để tự động build image và triển khai lại.
2. Bổ sung Selenium/BeautifulSoup làm nguồn trích xuất dự phòng/thứ cấp tùy chọn (không bao giờ là luồng chính).
3. Triển khai Grafana làm bảng điều khiển phụ chuyên biệt cho các chỉ số hạ tầng.
4. Tinh chỉnh siêu tham số bổ sung hoặc báo cáo đánh giá nâng cao (ví dụ: kiểm định trượt — walk-forward validation).

---

## 7. 📌 Bảng Tóm Tắt Ngữ Cảnh Cho Trợ Lý AI (AI Context-Parsing Summary)

| Khi được hỏi về... | Câu trả lời là... |
|---|---|
| Có phải huấn luyện mô hình ML/AI tùy chỉnh không? | **Có — bắt buộc.** Mọi thành phần AI đều phải là mô hình ML/DL tự huấn luyện: XGBoost và LSTM cho dự báo, Isolation Forest cho AIOps. |
| Có được phép gọi API AI / sinh văn bản lưu trữ bên ngoài không? | **Không. Nghiêm cấm tuyệt đối** — đối với phân tích thị trường, AIOps hay bất kỳ mục đích nào khác. Không có khóa API nào như vậy tồn tại trong dự án. Không bao giờ đề xuất hoặc sinh mã thực hiện việc này. |
| Những mô hình nào được sử dụng? | Dự báo: **XGBoost** (mô hình cơ sở dạng bảng) so với **LSTM** (PyTorch, cửa sổ trượt 30 ngày). AIOps: **Isolation Forest** (scikit-learn). |
| Việc huấn luyện được thực hiện ở đâu? | Ngoại tuyến trên máy trạm cục bộ của tác giả (GPU RTX 3050). **Không bao giờ huấn luyện trên EC2.** |
| Các mô hình được phục vụ suy luận trên môi trường sản xuất như thế nào? | LSTM qua **`ONNX` + `onnxruntime`**; XGBoost và bộ chuẩn hóa qua **`joblib`**. KHÔNG cài đặt PyTorch/TensorFlow trong container EC2. |
| Các artifact mô hình được lưu trữ ở đâu? | Tier 1: Docker volume cục bộ `./models/` (không cần khóa AWS trên EC2). Tier 2: AWS S3 Model Registry (`s3://<bucket>/models/`, có quản lý phiên bản), truy cập qua IAM Role của EC2; cùng bucket đó cũng lưu các bản sao lưu DB hằng ngày. |
| Nguồn dữ liệu nào được sử dụng? | `yfinance` (HTTPS API) cho 7 mã cổ phiếu Mỹ: AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA. Chỉ dữ liệu OHLCV định lượng. |
| Có bao gồm dữ liệu văn bản/định tính hay phân tích cảm xúc không? | Không. Dự án chỉ xử lý dữ liệu định lượng. |
| Mô hình nạp dữ liệu (ingestion pattern) là gì? | Nạp bù lịch sử 5 năm ban đầu (~1,250 ngày giao dịch/mã) + lô hằng ngày tự động sau khi thị trường Mỹ đóng cửa, hỗ trợ tham số `target_date` để nạp bù/kiểm thử. |
| Phương thức trích xuất chính là gì? | Dựa trên API (`yfinance`). Scraping (Selenium/BeautifulSoup) chỉ là phương án dự phòng tùy chọn ở Tier 3. |
| Những đặc trưng nào được tạo ra (Feature Engineering)? | SMA, EMA, RSI, MACD, Bollinger Bands, tỷ suất sinh lời trễ, biến động khối lượng — thực hiện bằng Pandas trong tầng Transform. |
| Làm thế nào để ngăn chặn rò rỉ dữ liệu (Data Leakage)? | Chỉ chia Train/Validation/Test theo trình tự thời gian (không xáo trộn); chỉ khớp bộ chuẩn hóa trên tập huấn luyện; các đặc trưng/cửa sổ chỉ dùng dữ liệu quá khứ. |
| Các mô hình được so sánh như thế nào? | Trên cùng tập dữ liệu và tập kiểm thử; dùng RMSE, MAE, MAPE và Directional Accuracy. |
| Tính năng AIOps hoạt động như thế nào? | Mô hình Isolation Forest không giám sát chấm điểm dữ liệu đo lường nội bộ (`psutil`, CloudWatch, `pg_stat_activity`/`pg_stat_database`), ghi mọi bản ghi vào PostgreSQL trước, và khi có bất thường sẽ gửi cảnh báo có cấu trúc qua Telegram (điểm bất thường + các chỉ số vi phạm). |
| Có dữ liệu AIOps nào rời khỏi VPC không? | Không. Suy luận diễn ra 100% cục bộ trong container EC2; thông điệp đi ra ngoài duy nhất là cảnh báo Telegram. |
| AIOps có tự động khắc phục sự cố không? | Không. Chỉ chẩn đoán và cảnh báo; việc khắc phục tuân theo Runbook đã lập tài liệu, do quản trị viên thực hiện. |
| Có nên sử dụng PySpark không? | Không. Pandas là đủ ở quy mô dữ liệu này. |
| Có bao gồm xử lý luồng thời gian thực (streaming) không? | Không. Chỉ chạy lô hằng ngày (daily batch). |
| Cơ sở dữ liệu có nên chạy container dài hạn không? | Chỉ ở Tier 1. Tier 2 di trú lên AWS RDS trong Private Subnet. |
| Có cần thêm NAT Gateway không? | Không. Chỉ có RDS (không cần kết nối ra ngoài) nằm trong Private Subnet. |
| Các ràng buộc trên EC2 là gì? | `t3.small` (2 GB RAM): thêm 2–4 GB Swap RAM, dùng `onnxruntime`, chạy Airflow với `LocalExecutor`/`SequentialExecutor`. |
| Những gì được đưa vào tệp `.env`? | Thông tin đăng nhập DB, Telegram Bot Token, cấu hình AWS. Không có gì khác; không có khóa nhà cung cấp AI. |
| Công cụ bảng điều khiển (dashboard) chính là gì? | Streamlit + Plotly. Grafana là bảng điều khiển phụ chỉ dành cho hạ tầng và thuộc Tier 3. |
| Mô phỏng tấn công trực tiếp có nằm trong kế hoạch bảo mật không? | Không. Ứng phó sự cố chỉ gồm tài liệu hóa + cảnh báo tự động + Runbook. |
