# Model Evaluation Summary (`v1` — Test Split)

| Ticker | Model | RMSE ($) | MAE ($) | MAPE (%) | Directional Accuracy (%) | Test Samples |
|---|---|---:|---:|---:|---:|---:|
| AAPL | xgboost | 5.0975 | 3.7802 | 1.2121 | 51.91 | 183 |
| AAPL | lstm | 5.1374 | 3.7934 | 1.2169 | 50.27 | 183 |
| MSFT | xgboost | 9.9211 | 7.2234 | 1.6038 | 51.37 | 183 |
| MSFT | lstm | 10.3610 | 7.5114 | 1.6724 | 54.64 | 183 |
| NVDA | xgboost | 6.3791 | 4.5970 | 2.4031 | 47.54 | 183 |
| NVDA | lstm | 6.8702 | 5.0279 | 2.6769 | 45.36 | 183 |
| GOOGL | xgboost | 7.9499 | 5.5379 | 1.6654 | 49.73 | 183 |
| GOOGL | lstm | 8.3492 | 5.8461 | 1.7523 | 49.18 | 183 |
| AMZN | xgboost | 5.7409 | 4.1817 | 1.6596 | 46.99 | 183 |
| AMZN | lstm | 5.8644 | 4.2366 | 1.6780 | 55.19 | 183 |
| META | xgboost | 18.2587 | 13.0945 | 2.0907 | 50.27 | 183 |
| META | lstm | 18.3420 | 13.2582 | 2.1142 | 51.37 | 183 |
| TSLA | xgboost | 12.5729 | 9.1751 | 2.4348 | 52.46 | 183 |
| TSLA | lstm | 13.1582 | 9.8584 | 2.6217 | 49.73 | 183 |

## Overall 7-Ticker Average

| Ticker | Model | Avg RMSE ($) | Avg MAE ($) | Avg MAPE (%) | Avg Directional Accuracy (%) |
|---|---|---:|---:|---:|---:|
| AVERAGE | lstm | 9.7261 | 7.0760 | 1.9618 | 50.82 |
| AVERAGE | xgboost | 9.4172 | 6.7985 | 1.8671 | 50.04 |
