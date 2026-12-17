# StoreSense Edge Prototype

可部署到 Jetson 的單路攝影機人流計數原型與本機營運看板。此程式包含即時進出線計數、逐小時聚合、隱私安全的本機儲存，以及離線影片評測工具。**目前是可執行的軟體原型，不代表已在 Jetson 或真實門市完成驗收。**

## 已實作

- OpenCV 擷取一個本機攝影機、RTSP 或 GStreamer 來源；YOLO/Ultralytics person 類別在裝置端推論，也可載入相容的 TensorRT `.engine`。
- 短生命週期的質心配對只在 RAM 維持內部追蹤狀態，用虛擬線方向產生進店/出店事件；追蹤 ID 不對外提供、不落地。
- 本機看板顯示累計進出、店內估算、FPS、近 300 次推論延遲的 P50/P95，以及逐小時進出柱圖。
- SQLite 僅保存逐小時進出總數、處理影格量和延遲加總/樣本數；沒有影格、影像、臉部特徵或個人軌跡欄位。
- Benchmark 可用人工標註影片量測偵測 Precision/Recall/F1（IoU=0.5）、人數 MAE、逐影格 exact-count rate、人工進出總數對照的方向性計數 MAE，以及 P50/P95 推論延遲和整體 FPS。

## 隱私邊界

服務只接收攝影機來源並在本機程序記憶體處理影格。程式不把原始影格寫入檔案、資料庫或 HTTP 回應，也沒有影像串流端點。正式服務的 API 只回傳彙總數字。Benchmark 會把每個受測影格的偵測框座標寫入本機 `predictions.json` 供開發驗證；它不複製或輸出原始影像。這些框座標仍應視為本機測試資料，不要上傳或放進公開 repo。

這是軟體設計聲明，不等同於整機資安/法遵稽核；實際裝置還要限制 OS 權限、網路曝露、日誌、備份與實體存取。

## 快速啟動

```bash
cd storesense_edge
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python server.py --model /path/to/local-model.engine --source 0 --device 0 --line-deadband 0.02
```

瀏覽 `http://127.0.0.1:8080`。預設只綁定 `127.0.0.1`；只有在受控的可信區網內，才考慮加 `--host 0.0.0.0`，且仍應加上防火牆與存取控制。不要把未授權的 HTTP 看板直接暴露到公網。

`--source` 支援攝影機索引（預設 `0`）、裝置路徑（如 `/dev/video0`）、RTSP URI 或 OpenCV GStreamer pipeline 字串。若 RTSP URI 含密碼，命令列參數可能出現在本機程序列表；正式部署宜透過受控服務設定或秘密管理注入來源，不要把憑證寫進 repo。使用自訂 GStreamer pipeline 時，確認 JetPack 內 OpenCV/GStreamer 有對應硬體解碼支援。

`--line-axis x` 是垂直線，左到右算進店；`--line-axis y` 是水平線，上到下算進店。`--line-ratio 0.5` 把線放在畫面中心，調整比例可把計數線移到入口。現場需先校正相機視角、計數線和方向。

計數線預設有畫面尺度 2% 的遲滯帶（線兩側各 1%）；追蹤中心點須離開遲滯帶才更新所在側，減少偵測框在邊界附近抖動時重複觸發進出事件。可用 benchmark 的 `--deadband-sweep` 比較候選值，再把通過多段代表性片段驗證的值傳入服務 `--line-deadband`；候選值必須在 0（含）至 0.5（不含）之間。

## Jetson 安裝備註

`requirements.txt` 是一般 Python/開發機的依賴範例。Jetson 上請以正在使用的 JetPack/L4T 版本為準：優先使用 JetPack 隨附且有 GStreamer/Tegra 支援的 OpenCV，不要直接以 PyPI `opencv-python` 覆蓋系統 OpenCV；PyTorch、Ultralytics、TensorRT 也必須符合 JetPack 的相容版本。先在目標 Jetson 驗證模型可載入與 camera backend，再做長時間測試。

原型一次處理一個 camera source，不是已驗證的 2–4 路 DeepStream 多路產品。現行追蹤是輕量質心配對，不是 ByteTrack；遇到遮擋、交會或低畫質時可能 ID switch 或重複計數，應以試點數據決定是否換成 ByteTrack/DeepStream 和多路管線。

## 如何量準確率與延遲

### 1. 建立本機標註

以 `ground-truth.example.json` 為格式範本，使用與測試影片相同的 frame index 和原始影像像素座標標註 person boxes。可以只標部分影格；評測只計算標註過的影格。另以人工完整核對整段影片的穿線事件，將總數填入 `expected_counts`。真實影片與標註請保存在本機，不要提交到 repo。

```json
{
  "frames": [
    {"frame": 0, "boxes": [[260, 80, 320, 460]]},
    {"frame": 25, "boxes": [[280, 82, 340, 462]]}
  ],
  "expected_counts": {"in": 1, "out": 0}
}
```

上例只是結構示意，假設影像寬 600 px 且使用中心垂直線；座標和人流總數必須換成測試影片的人工標註。

### 2. 在目標裝置執行同一模型與影片

```bash
python benchmark.py \
  --video /local/path/store-test.mp4 \
  --model /local/path/person.engine \
  --ground-truth /local/path/ground-truth.json \
  --device 0 \
  --line-axis x --line-ratio 0.5 \
  --line-deadband 0.02 \
  --deadband-sweep 0,0.01,0.02,0.03,0.05 \
  --output-dir /local/path/storesense-run
```

`--deadband-sweep` 會把**同一次模型推論的偵測框**重播給各個候選遲滯值，避免每個值重新推論造成額外時間；候選重播在 FPS 計時結束後執行，不會因候選數量改變 benchmark 的影片 FPS。`--line-deadband` 指定主要 `directional_counts_predicted` 欄位使用的值，並會自動納入掃描。省略 `--deadband-sweep` 時仍會以單一值產生報告。候選值是畫面寬/高的比例，例如 `0.02` 代表線兩側各約 1% 的遲滯帶。

輸出：

- `report.json`：Precision/Recall/F1、每標註影格人數 MAE、exact-count rate、人工 in/out 對照的方向性 count MAE，以及推論延遲 P50/P95/平均/最大值和整段 FPS。
- `report.json` 的 `deadband_sweep`：各候選值的預測進/出總數；有提供 `expected_counts` 時也會逐候選附上方向性誤差。應以多段不同人流/遮擋條件的代表性片段比較，而不是只挑單段誤差最低者。
- `predictions.json`：逐影格偵測框座標，僅供本機開發評測使用。完成驗證後請依組織資料保留政策保管或刪除。

P50/P95 量的是 `model.predict()` 單影格呼叫加偵測框同步搬回 CPU 的 wall-clock 時間，可包含模型前處理、推論、後處理和同步成本。FPS 是從影片讀取至推論完成的整段處理率，不是 sensor-to-dashboard 的端到端顯示延遲。Jetson 型號、JetPack、解析度、模型/精度、功耗模式、溫度、併發路數都會改變結果。請在目標設備上記錄設定；本 repo 不預填任何虛構的準確率或延遲成績。

## 測試

核心計數/準確率邏輯不依賴 OpenCV 或模型套件；`test_privacy.py` 另用 Flask 測試 client 驗證 stats API 只回彙總資料、沒有影像路由，並檢查 SQLite 欄位。看板格式回歸測試使用 Node.js 內建 test runner，無需額外 npm 套件：

```bash
cd storesense_edge
python -m unittest discover -s tests -v
node --test tests/test_dashboard.js
```

## 未完成的產品化工作

真實 Jetson 設備與攝影機驗證、多鏡頭同步、ByteTrack/DeepStream 整合、入口線配置 UI、遮擋/低光場景標註集、MQTT 只上傳統計值的雲端接收端、登入與裝置管理，以及試點期長時間穩定度測試。這些尚未實作或驗收，不應對外宣稱已達成原提案的 FPS、誤差或連續運轉目標。
