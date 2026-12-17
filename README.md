# StoreSense — Jetson 邊緣 AI 門市客流分析

以 **NVIDIA Jetson** 為目標平台的隱私優先門市客流分析原型。專案從產品企劃延伸到可執行的單路攝影機邊緣服務、本機營運看板，以及人工標註的準確率/計數/延遲量測工具。

**[開啟 StoreSense 看板展示](https://jjfishjj.github.io/jetson-edge-ai-proposal/demo/)** — 這是 GitHub Pages 上的互動示意，客流數字為合成資料；準確率與 Jetson 延遲在真實硬體和標註集完成驗收前明確顯示「尚未測量」。

## 專案內容

| 文件 / 原型 | 說明 |
|---|---|
| [看板展示頁](demo/index.html) | 響應式客流看板示意；數字清楚標示為模擬，未把示範當成實測。 |
| [邊緣原型與操作說明](storesense_edge/README.md) | OpenCV 攝影機輸入、YOLO/TensorRT person 推論、RAM 內匿名質心追蹤、進出線計數、本機 dashboard 與 SQLite 聚合。 |
| [量測工具原始碼](https://github.com/jjfishjj/jetson-edge-ai-proposal/blob/main/storesense_edge/benchmark.py) | 以人工標註影片計算 Precision/Recall/F1、計數 MAE、exact-count rate、方向性進出 MAE、推論 P50/P95 和整段 FPS；可在一次推論後比較多個遲滯候選值。 |
| [產品提案](docs/01-product-proposal.md) | 市場定位、目標客群、隱私設計與商業模式。 |
| [技術架構](docs/02-technical-architecture.md) | Jetson 選型、產品目標架構與原型實作界線。 |
| [原型計畫](docs/03-prototype-plan.md) | Phase 0–2 驗證假設、退出條件及當前原型狀態。 |

## 隱私處理

原始影格在攝影機端點之後只於裝置程序記憶體中推論：服務不寫入、不傳輸、不透過看板提供影像；RAM 內追蹤狀態只服務於跨線人流統計，離開程序即清除。持久化資料庫只存逐小時進出數、處理影格量與延遲彙總。無人臉辨識、生物特徵、個人 ID 或 re-identification。

離線 benchmark 的開發輸出會在**本機**留下逐影格偵測框座標供測試；不輸出影像，但座標仍是受測資料，請勿上傳或提交到公開 repo。

## 量測原則

- 偵測品質：人工框選標註集上的 Precision、Recall、F1（IoU 0.5）。
- 計數品質：有標註影格的人數 MAE、逐影格 exact-count rate；可另以整段人工進/出統計驗證方向性計數 MAE。
- 效能：`model.predict()` 加偵測框同步取回的每影格延遲 P50/P95；整段影片處理 FPS。
- 本 repo 不聲稱已達成原規劃中的 90% 計數準確率、Jetson 15 FPS/路或 7 日連續運作。它們需要在目標 Jetson、目標相機和具代表性的人工標註資料上實測。

## 快速測試核心邏輯

```bash
cd storesense_edge
python -m unittest discover -s tests -v
```

完整 Jetson/桌面安裝與 benchmark 指令請見 [storesense_edge/README.md](storesense_edge/README.md)。

## 產品方向與實作界線

目標產品使用 Jetson、DeepStream/TensorRT 與可擴充的多鏡頭分析架構。當前可執行原型是單路 OpenCV/YOLO 流程，使用 RAM 內質心追蹤，尚非 ByteTrack/DeepStream 多路量產管線；Jetson 相容性、相機校正、遮擋場景和長時間穩定度仍待實機驗證。

*Author: Jerome Kuo — AI PM, NVIDIA DLI certified (透過 Jetson Nano 開發人工智慧應用).*
