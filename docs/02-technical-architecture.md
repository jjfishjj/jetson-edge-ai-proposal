# 02 — 技術架構與硬體選型

## 系統架構

```mermaid
flowchart LR
    subgraph 店內 Edge
        CAM[2-4 路 RTSP 攝影機] --> DS[DeepStream Pipeline]
        DS --> DET["行人偵測(YOLO, TensorRT engine)"]
        DET --> TRK[ByteTrack 多目標追蹤]
        TRK --> AGG["統計聚合(計數/熱區/停留)"]
    end
    AGG -->|"MQTT, 僅統計值"| CLOUD[雲端 Ingest]
    CLOUD --> DB[(時序資料庫)]
    DB --> DASH[Dashboard：漏斗/熱區/留存]
```

關鍵：影像處理全部在裝置內完成，網路上只有 JSON 統計訊息（每分鐘 < 10KB）。

## Jetson 選型對比

| | Orin Nano 8GB | Orin NX 16GB | 備註 |
|---|---|---|---|
| AI 算力 | ~40 TOPS | ~100 TOPS | |
| 同時視訊路數（1080p 偵測+追蹤） | 2–4 路 | 6–8 路 | DeepStream 實測依模型大小 |
| 模組價位帶 | 低 | 中 | 單店 vs 大店分級出貨 |
| 功耗 | 7–15W | 10–25W | 全天運轉電費可忽略 |

**決策：Orin Nano 8GB 起步。** 目標客群（中小門市）多為 2–3 路攝影機；NX 留給旗艦店 SKU。供應鏈觀點：Jetson 模組生命週期承諾長（工控等級），比消費級 GPU 適合硬體產品。

## 推論 Pipeline 設計

1. **偵測**：YOLO 系列行人偵測，TensorRT FP16 engine（INT8 校準為 Phase 2 優化項）
2. **追蹤**：ByteTrack — CPU 輕量、對遮擋穩健，適合門市俯視角
3. **業務邏輯**：虛擬線（進出計數）、多邊形區域（熱區停留）、軌跡分段（動線漏斗）
4. **匿名回訪**：外觀特徵向量 hash、僅存 24h、不可逆 — 支撐「當日回訪」指標而不建立個體檔案

## BOM 估算（單店，量產 100 台級）

| 項目 | 佔比估 |
|------|--------|
| Jetson Orin Nano 模組 + 載板 | ~55% |
| 外殼/散熱/電源 | ~15% |
| 認證（NCC/CE）攤提 | ~10% |
| 組裝測試 | ~10% |
| 緩衝 | ~10% |

採購背景備註：Jetson 模組走工控代理通路，交期波動大於消費品 — 提前鎖定季度 forecast 是營運重點（供應鏈經驗直接適用）。

## 為什麼不用雲端 GPU / 不用樹莓派

- 雲端：4 路 1080p 上行頻寬 + 隱私問題直接否決
- 樹莓派 + NPU 棒：算力勉強跑 1 路小模型，無 DeepStream 生態，多路擴展即死路
- Jetson 的真正價值：**TensorRT + DeepStream 的軟體棧**讓多路視訊分析工程成本可控，不是裸算力

## 可執行原型：實作與目標架構的界線

repo 內的 `storesense_edge/` 提供單路 OpenCV 相機/RTSP/GStreamer 輸入、YOLO person 推論、RAM 內質心配對追蹤、進出線計數與本機 HTTP 看板。原型可載入相容的 TensorRT `.engine`；看板預設只綁定 `127.0.0.1`，不提供影像串流。現階段沒有 MQTT 雲端上傳，多路 DeepStream/ByteTrack 也尚未接入；目標架構圖呈現的是後續產品方向，不能視為已完成的系統。

### 隱私資料流

攝影機影格 → 裝置 RAM 推論/短生命週期追蹤 → 進/出事件彙總 → SQLite 逐小時統計/延遲。原始影格不被寫檔、編碼或回傳；追蹤 ID 只在程序記憶體中。資料庫 schema 不含影格、臉部特徵或個人軌跡欄位。離線 benchmark 為本機開發工具，會另存逐影格偵測框座標供驗證，該檔案不應上傳。

### 可驗收的測量

- **偵測**：人工框選影格上的 Precision/Recall/F1，IoU 門檻 0.5；可標註抽樣影格，未標註影格不納入分數。
- **人流計數**：逐標註影格的人數 MAE/exact-count rate；人工核對整段影片進店/出店總數後，計算兩方向的 count MAE 與 exact match。
- **效能**：記錄 `model.predict()` 加偵測框同步取回的 P50/P95/平均 wall-clock 延遲，以及整段影片從讀取至推論完成的 FPS。這不是 camera-to-dashboard 的端到端延遲。

目前工作環境沒有 Jetson、攝影機或人工標註門市資料，所以 repo 只提供工具與可測試的核心邏輯，沒有宣稱任何實機準確率、FPS、功耗或長時間穩定性結果。Jetson 上需配合 JetPack 相容的 PyTorch/TensorRT/OpenCV，且應在相同模型、解析度、功耗模式與相機視角下記錄測量條件。
