# PoC2：Patch-Level 異常檢測 + C++ ONNX 部署

高反射/鏡面表面的 **Patch-Level 異常檢測** MVP，延伸自 `DINOv3_Monitoring` 的 Memory Bank 思路，目標是產線可落地的輕量化 C++ 部署版本。

**主線**：DINOv3-vits16 + Normal Memory Bank + Patch anomaly map  
**對照**：EfficientNet-B0（Phase 1D，速度 baseline）  
**部署**：ONNX Runtime C++（Phase 2）

---

## 開發進度總覽

| 階段 | 狀態 | 說明 |
|------|------|------|
| **Phase 0** | ✅ 完成 | 專案初始化、算法契約鎖定、驗收腳本 |
| **Phase 1A** | ✅ 完成 | Memory Bank 建庫 + Coreset（metal_nut、screw） |
| **Phase 1B** | ✅ 完成 | Heatmap upsample + Segmentation + 視覺化 |
| Phase 1C | ⬜ 待做 | MVTec AUROC / PRO / 門檻曲線 |
| Phase 1D | ⬜ 待做 | DINO vs EfficientNet 對照 |
| Phase 2 | ⬜ 待做 | ONNX 匯出 + C++ ORT 管線 |
| Phase 3 | ⬜ 待做 | Demo 看板 + 展示包 |

---

## Phase 0：專案初始化與契約鎖定

> **目標**：建立與 `DINOv3_Monitoring` 相同風格的「可驗收契約」，避免 Python / C++ / Demo 三套算法不一致。

### 0.1 已完成項目

- [x] 建立目錄結構（`poc2/`、`scripts/`、`configs/`、`cpp/`、`outputs/`）
- [x] 從 `DINOv3_Monitoring/monitoring/` 複用並改寫核心模組
- [x] 鎖定 tensor 契約（`poc2/constants.py`）
- [x] 實作 DINOv3 backbone wrapper（`poc2/backbone/dinov3.py`）
- [x] 實作契約驗收腳本（`scripts/verify_contract.py`）
- [x] 撰寫本 README

### 0.2 算法契約（Phase 0 鎖定）

此契約為 **Python ↔ C++ 對齊的單一真相來源**，後續 Phase 2 必須遵守。

| 項目 | 值 |
|------|-----|
| 主模型 | `facebook/dinov3-vits16-pretrain-lvd1689m` |
| model_key | `vits16` |
| 輸入 shape | `(1, 3, 384, 384)` float32 |
| 預處理 | RGB → [0,1] → bilinear resize 384²（**antialias**）→ ImageNet mean/std |
| ImageNet mean | `(0.485, 0.456, 0.406)` |
| ImageNet std | `(0.229, 0.224, 0.225)` |
| Patch 輸出 shape | `(1, 24, 24, 384)` |
| Patch 正規化 | 每 patch **L2 normalized** |
| Anomaly map | `1 - max_j cosine(query_patch, bank[j])` |
| Image score | 預設 `max(anomaly_map)` |
| NG 判定 | `score >= threshold` |

### 0.3 目錄結構

```text
PoC2/
├── README.md                 ← 本文件（各階段進度與契約）
├── requirements.txt
├── poc2/
│   ├── constants.py          # 鎖定 tensor 契約
│   ├── preprocess.py         # 固定 preprocess（對齊 HF DINOv3）
│   ├── backbone/
│   │   ├── dinov3.py         # 主 backbone ✅
│   │   └── efficientnet.py   # 對照 backbone（Phase 1D）
│   ├── bank.py               # Memory Bank + pack 格式
│   ├── score.py              # anomaly score / 門檻校準
│   ├── coreset.py            # Coreset sampling（Phase 1A）
│   ├── segment.py            # upsample + threshold + morphology ✅
│   ├── infer.py              # 單張推論管線 ✅
│   ├── vis.py                # heatmap / mask 視覺化 ✅
│   ├── metrics.py            # AUROC / PRO（Phase 1C）
│   └── io.py                 # MVTec 資料讀取（Phase 1）
├── scripts/
│   ├── verify_contract.py    # Phase 0 驗收 ✅
│   ├── build_bank.py         # Phase 1A
│   ├── vis_mvtec.py          # Phase 1B 視覺化 ✅
│   ├── eval_mvtec.py         # Phase 1C
│   ├── export_onnx.py        # Phase 2A
│   └── benchmark_python.py   # Phase 1 latency
├── cpp/                      # Phase 2 C++ 骨架
├── configs/
│   ├── dinov3_mvtec.yaml
│   └── efficientnet_mvtec.yaml
├── data/                     # MVTec 資料（本地放置，gitignore）
└── outputs/
    ├── phase0/               # 契約驗收報告
    ├── phase1/
    ├── phase2/
    └── phase3/
```

### 0.4 環境設定

```bash
cd /Volumes/T7_SSD/PoC2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> 若已有 `AOI_Example/.venv` 或 `DINOv3_Monitoring` 環境，可共用以減少 numpy / transformers 版本衝突。

### 0.5 Phase 0 驗收

執行契約驗收腳本：

```bash
source .venv/bin/activate
python scripts/verify_contract.py \
  --image /Volumes/T7_SSD/AOI_Example/IMG_0982.jpg \
  --out outputs/phase0/contract_report.json
```

**驗收標準：**

| 檢查項 | 門檻 |
|--------|------|
| PoC2 wrapper vs `AOI_Example.aoi.backbone.Dinov3Backbone` flat cosine | ≥ **0.999** |
| 固定 preprocess vs HF ImageProcessor cosine | ≥ **0.999** |
| 同一張圖跑兩次 forward | max \|diff\| = **0** |
| 輸出 shape | **(1, 24, 24, 384)** |

通過後會產生 `outputs/phase0/contract_report.json`。

**Phase 0 驗收清單：**

- [x] `verify_contract.py` 通過
- [x] `outputs/phase0/contract_report.json` 已產生
- [x] README 記錄 tensor 契約（本節 0.2）

### 0.6 Phase 0 執行紀錄

| 日期 | 指令 | 結果 | 備註 |
|------|------|------|------|
| 2026-08-22 | `python scripts/verify_contract.py --image AOI_Example/IMG_0982.jpg --local-files-only` | **PASSED** | flat_cos=1.000006，preprocess_cos=1.000011，deterministic diff=0，shape=(1,24,24,384) |

---

## Phase 1：Python 基線

### 1A — Memory Bank 建庫 ✅

> **目標**：從 MVTec `train/good` 提取 patch 特徵，Coreset 壓縮後建庫，並校準 decision threshold。

#### 1A.1 已完成項目

- [x] `poc2/coreset.py` — k-center greedy Coreset（cosine 距離）
- [x] `poc2/io.py` — MVTec 資料夾讀取
- [x] `poc2/embed.py` — batch patch embedding 提取
- [x] `scripts/download_mvtec.py` — 從 Hugging Face 下載並解壓指定類別
- [x] `scripts/build_bank.py` — 建庫主腳本
- [x] `metal_nut`、`screw` 兩類別 bank 已建

#### 1A.2 資料放置

```text
data/mvtec/
  metal_nut/train/good/*.png
  screw/train/good/*.png
```

下載指令（約 5 GB 壓縮檔，只解壓指定類別）：

```bash
python scripts/download_mvtec.py --category metal_nut --category screw
```

#### 1A.3 建庫指令

```bash
source .venv/bin/activate
python scripts/build_bank.py --category metal_nut
python scripts/build_bank.py --category screw
```

**參數（可由 `configs/dinov3_mvtec.yaml` 覆寫）：**

| 參數 | 預設 | 說明 |
|------|------|------|
| coreset target | 2048 | Memory Bank patch 數 |
| seed | 42 | Coreset 可重現 |
| calibration | test_good | 門檻校準用 good 集合 |
| fpr | 0.05 | 目標 false positive rate |

#### 1A.4 產出物

```text
outputs/phase1/bank/dinov3_metal_nut/
  bank.npz          # Mac 格式
  meta.json         # C++/iPad pack 元資料
  vectors.bin       # float32 LE, (2048, 384)
  build_report.json # 建庫報告
outputs/phase1/bank/dinov3_screw/
  ...
```

#### 1A.5 驗收標準

| 檢查項 | 門檻 |
|--------|------|
| bank patch 數 | = **2048** |
| 產出三件套 | `bank.npz`、`meta.json`、`vectors.bin` |
| 隨機 5 張 train good | score **< threshold** |
| `build_report.json` | 含 n_source_images、coreset_ratio |

#### 1A.6 執行紀錄

| 類別 | train good | raw patches | bank | threshold | coreset ratio |
|------|------------|-------------|------|-----------|---------------|
| metal_nut | 220 | 126,720 | 2048 | 0.0716 | 1.62% |
| screw | 320 | 184,320 | 2048 | 0.0833 | 1.11% |

隨機 5 張 train good 驗證：**全部 score < threshold** ✅

---

### 1B — Heatmap + Segmentation ✅

> **目標**：patch anomaly map 上採樣至 384×384，threshold + morphology 分割，並輸出三聯圖（原圖 / heatmap / mask）。

#### 1B.1 已完成項目

- [x] `poc2/segment.py` — bilinear upsample、threshold、open/close morphology
- [x] `poc2/infer.py` — 單張推論管線（embed → amap → segment）
- [x] `poc2/vis.py` — heatmap / mask overlay、三聯圖輸出
- [x] `scripts/vis_mvtec.py` — MVTec test 集批次視覺化

#### 1B.2 管線

```text
embeddings (24,24,384)
  → anomaly_map (24,24)
  → upsample bilinear → (384,384)
  → threshold (bank.meta.threshold)
  → morphology open/close (kernel 3×3)
  → binary mask
```

#### 1B.3 視覺化指令

```bash
source .venv/bin/activate
python scripts/vis_mvtec.py --category metal_nut
python scripts/vis_mvtec.py --category screw
```

#### 1B.4 產出物

```text
outputs/phase1/vis/metal_nut/
  bent_002.png          # 三聯圖：original | heatmap | pred mask
  scratch_008.png
  good_001.png
  vis_report.json
outputs/phase1/vis/screw/
  ...
```

#### 1B.5 驗收標準

| 檢查項 | 門檻 |
|--------|------|
| upsample 尺寸 | **384×384** |
| defect 圖 heatmap | 肉眼可見集中在瑕疵區 |
| good test 圖 mask | 幾乎為空（mask area < 2%） |
| 每類至少 10 張 defect + 5 張 good 視覺化 | ✓ |

#### 1B.6 執行紀錄

| 類別 | 輸出張數 | defect 有 mask 信號 | good mask 幾乎為空 |
|------|----------|---------------------|-------------------|
| metal_nut | 45（40 defect + 5 good） | 40/40 | 5/5 |
| screw | 55（50 defect + 5 good） | 17/50（細小瑕疵 mask 面積極小） | 5/5 |

> screw 部分 defect（如 `scratch_head`）patch 級異常很弱，image score 仍可判 NG，但 pixel mask 面積接近 0——Phase 1C 會用 pixel AUROC / PRO 量化。

---

- Image AUROC、Pixel AUROC、PRO
- Threshold vs FPR/FNR 曲線（Overkill / Underkill proxy）

### 1D — EfficientNet-B0 對照

- 同一套 eval，輸出 DINO vs EffNet 對照表

**Phase 1 目標數字（參考）：**

| 類別 | Image AUROC | Pixel AUROC |
|------|-------------|-------------|
| metal_nut | ≥ 0.95 | ≥ 0.95 |
| screw | ≥ 0.90 | ≥ 0.95 |

---

## Phase 2：C++ ONNX Runtime 部署（待做）

- ONNX 匯出 + ORT C++ inference
- C++ preprocess + GEMM heatmap + OpenCV segment
- 與 Python 數值對齊（cosine ≥ 0.999，score diff ≤ 1e-4）

**明確不做（Future）：** TensorRT、FAISS、多尺度特徵。

---

## Phase 3：Demo 看板（待做）

- FPS / P50/P99 latency 分项
- AUROC 柱狀圖、Overkill/Underkill 曲線
- Heatmap gallery、Python vs C++ 對比

---

## 關聯專案

| 專案 | 用途 |
|------|------|
| `DINOv3_Monitoring` | 原始 Memory Bank + iPad 部署 PoC |
| `AOI_Example` | `Dinov3Backbone` 參考實作、驗收對照 |

---

## 已知限制

- MVTec AD **沒有鏡片類別**；Demo 以 `metal_nut` / `screw` 作金属/高紋理 proxy
- Overkill / Underkill 在 MVP 階段為 **threshold sweep 近似**，非真實產線 KPI
- C++ 端 preprocess 若與 Python antialias 有 drift，應採 **同端建庫 + 同端推理** 閉環

---

## 快速指令

```bash
# Phase 0 驗收
python scripts/verify_contract.py

# Phase 1A 建庫
python scripts/download_mvtec.py --category metal_nut --category screw
python scripts/build_bank.py --category metal_nut
python scripts/build_bank.py --category screw

# Phase 1B 視覺化
python scripts/vis_mvtec.py --category metal_nut
python scripts/vis_mvtec.py --category screw

# Phase 1C（待實作）

# Phase 2（待實作）
# python scripts/export_onnx.py
```
