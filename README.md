# PoC2：Patch-Level 異常檢測 + C++ ONNX 部署

高反射/鏡面表面的 **Patch-Level 異常檢測** MVP，延伸自 `DINOv3_Monitoring` 的 Memory Bank 思路，目標是產線可落地的輕量化 C++ 部署版本。

**主線**：DINOv3-vits16 + Normal Memory Bank + Patch anomaly map  
**對照**：EfficientNet-B0（Phase 1D，速度 baseline）  
**部署**：ONNX Runtime C++（Phase 2）

---

## 專案定位與 AOI_Example 對照

> 本節說明 PoC2 **在測什麼**、與 `AOI_Example` 的關係，以及為何 Phase 1 使用 MVTec 而非產線 AOI 照片。

### 核心算法：與 AOI_Example 相同

PoC2 **沒有**換一套檢測哲學。兩邊都是：

1. 用良品 patch 特徵建 **Memory Bank**
2. 待測圖每個 patch 與 bank 算 **cosine 相似度**
3. Anomaly score = `1 - max cosine`（越大越不像良品）
4. 整張分數 = `max(anomaly_map)`（預設）
5. `score >= threshold` → **NG**；門檻由良品分數 **95 分位**校準（目標 FPR ≈ 5%）

| 步驟 | AOI_Example | PoC2 |
|------|-------------|------|
| 建庫 | `python -m aoi build` | `python scripts/build_bank.py` |
| 門檻校準 | `python -m aoi calibrate --fpr 0.05` | 建庫時內建（`test_good` + FPR 0.05） |
| 檢測 | `python -m aoi detect --threshold …` | `infer_one` / `vis_mvtec.py` / `eval_mvtec.py` |
| 輸出 | heatmap + overlay + OK/NG | heatmap + **mask** + OK/NG |

Phase 0 驗收要求 PoC2 wrapper 與 `AOI_Example.aoi.backbone.Dinov3Backbone` 的 flat cosine ≥ **0.999**，確保兩邊數學一致。

### 兩者差異：目的不同，不是算法不同

```text
AOI_Example                          PoC2
─────────────                        ─────
你的良品 / 待測 AOI 照片              MVTec 良品（metal_nut / screw 作 proxy）
    ↓                                    ↓
建 Memory Bank                        建 Memory Bank（+ Coreset 壓縮至 2048）
    ↓                                    ↓
calibrate (5% FPR)                    同樣 5% FPR 校準
    ↓                                    ↓
detect → 分數 + heatmap + OK/NG       detect → 分數 + heatmap + mask + OK/NG
                                           ↓
                                      整批 AUROC / PRO / 漏檢曲線（Phase 1C）
                                           ↓
                                      ONNX → C++ 部署（Phase 2 ✅）
```

| 問題 | AOI_Example | PoC2 |
|------|-------------|------|
| **回答什麼** | 我的樣品能不能檢？ | 這套方法能不能標準化、量化、部署？ |
| **資料** | `data/good`、`data/test`（自有 AOI 圖） | MVTec AD（公開 benchmark，暫代高紋理金屬件） |
| **判定方式** | threshold + 約 5% 良品誤判 | **相同** |
| **額外能力** | CLI + heatmap/overlay | + 瑕疵 mask、整批指標、backbone 對照、C++ 契約 |

簡言之：**AOI_Example = 實驗室版工具；PoC2 = 同一算法的產線版草稿**（固定契約 + 標準資料驗證 + 準備 C++）。

### PoC2 各 Phase 在測什麼

| Phase | 在驗證什麼 | 跟 AOI_Example 的差別 |
|-------|-----------|----------------------|
| **0** | Python 算法與 AOI_Example 數學一致 | AOI 假設自己寫的對；PoC2 要可驗收 |
| **1A** | 建庫 pipeline 自動化、bank 格式固定（給 C++ 用） | AOI 是手動 CLI |
| **1B** | heatmap 能否變成 **binary mask**（threshold + morphology） | AOI 只有 heatmap/overlay |
| **1C** | 整批 **Image/Pixel AUROC、PRO、FPR/FNR 曲線** | AOI 用自有圖，通常不做整批學術指標 |
| **1D** | DINO vs EfficientNet 準度/速度 trade-off | AOI 未做 backbone 對照 |
| **2** | ONNX 匯出 + C++ ORT 數值對齊 | AOI 僅 Python |
| **3** | Demo 看板、展示包 | — |

Phase 1C 的 AUROC / PRO **不是**換一種判斷方式，而是在固定 threshold 邏輯之外，額外量化「整批表現好不好」——方便比較算法、backbone、或之後 C++ 是否 drift。

### 為何 Phase 1 用 MVTec，不用產線 AOI 圖？

1. PoC2 repo **尚未納入**真實鏡片/高反射產線資料集；MVTec 是現成、可重複的 benchmark。
2. Phase 1C 需要 **ground truth**（每張已知 good/defect、瑕疵 pixel mask），才能算 AUROC / PRO。
3. `metal_nut` / `screw` 僅作 **金属/高紋理 proxy**，不是最終產品類別；README「已知限制」亦說明 MVTec 無鏡片類。

後續接真實 AOI 時，流程仍與 AOI_Example 相同：`train/good 建庫 → calibrate(5% FPR) → detect`。

### 指標速查：Overkill / Underkill

| 指標 | 別名 | 意思 | 產線語言 |
|------|------|------|----------|
| **FPR** | Overkill | 良品被判 NG | 過殺 / 誤判 |
| **FNR** | Underkill | 不良品被判 OK | 漏檢 |

兩邊都允許約 **5% FPR**（門檻校準目標）。**FNR 高**代表真瑕疵分數與良品重疊、分不開——這是方法 separability 問題，不是 PoC2 用了不同的 threshold 哲學。

### screw 表現較差的原因（Phase 1 實測摘要）

screw 在 `@ bank threshold` 下 **FNR ≈ 37%**（44/119 不良判成 OK），而 metal_nut **FNR = 0%**。主因：

1. **分數重疊**：good 分數約 0.064–0.121（mean 0.075），大量 defect 落在同一區間；門檻 0.083 切不開。
2. **瑕疵類型差異大**（漏檢率）：`thread_side` ~65%、`manipulated_front` ~46%、`scratch_head` ~42%；`scratch_neck` 僅 ~8%（較明顯）。
3. **人眼 vs 模型**：人眼看整體形狀/語意；模型用 24×24 patch 與 bank 比 cosine——細小紋理/manipulation 在 DINO 特徵空間與正常螺紋太接近。
4. **mask 與 image score 脫節**：Phase 1B 僅 17/50 張 defect 有 mask 信號（`mask_area_ratio > 0.001`）；部分 NG 靠 image score 判出，pixel mask 仍近乎全空。

改善方向（見 Phase 1C 備註）：增大 coreset、`score_mode=topk`、per-category threshold sweep。

---

## 開發進度總覽

| 階段 | 狀態 | 說明 |
|------|------|------|
| **Phase 0** | ✅ 完成 | 專案初始化、算法契約鎖定、驗收腳本 |
| **Phase 1A** | ✅ 完成 | Memory Bank 建庫 + Coreset（metal_nut、screw） |
| **Phase 1B** | ✅ 完成 | Heatmap upsample + Segmentation + 視覺化 |
| **Phase 1C** | ✅ 完成 | MVTec AUROC / PRO(per region overlap) / Overkill-Underkill 曲線 |
| **Phase 1D** | ✅ 完成 | DINO vs EfficientNet 對照表 + latency |
| Phase 2 | ✅ 完成 | ONNX 匯出 + C++ ORT 管線 + 數值對齊 |
| Phase 3 | ✅ 完成 | Demo 看板 + 展示包 |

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
│   │   ├── efficientnet.py   # 對照 backbone ✅
│   │   └── factory.py        # backbone 載入 ✅
│   ├── bank.py               # Memory Bank + pack 格式
│   ├── score.py              # anomaly score / 門檻校準
│   ├── coreset.py            # Coreset sampling（Phase 1A）
│   ├── segment.py            # upsample + threshold + morphology ✅
│   ├── infer.py              # 單張推論管線 ✅
│   ├── vis.py                # heatmap / mask 視覺化 ✅
│   ├── metrics.py            # AUROC / PRO / 門檻曲線 ✅
│   ├── demo.py               # Phase 3 看板資產生成 ✅
│   └── io.py                 # 資料夾讀取（mvtec / custom）
├── scripts/
│   ├── verify_contract.py    # Phase 0 驗收 ✅
│   ├── build_bank.py         # Phase 1A
│   ├── vis_mvtec.py          # Phase 1B 視覺化 ✅
│   ├── eval_mvtec.py         # Phase 1C 評估 ✅
│   ├── export_onnx.py        # Phase 2A
│   ├── benchmark_python.py   # Phase 1D latency ✅
│   ├── compare_backbones.py  # Phase 1D 對照表 ✅
│   └── build_demo.py         # Phase 3 看板 + 展示包 ✅
├── cpp/                      # Phase 2 C++ 骨架
├── configs/
│   ├── dinov3_mvtec.yaml
│   └── efficientnet_mvtec.yaml
├── data/                     # 資料集（mvtec / custom，本地放置）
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
- [x] `poc2/io.py` — 資料夾讀取（`data/<dataset>/<category>/`）
- [x] `poc2/embed.py` — batch patch embedding 提取
- [x] `scripts/download_mvtec.py` — 從 Hugging Face 下載並解壓指定類別
- [x] `scripts/build_bank.py` — 建庫主腳本
- [x] `metal_nut`、`screw` 兩類別 bank 已建

#### 1A.2 資料放置

官方 MVTec 與自有資料分開放，不要把非 MVTec 類別塞進 `data/mvtec/`：

```text
data/
  mvtec/                 # 官方 MVTec AD
    metal_nut/train/good/*.png
    screw/train/good/*.png
  custom/                # 自有 / 其他資料集
    medicine/train/good/
    medicine/test/good/
    medicine/test/<defect>/
    medicine/ground_truth/<defect>/<stem>_mask.png
```

每個 category 都用同一套資料夾約定：`<dataset>/<category>/{train,test}/…`。

下載 MVTec（約 5 GB 壓縮檔，只解壓指定類別）：

```bash
python scripts/download_mvtec.py --category metal_nut --category screw
```

#### 1A.3 建庫指令

```bash
source .venv/bin/activate
python scripts/build_bank.py --category metal_nut
python scripts/build_bank.py --category screw
python scripts/build_bank.py --dataset custom --category medicine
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
python scripts/vis_mvtec.py --dataset custom --category medicine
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

### 1C — MVTec 指標評估 ✅

> **目標**：在完整 test 集上量化 Image/Pixel AUROC、PRO，並輸出 Overkill（FPR）/ Underkill（FNR）門檻曲線。

#### 1C.1 已完成項目

- [x] `poc2/metrics.py` — Image/Pixel AUROC、PRO、threshold curve
- [x] `poc2/io.py` — test 集迭代、GT mask 讀取
- [x] `scripts/eval_mvtec.py` — 批次評估 + JSON / CSV / 曲線圖

#### 1C.2 評估指令

```bash
source .venv/bin/activate
python scripts/eval_mvtec.py --category metal_nut
python scripts/eval_mvtec.py --category screw
python scripts/eval_mvtec.py --dataset custom --category medicine
```

#### 1C.3 產出物

```text
outputs/phase1/metrics/
  dinov3_metal_nut.json
  dinov3_screw.json
  overkill_underkill_metal_nut.csv
  overkill_underkill_screw.csv
  curves_metal_nut.png
  curves_screw.png
```

#### 1C.4 指標說明

| 指標 | 層級 | 說明 |
|------|------|------|
| Image AUROC | image | 以 `max(anomaly_map)` 為 score |
| Pixel AUROC | pixel | upsampled map vs GT mask |
| PRO | pixel | 每 region overlap，FPR∈[0,0.3] 積分 |
| FPR（Overkill） | image | 良品被判 NG 比例 |
| FNR（Underkill） | image | 不良品被判 OK 比例 |

#### 1C.5 執行結果（DINOv3-vits16, coreset=2048）

| 類別 | Image AUROC | Pixel AUROC | PRO | @ bank thr: FPR | FNR |
|------|-------------|-------------|-----|-----------------|-----|
| metal_nut | **1.000** | **0.984** | **0.992** | 0.091 | 0.000 |
| screw | 0.834 | 0.914 | 0.754 | 0.073 | 0.370 |

**參考目標：**

| 類別 | Image AUROC | Pixel AUROC |
|------|-------------|-------------|
| metal_nut | ≥ 0.95 ✅ | ≥ 0.95 ✅ |
| screw | ≥ 0.90 ⚠️ 0.834 | ≥ 0.95 ⚠️ 0.914 |

> screw 低於目標，主因是部分 defect 類型（`manipulated_front`、`thread_side`）與 good 樣本特徵接近，且 patch score 分離度不足。可於 Phase 1D 後嘗試：增大 coreset、調整 score_mode（topk）、或 per-category threshold sweep。

### 1D — EfficientNet-B0 對照 ✅

> **目標**：同一套 Memory Bank + eval 管線，對照 DINOv3（準確度）vs EfficientNet-B0（輕量/speed baseline）。

#### 1D.1 已完成項目

- [x] `poc2/backbone/efficientnet.py` — B0 features → 24×24×1280 patch grid
- [x] `poc2/backbone/factory.py` — `--backbone dinov3|efficientnet` 統一載入
- [x] `build_bank.py` / `eval_mvtec.py` 支援 `--backbone`
- [x] `scripts/benchmark_python.py` — Python 推理 latency
- [x] `scripts/compare_backbones.py` — 匯總對照 CSV

#### 1D.2 執行指令

```bash
source .venv/bin/activate
# EfficientNet 建庫 + 評估
python scripts/build_bank.py --backbone efficientnet --category metal_nut
python scripts/build_bank.py --backbone efficientnet --category screw
python scripts/eval_mvtec.py --backbone efficientnet --category metal_nut
python scripts/eval_mvtec.py --backbone efficientnet --category screw

# Latency + 對照表
python scripts/benchmark_python.py
python scripts/compare_backbones.py
```

#### 1D.3 產出物

```text
outputs/phase1/bank/efficientnet_{category}/
outputs/phase1/metrics/efficientnet_{category}.json
outputs/phase1/compare/fps_python.json
outputs/phase1/compare/dinov3_vs_efficientnet.csv
```

#### 1D.4 對照結果（coreset=2048, MPS/macOS）

| Backbone | Category | Image AUROC | Pixel AUROC | PRO | P50 (ms) | Params |
|----------|----------|-------------|-------------|-----|----------|--------|
| **DINOv3-S** | metal_nut | **1.000** | **0.984** | **0.992** | **75** | ~86 MB |
| EfficientNet-B0 | metal_nut | 0.976 | 0.934 | 0.974 | 169 | ~16 MB |
| **DINOv3-S** | screw | **0.834** | **0.914** | **0.754** | **75** | ~86 MB |
| EfficientNet-B0 | screw | 0.805 | 0.839 | 0.655 | 169 | ~16 MB |

**Demo 結論：**

- **DINOv3** 在兩類別上 AUROC / PRO **全面優於** EfficientNet-B0
- **EfficientNet** 參數量約 **5× 更小**（16 MB vs 86 MB），適合極端資源受限場景
- 在本機 **MPS** 上 EffNet 推理反而較慢（可能與 torchvision/MPS kernel 優化有關）；Phase 2 C++ 部署後應重新 benchmark

---

## Phase 2：C++ ONNX Runtime 部署 ✅

> **目標**：DINOv3 ONNX 匯出 → C++ 全管線（preprocess → ORT → GEMM heatmap → segment），並與 Python 數值對齊。

### 2.1 已完成項目

- [x] `poc2/exportable.py` — 固定 sequence DINOv3（ONNX 友好）
- [x] `scripts/export_onnx.py` — 匯出 `dinov3_vits16_384.onnx`
- [x] `cpp/` — preprocess / ORT / bank / scorer / segmenter / pipeline
- [x] CLI：`poc2_infer`、`poc2_benchmark`
- [x] `scripts/verify_cpp_align.py` — Python vs C++ 對齊驗收

### 2.2 建置與執行

**依賴（macOS Homebrew）：** OpenCV 5、ONNX Runtime headers；執行期使用 pip 內建 `libonnxruntime`（CMake 會複製到 `cpp/build/ort_lib/`）。

```bash
# 2A ONNX 匯出
source .venv/bin/activate
python scripts/export_onnx.py

# 2B 編譯 C++
cd cpp && mkdir -p build && cd build
cmake .. && cmake --build . -j4

# 2E 推論
./poc2_infer \
  --onnx ../../outputs/phase2/dinov3_vits16_384.onnx \
  --bank ../../outputs/phase1/bank/dinov3_metal_nut \
  --image ../../data/mvtec/metal_nut/test/scratch/000.png \
  --out ../../outputs/phase2/vis/scratch_000 \
  --json ../../outputs/phase2/vis/scratch_000/result.json

# Benchmark
./poc2_benchmark --onnx ... --bank ... --image ... --warmup 5 --runs 30

# 數值對齊
python scripts/verify_cpp_align.py \
  --image data/mvtec/metal_nut/test/scratch/000.png
```

### 2.3 產出物

```text
outputs/phase2/
  dinov3_vits16_384.onnx
  export_manifest.json
  align_report.json
  benchmark.json
  vis/scratch_000/{result.json,heatmap.png,mask.png}
cpp/build/
  poc2_infer
  poc2_benchmark
  ort_lib/libonnxruntime.*
```

### 2.4 驗收結果（metal_nut/scratch/000.png）

| 檢查項 | 結果 |
|--------|------|
| ONNX vs PyTorch flat cosine | **1.000000** |
| Python vs C++ score diff | **0.00168**（≤ 0.002） |
| OK/NG 一致 | **是** |
| C++ P50 latency（含 naive GEMM score） | ~**1017 ms** |

> C++ scoring 目前為 naive 三層迴圈（576×2048×384），佔大部分時間；後續可換 BLAS GEMM 優化。Preprocess 使用 OpenCV bilinear（無 PyTorch antialias），與 Python 有微小 drift，分數差異在可接受範圍。

**明確不做（Future）：** TensorRT、FAISS、多尺度特徵。

---

## Phase 3：Demo 看板 ✅

> **目標**：彙整 Phase 1–2 產出，生成可離線開啟的 Demo 看板與展示 zip 包。

### 3.1 已完成項目

- [x] `poc2/demo.py` — 圖表、gallery、Python vs C++ 對齊面板、HTML 渲染
- [x] `scripts/build_demo.py` — 一鍵建置展示包
- [x] AUROC 柱狀圖（DINO vs EfficientNet × metal_nut / screw）
- [x] Overkill / Underkill 曲線（兩類別）
- [x] Latency P50/P99（Python backbone / Python 全管線 / C++ 全管線）
- [x] C++ 管線分項（preprocess / infer / score / segment）
- [x] Heatmap gallery（精選三聯圖）
- [x] Python vs C++ 對齊對照圖 + score diff

### 3.2 建置指令

```bash
source .venv/bin/activate
# 需已完成 Phase 1B 視覺化、Phase 1C 指標、Phase 2 C++ 編譯
python scripts/build_demo.py

# 若只想重用既有 C++ benchmark.json（較快）：
python scripts/build_demo.py --skip-cpp-benchmark
```

**依賴輸入：**

| 來源 | 路徑 |
|------|------|
| Phase 1C 指標 | `outputs/phase1/metrics/dinov3_*.json`、`overkill_underkill_*.csv` |
| Phase 1D 對照 | `outputs/phase1/compare/dinov3_vs_efficientnet.csv`、`fps_python.json` |
| Phase 1B 視覺化 | `outputs/phase1/vis/{metal_nut,screw}/` |
| Phase 2 C++ | `cpp/build/poc2_infer`、`outputs/phase2/benchmark.json` |

### 3.3 產出物

```text
outputs/phase3/
  index.html                 # 離線 Demo 看板（瀏覽器直接開啟）
  demo_manifest.json         # 彙總數據（latency / align / gallery 索引）
  demo_pack.zip              # 可分享的完整展示包
  python_full_benchmark.json # Python 全管線 latency
  assets/
    charts/
      auroc_bars.png
      curves_metal_nut.png
      curves_screw.png
      latency_overview.png
      cpp_breakdown.png
      align_panel.png
    gallery/
      metal_nut_scratch_000.png
      ...
```

### 3.4 看板內容

| 區塊 | 說明 |
|------|------|
| 摘要卡片 | Python/C++ P50、score diff、OK/NG 一致 |
| AUROC / PRO | DINO vs EfficientNet 柱狀圖 + 數值表 |
| Overkill / Underkill | 門檻 sweep 曲線（含 bank threshold 虛線） |
| Latency | backbone-only vs 全管線 P50/P99；C++ 分項 bar |
| Python vs C++ | 同一張圖雙端 triptych + score 對照 |
| Gallery | Phase 1B 精選 heatmap / mask 三聯圖 |

### 3.5 執行結果（本機實測）

| 項目 | 結果 |
|------|------|
| Python 全管線 P50 | ~**65 ms**（CPU，含 embed + score + segment） |
| C++ 全管線 P50 | ~**1017 ms**（瓶頸在 naive GEMM score） |
| Py vs C++ score diff | **0.00168**（scratch/000.png） |
| OK/NG 一致 | **是** |
| Gallery 張數 | 6（每類 3 張） |

> Demo 看板定位為 **MVP 展示**，latency 數字會隨硬體 / ORT provider / GEMM 優化而變；C++ score 換 BLAS 後應重新跑 `build_demo.py` 更新圖表。

---

## 關聯專案

| 專案 | 用途 |
|------|------|
| `DINOv3_Monitoring` | 原始 Memory Bank + iPad 部署 PoC |
| `AOI_Example` | `Dinov3Backbone` 參考實作、驗收對照；算法與 PoC2 對照見上文「專案定位與 AOI_Example 對照」 |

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
python scripts/build_bank.py --dataset custom --category medicine

# Phase 1B 視覺化
python scripts/vis_mvtec.py --category metal_nut
python scripts/vis_mvtec.py --category screw
python scripts/vis_mvtec.py --dataset custom --category medicine

# Phase 1C 評估
python scripts/eval_mvtec.py --category metal_nut
python scripts/eval_mvtec.py --category screw
python scripts/eval_mvtec.py --dataset custom --category medicine

# Phase 1D 對照
python scripts/build_bank.py --backbone efficientnet --category metal_nut
python scripts/eval_mvtec.py --backbone efficientnet --category metal_nut
python scripts/benchmark_python.py
python scripts/compare_backbones.py

# Phase 2 C++ 部署
python scripts/export_onnx.py
cd cpp/build && cmake .. && cmake --build . -j4
./poc2_infer --onnx ../../outputs/phase2/dinov3_vits16_384.onnx \
  --bank ../../outputs/phase1/bank/dinov3_metal_nut \
  --image ../../data/mvtec/metal_nut/test/scratch/000.png --json ../../outputs/phase2/vis/result.json
python scripts/verify_cpp_align.py --image data/mvtec/metal_nut/test/scratch/000.png

# Phase 3 Demo 看板
python scripts/build_demo.py
open outputs/phase3/index.html
```
