# PatchAOI：Few-shot Patch AOI

少量良品建 **Memory Bank**，對沒見過的同類物件判斷 **有沒有瑕疵、瑕疵在哪**。  
Python 負責日常建庫與檢測；C++ ONNX Runtime 是同一條管線的部署草稿。

```text
train/good（少量良品）
    → 建 Memory Bank + 用 test/good 校準約 5% FPR
    → 陌生同類物件（新照片或 test/）
    → score + heatmap + mask
    → OK / NG，以及瑕疵位置（region bbox / 面積）
```

本 repo 的工作範例是 `data/custom/medicine`（藥板照片）。公開 MVTec AD 只是開發時用來鎖契約的附錄，不是產品類別。

---

## 快速開始

```bash
cd /Volumes/T7_SSD/patchaoi
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements.txt
```

macOS 沒有 `python` 這個指令，請用 `python3`。腳本會自動改用 `.venv`，不必每次 `activate`。

資料放成：

```text
data/custom/<物件>/
  train/good/                 # 只放良品，建庫用
  test/good/                  # 沒進過庫的良品：校準 + 看過殺
  test/<瑕疵名>/              # 沒進過庫的不良：看漏檢與位置
  ground_truth/<瑕疵名>/<stem>_mask.png   # 可選；沒有也能 detect
```

範例已在 `data/custom/medicine/`（`train/good` 53 張，`test/good` 10 張，`test/marker` 5 張，`test/missing` 1 張）。

```bash
# 建庫（預設 custom / medicine）
python3 scripts/build_bank.py

# 對陌生圖或資料夾檢測
python3 scripts/detect.py --input data/custom/medicine/test/missing
# or
python3 scripts/detect.py --input data/custom/medicine/test/marker
python3 scripts/detect.py --input /path/to/new_photo.jpeg

# 有整理好的 test 集時：三聯圖 + 整批指標
python3 scripts/visualize.py
python3 scripts/evaluate.py
```

`detect` 輸出在 `outputs/detect/medicine/`：

- `*_triptych.png` — 原圖 / heatmap / pred mask（mask 上有 region bbox）
- `*_heatmap.png`、`*_overlay.png`、`*_mask.png`
- `results.json` — 每張 score、threshold、OK/NG、`n_regions` 與各 blob 的 bbox / area / score

換一個物件：複製同一套資料夾，然後：

```bash
python3 scripts/build_bank.py --category my_part
python3 scripts/detect.py --category my_part --input /path/to/unseen/
```

---

## 判定方式

1. 用良品 patch 特徵建 Memory Bank（Coreset 壓到 2048）
2. 待測圖每個 patch 與 bank 算 cosine 相似度
3. Anomaly score = `1 - max cosine`（越大越不像良品）
4. 整張分數 = `max(anomaly_map)`（預設）
5. `score >= threshold` → **NG**；門檻由良品分數 **95 分位**校準（目標 FPR ≈ 5%）
6. 對 pred mask 做 connected components，輸出每顆瑕疵的 bbox / 面積 / 分數（**不改** OK/NG）

| 指標 | 產線語言 |
|------|----------|
| **FPR**（Overkill） | 良品被判 NG / 過殺 |
| **FNR**（Underkill） | 不良被判 OK / 漏檢 |

`evaluate.py` 額外算 Image/Pixel AUROC、PRO，方便比較算法，**不是**另一套產線判定。

與 `AOI_Example` 是同一套檢測哲學；PatchAOI 多了 binary mask、瑕疵 region 清單、整批指標、以及 C++ pack。

---

## 瑕疵區域（regions）

cosine 只給整張分數和一張紅斑 mask。`extract_defect_regions`（`patchaoi/segment.py`）把 mask 拆成連通塊，方便報「幾顆、在哪、多大」。小於 32 px 的碎點不列入清單；原始 mask 與 OK/NG 不變。座標是檢測圖 384²，不是手機原圖像素。

Python `detect` / `visualize` 有這一層；C++ `patchaoi_infer` 還沒做。

本機 medicine test（16 張）方向：良品大多 `regions=0`；`test/marker` 約 1–4 區；缺角 `IMG_1395` 為 1 區（shape 補上的 chip）。過殺的良品仍可能有 1 區——那是原本的 FPR，不是這層新判的。

自己測（庫已建過的話）：

```bash
python3 scripts/detect.py \
  --input data/custom/medicine/test/missing \
  --out outputs/detect/try_regions_missing

python3 scripts/detect.py \
  --input data/custom/medicine/test/marker \
  --out outputs/detect/try_regions_marker

python3 scripts/detect.py \
  --input data/custom/medicine/test/good \
  --out outputs/detect/try_regions_good
```

終端機看 `regions=`。圖看 `*_overlay.png` / `*_triptych.png` 最右欄的黃框（`#1 336px`）。數字在該資料夾 `results.json` 的 `n_regions` 與 `regions`（`bbox`、`area`、`max_score` / `mean_score`、`centroid`）。

---

## 本機 medicine 結果（DINOv3-vits16）

| 項目 | 值 |
|------|-----|
| train good | 53 |
| test | 16（10 good + 5 marker + 1 missing） |
| Image AUROC | 0.98 |
| Pixel AUROC | —（這批沒有 pixel GT） |
| PRO | — |
| @ bank threshold | FPR ≈ 0.10、FNR = 0 |

樣本很少，數字只代表方向。看位置請開 `outputs/phase1/vis/medicine/`。

建庫參數（`configs/dinov3.yaml`）：coreset 2048、seed 42、FPR 0.05。

---

## Python ↔ C++ 契約

| 項目 | 值 |
|------|-----|
| 主模型 | `facebook/dinov3-vits16-pretrain-lvd1689m` |
| 輸入 | `(1, 3, 384, 384)` float32 |
| 預處理 | RGB → [0,1] → bilinear resize 384²（antialias）→ ImageNet mean/std |
| Patch 輸出 | `(1, 24, 24, 384)`，每 patch L2 normalized |
| Anomaly map | `1 - max_j cosine(query_patch, bank[j])` |
| Image score | 預設 `max(anomaly_map)` |
| NG | `score >= threshold` |

驗收（對齊 `AOI_Example.aoi.backbone.Dinov3Backbone`）：

```bash
python3 scripts/verify_contract.py \
  --image /Volumes/T7_SSD/AOI_Example/IMG_0982.jpg \
  --out outputs/phase0/contract_report.json
```

flat cosine ≥ 0.999；本機紀錄已通過。

---

## 目錄

```text
patchaoi/
├── patchaoi/                 # 算法與 I/O
├── scripts/
│   ├── build_bank.py     # 從 train/good 建庫
│   ├── detect.py         # 對新圖 / 資料夾檢測
│   ├── visualize.py      # test 集三聯圖
│   ├── evaluate.py       # 整批 AUROC / PRO / 曲線
│   ├── export_onnx.py
│   └── build_demo.py
├── configs/dinov3.yaml   # 主設定
├── cpp/                  # ONNX Runtime 部署
├── data/custom/          # 自有資料（預設）
├── data/mvtec/           # 可選，公開集驗收
└── outputs/
```

---

## C++ 部署

需要 Homebrew：`cmake`、`opencv`、`onnxruntime`（C++ headers）。ONNX Runtime 的 `.dylib` 用專案 `.venv` 裡 pip 裝的那份。

```bash
brew install cmake opencv onnxruntime   # 若尚未安裝

python3 scripts/export_onnx.py          # 已有 outputs/phase2/*.onnx 可跳過
cmake -S cpp -B cpp/build
cmake --build cpp/build -j4

./cpp/build/patchaoi_infer \
  --onnx outputs/phase2/dinov3_vits16_384.onnx \
  --bank outputs/phase1/bank/dinov3_medicine \
  --image "data/custom/medicine/test/marker/IMG_1391 copy.jpeg" \
  --out outputs/phase2/vis/medicine_marker \
  --json outputs/phase2/vis/medicine_marker/result.json

# Ellipse / missing-corner rule（與 patchaoi/shape.py 相同；預設關閉）
./cpp/build/patchaoi_infer \
  --onnx outputs/phase2/dinov3_vits16_384.onnx \
  --bank outputs/phase1/bank/dinov3_medicine \
  --image data/custom/medicine/test/missing/IMG_1395.jpeg \
  --shape \
  --out outputs/phase2/vis/medicine_chip \
  --json outputs/phase2/vis/medicine_chip/result.json

python3 scripts/verify_cpp_align.py
python3 scripts/verify_cpp_align.py \
  --shape \
  --image data/custom/medicine/test/missing/IMG_1395.jpeg
```

本機對齊（medicine / marker）：score diff **0.00034**，OK/NG 一致。缺角圖加 `--shape` 時 score diff **0.00152**，shape NG 一致。C++ P50 約 **1017 ms**（歷史 metal_nut 紀錄），瓶頸在 naive GEMM；換 BLAS 後應重測。

明確不做：TensorRT、FAISS、多尺度特徵。

---

## Demo 看板

```bash
python3 scripts/build_demo.py
open outputs/phase3/index.html
```

預設展 `medicine`。若還要帶上公開集對照：`--categories medicine,metal_nut,screw`。

---

## 開發進度

| 階段 | 狀態 | 說明 |
|------|------|------|
| 契約鎖定 | ✅ | tensor / preprocess / score 與 AOI_Example 對齊 |
| 建庫 + detect | ✅ | custom layout、Coreset、`scripts/detect.py` |
| heatmap / mask | ✅ | upsample + threshold + morphology |
| 瑕疵 region | ✅ | connected components → bbox / 面積（Python detect） |
| 整批指標 | ✅ | AUROC / PRO / FPR / FNR |
| backbone 對照 | ✅ | DINOv3 vs EfficientNet-B0 |
| C++ ONNX | ✅ | `patchaoi_infer` / `patchaoi_benchmark` |
| Demo | ✅ | 離線 HTML 看板 |

對照 backbone（可選）：

```bash
python3 scripts/build_bank.py --backbone efficientnet
python3 scripts/evaluate.py --backbone efficientnet
python3 scripts/benchmark_python.py
python3 scripts/compare_backbones.py
```

---

## 附錄：公開集驗收（MVTec AD）

開發時用 `metal_nut` / `screw` 鎖管線與 C++ pack。**不是**要檢的產品。舊腳本名 `vis_mvtec.py` / `eval_mvtec.py` 仍可用，請顯式帶 `--dataset mvtec`（現在預設是 `custom`）。

```bash
python3 scripts/download_mvtec.py --category metal_nut --category screw
python3 scripts/build_bank.py --dataset mvtec --category metal_nut
python3 scripts/visualize.py --dataset mvtec --category metal_nut
python3 scripts/evaluate.py --dataset mvtec --category metal_nut
```

當時 DINOv3、coreset=2048：`metal_nut` Image AUROC 1.00 / FNR 0；`screw` Image AUROC 0.83 / FNR 0.37。細紋理與 manipulation 會和良品重疊——medicine 目前也偏這類，不是「換資料集就會自動變 metal_nut」。

設定檔 `configs/dinov3_mvtec.yaml` 只給這條附錄用。

---

## 已知限制

- Few-shot 對光照、構圖、細刮傷敏感；門檻是 5% FPR 近似，不是產線 KPI
- C++ preprocess 無 PyTorch antialias，分數會有微小 drift；應同端建庫、同端推理
- region 清單只在 Python；C++ infer 仍只有整張 score + mask
- 腳本 `vis_mvtec.py` / `eval_mvtec.py` 是歷史檔名，功能已通用
