# PatchAOI：Few-shot Patch AOI

少量良品建 **Memory Bank**，對沒見過的同類物件判斷 **有沒有瑕疵、瑕疵在哪**。  
Python 負責日常建庫與檢測；C++ ONNX Runtime 是同一條管線的部署草稿。

`detect.py` / `build_bank.py` 的 `--category` 預設是 **`medicine`**。換物件一定要帶名稱，否則會載到藥錠的 bank。

---

## 執行順序

拍照背景（桌子、牆、手）會進 384×384，bank 會把背景差當成瑕疵。所以 **先去背 / crop，再健庫，再測**。train 與 test 要用同一套 crop。

```text
1. 資料放進 data/custom/<物件>/
2. 去背 / crop（有腳本的物件）
3. python3 scripts/build_bank.py --category <物件>
4. python3 scripts/detect.py --category <物件> --input <圖或資料夾>
5. （可選）visualize / evaluate 看整批 test
```

### 1. 環境

```bash
cd /Volumes/T7_SSD/patchaoi
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements.txt
```

macOS 沒有 `python`，請用 `python3`。腳本會自動改用 `.venv`。

### 2. 資料

```text
data/custom/<物件>/
  train/good/                 # 只放良品，建庫用
  test/good/                  # 沒進過庫的良品：校準門檻 + 看過殺
  test/<瑕疵名>/              # 沒進過庫的不良：看漏檢與位置
  ground_truth/<瑕疵名>/<stem>_mask.png   # 可選；沒有也能 detect
  _uncropped/                 # crop 腳本備份的原圖（不要拿來建庫）
```

現有物件：`medicine`、`credit_card`、`business_card`。同一張圖不要同時出現在 `train/good` 和 `test/good`。

### 3. 去背 / crop

| 物件 | 腳本 | 說明 |
|------|------|------|
| `medicine` | `scripts/crop_medicine.py` | 藥錠 ROI，灰底、pad 成正方形 |
| `credit_card` | `scripts/crop_credit_card.py` | 綠色卡面透視拉正 |
| `business_card` | （還沒有） | 背景一變，detect 很容易打在桌子上 |

藥錠 `color` / `sam` 都可以單張或整批：

```bash
# 整批 train/good + test/（木桌用 color，背景雜用 sam）
python3 scripts/crop_medicine.py
python3 scripts/crop_medicine.py --backend sam

# 只處理一張
python3 scripts/crop_medicine.py --image test/missing/IMG_1398.jpeg
python3 scripts/crop_medicine.py --backend sam --image IMG_1398.jpeg

# 還原（整批或單張）
python3 scripts/crop_medicine.py --restore
python3 scripts/crop_medicine.py --restore --image IMG_1398.jpeg
```

`--backend sam` 第一次會下載 SAM 2。QC 圖在 `outputs/phase1/_medicine_crop_qc/`。缺角邊緣不要用 `color` 的大 dilate 去補圓，SAM 路徑是為了保住碎邊。

信用卡：

```bash
python3 scripts/crop_credit_card.py
python3 scripts/crop_credit_card.py --restore
```

crop 完再進下一步。只 crop train、test 仍帶桌子，門檻還是會被背景拉開。

### 4. 建庫

預設用 `test/good` 的分數校準約 5% FPR。若建庫時 `test/good` 是空的，會退回 `train/good`——那些圖的 patch 已在 bank 裡，門檻會極緊，沒見過的良品會幾乎全 NG。

```bash
python3 scripts/build_bank.py --category medicine
python3 scripts/build_bank.py --category credit_card
python3 scripts/build_bank.py --category business_card
python3 scripts/build_bank.py --category "name you can write to build bank"
```

輸出：`outputs/phase1/bank/dinov3_<物件>/`（`bank.npz`、`meta.json`、`vectors.bin`）。  
加了新的 train 照片或重做 crop 之後，要再跑一次建庫。

### 5. 檢測

```bash
python3 scripts/detect.py \
  --category medicine \
  --input data/custom/medicine/test/marker \
  --out outputs/detect/try_regions_marker_medicine

python3 scripts/detect.py \
  --category business_card \
  --input data/custom/business_card/test/marker \
  --out outputs/detect/try_region_marker_business_card

python3 scripts/detect.py \
  --category <same name of build bank> \
  --input /path/to/new_photo.jpeg

```

也可 `--bank outputs/phase1/bank/dinov3_<物件>`。藥錠缺角規則（橢圓 chip）只套 `medicine`；其他物件不要開 `--shape`。

輸出（`--out`，預設 `outputs/detect/<category>/`）：

- `*_triptych.png` — 原圖 / heatmap / pred mask（黃框是 region）
- `*_heatmap.png`、`*_overlay.png`、`*_mask.png`
- `results.json` — score、threshold、OK/NG、`n_regions`、各 blob 的 bbox / area / score

終端機看 `regions=`。座標是 384²，不是手機原圖像素。

### 6. 整批 test（可選）

```bash
python3 scripts/visualize.py --category medicine
python3 scripts/evaluate.py --category medicine
```

`evaluate.py` 額外算 Image/Pixel AUROC、PRO，方便比較算法，**不是**另一套產線判定。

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

藥錠另有 `patchaoi/shape.py`：crop 成灰底橢圓後，用輪廓補「缺一塊 cosine 看不見」的 chip。名片 / 信用卡不要用這條。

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

```bash
python3 scripts/verify_contract.py
```

---

## 目錄

```text
patchaoi/
├── patchaoi/                 # 算法與 I/O
├── scripts/
│   ├── crop_medicine.py  # 藥錠去背（單張 --image 或整批）
│   ├── crop_credit_card.py
│   ├── build_bank.py
│   ├── detect.py
│   ├── visualize.py
│   ├── evaluate.py
│   ├── export_onnx.py
│   └── build_demo.py
├── configs/dinov3.yaml
├── cpp/
├── data/custom/
└── outputs/
```

---

## C++ 部署

需要 Homebrew：`cmake`、`opencv`、`onnxruntime`（C++ headers）。ONNX Runtime 的 `.dylib` 用專案 `.venv` 裡 pip 裝的那份。Python `detect` 的 region 清單 C++ 還沒做。

```bash
brew install cmake opencv onnxruntime   # 若尚未安裝

python3 scripts/export_onnx.py          # 已有 outputs/phase2/*.onnx 可跳過
cmake -S cpp -B cpp/build
cmake --build cpp/build -j4

./cpp/build/patchaoi_infer \
  --onnx outputs/phase2/dinov3_vits16_384.onnx \
  --bank outputs/phase1/bank/dinov3_medicine \
  --image data/custom/medicine/test/marker/IMG_1391_marker1.jpeg \
  --out outputs/phase2/vis/medicine_marker \
  --json outputs/phase2/vis/medicine_marker/result.json

# 藥錠缺角（與 patchaoi/shape.py 相同；預設關閉）
./cpp/build/patchaoi_infer \
  --onnx outputs/phase2/dinov3_vits16_384.onnx \
  --bank outputs/phase1/bank/dinov3_medicine \
  --image data/custom/medicine/test/missing/IMG_1395.jpeg \
  --shape \
  --out outputs/phase2/vis/medicine_chip \
  --json outputs/phase2/vis/medicine_chip/result.json

python3 scripts/verify_cpp_align.py
```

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
| 契約鎖定 | ✅ | tensor / preprocess / score 對齊 |
| 去背 / crop | ✅ | medicine（color / SAM）、credit_card |
| 建庫 + detect | ✅ | `--category`、Coreset、`scripts/detect.py` |
| heatmap / mask / region | ✅ | Python detect |
| 整批指標 | ✅ | AUROC / PRO / FPR / FNR |
| C++ ONNX | ✅ | `patchaoi_infer`（尚無 region 清單） |
| Demo | ✅ | 離線 HTML 看板 |

對照 backbone（可選）：

```bash
python3 scripts/build_bank.py --category medicine --backbone efficientnet
python3 scripts/evaluate.py --category medicine --backbone efficientnet
```

---

## 附錄：公開集驗收（MVTec AD）

開發時用來鎖管線，**不是**要檢的產品。

```bash
python3 scripts/download_mvtec.py --category metal_nut --category screw
python3 scripts/build_bank.py --dataset mvtec --category metal_nut
python3 scripts/visualize.py --dataset mvtec --category metal_nut
python3 scripts/evaluate.py --dataset mvtec --category metal_nut
```

設定檔 `configs/dinov3_mvtec.yaml` 只給這條附錄用。

---

## 已知限制

- 去背與建庫是分開的：crop 完必須重建 bank；bank 不會自己忽略桌子
- `crop_medicine.py` 不能拿去切名片；`color` 只適合木桌淺色藥，雜背景用 `--backend sam`
- `business_card` 還沒有 crop 腳本時，光照 / 構圖 / 背景一變，`max(anomaly_map)` 很容易打在空桌
- Few-shot 門檻是 5% FPR 近似，不是產線 KPI；用 train 圖校準會過緊
- C++ preprocess 無 PyTorch antialias，分數會有微小 drift；應同端建庫、同端推理
- region 清單只在 Python
