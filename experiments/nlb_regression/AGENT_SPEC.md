# AGENT SPEC — NLB MC_Maze 4-bit Velocity Regression with RCG

**版本**：v1.0  
**日期**：2026-11-07  
**對象**：負責實作與跑實驗的 agent  
**目的**：把「continuous velocity decoder → 4-bit output → thermometer input → RCG threshold netlist」做成可重現的實驗，量 RMSE、gates、synapses、depth、noise robustness。

---

## 0. 任務卡

### 你要做的事

1. 建立 `experiments/nlb_regression/` 的完整程式與測試。
2. 用 NLB MC_Maze small session 跑 E0–E8。
3. 產生 `results/` 的 JSON/CSV 與 `REPORT.md`。
4. 回報：通過/失敗的實驗、每個 variant 的 RMSE、gates/synapses/depth、與 BNN 的比較、遇到的規格歧義。

### 你不要做的事

- 不要改動判定標準來讓實驗通過。
- 不要用 val/test 資料做 feature selection、threshold、quantization range。
- 不要引入 GPU 依賴；CPU 可跑完。
- 不要把 sign surrogate 當成 velocity regression。
- 不要聲稱 RCG 一定優於 BNN；只報量測結果。

### Definition of Done

- [ ] `pytest experiments/nlb_regression/tests` 全綠
- [ ] E0–E8 全部產生結果（失敗也要記錄原因）
- [ ] `results/rcg_variant_a.json`、`rcg_variant_b.json` 有完整 metrics
- [ ] `REPORT.md` 有表格、失敗案例、限制
- [ ] 所有 RMSE 都有單位（mm/s）與 split 說明

---

## 1. 背景與目標

### 1.1 問題

給定 MC_Maze 的 spike counts 與 hand velocity：

1. 用 ridge（可選小型 ANN）建立 velocity decoder；
2. 把 velocity 量化成 4-bit（每軸 4 bits，共 8 output bits）；
3. 把 input features 用 thermometer encoding 轉成 binary；
4. 對每個 output bit 跑 RCG，得到 threshold netlist；
5. 量 velocity RMSE、gates/synapses/depth、與 BNN 的比較、noise/bit-flip 下的 RMSE。

### 1.2 與既有 `experiments/nlb/` 的差異

`experiments/nlb/` 是 **sign surrogate**（top-10 features、1024 rows、142 gates）。  
本計劃是 **multi-bit regression**：4-bit per axis、8 output bits、RMSE、noise。

---

## 2. 非目標

- 不做 closed-loop BCI 控制。
- 不做 online learning / drift adaptation。
- 不做 FPGA/ASIC 實作（只估 gates/synapses/depth，可選 latency proxy）。
- 不做臨床/動物實驗。
- 不追求 NLB leaderboard SOTA；重點是 compiler 與 hard metrics。

---

## 3. 固定規格（先鎖定，不要中途改）

### 3.1 資料

| 項目 | 值 |
|---|---|
| Dataset | NLB MC_Maze small（DANDI `000140`） |
| NWB | `sub-Jenkins_ses-small_desc-train_behavior+ecephys.nwb`（29,207,528 bytes） |
| 本機檔案 | `experiments/nlb_regression/data/mc_maze_small_train.nwb`（已存在，29,207,528 bytes） |
| 若本機缺失 | 下載：`https://api.dandiarchive.org/api/dandisets/000140/versions/draft/assets/7821971e-c6a4-4568-8773-1bfa205c13f8/download/` |
| Units | 142 |
| Trials | 100（75 train / 25 val） |
| Bin | 10 ms |
| Lags | 0–5 bins（0–50 ms） |
| Features | 142 × 6 = 852 |
| Target | `hand_vel` x/y，10 ms bin 平均 |

### 3.2 Input encoding

- Feature selection：**train-only**，top-K by max |ridge coef| across axes。
- Pilot：**K=4, L=4 ⇒ B=16**。
- Thermometer thresholds：train quantiles `[0.2, 0.4, 0.6, 0.8]`。
- Encode：

\[
b_{i,\ell}=1[x_i>\tau_{i,\ell}]
\]

- Valid code：monotone `0000 … 1111`。
- Invalid code（bit flip 造成）：decode 用 **count of ones**，映射到 `bin_means[k]`；這是 clamped decoder。
- `bin_means[k]`：train set 中落在第 k 個 interval 的 feature 平均值（k=0..L）。
- 若 B>16：先降 K 或 L；**pilot 硬上限 B≤16**。

### 3.3 Output encoding

- 每軸 4-bit uniform quantization。
- Range：train min/max per axis。
- Codebook：16 levels，decode 用 bin midpoint。
- 2 axes × 4 bits = **8 output bits**。
- 先算 **quantization floor RMSE**：用 train codebook 量化/解量化 true velocity，量 val RMSE。

### 3.4 兩個 label variants（都要跑）

| Variant | Label 來源 | 量的是 |
|---|---|---|
| **A：compile ridge** | 量化後的 **reduced ridge prediction**（只用 K 個 selected continuous features） | compiler fidelity |
| **B：direct regression** | 量化後的 **true velocity** | RCG 作為 decoder |

- Variant A 另外報 **full ridge (852 features)** 與 **reduced ridge (K features)** 的 float/int8 RMSE。
- Variant B 必須有 train/val split，不能在同一批 rows 上 fit/評。

#### 3.4.1 Variant A 的 RMSE 必須拆成兩個

Variant A 的 label 是 teacher：

\[
t_i = Q(\hat v^{red}_i)
\]

其中 \(\hat v^{red}\) 是 reduced ridge prediction，\(Q\) 是 4-bit quantization。  
RCG 的輸出 decode 成 \(\tilde v_i\) 後，必須分開報：

| 指標 | 定義 | 反映什麼 |
|---|---|---|
| **`rmse_A_vs_teacher`** | \(\mathrm{RMSE}(\tilde v_i,\ Q^{-1}(t_i))\) | **compressor/cover 誤差**；若 valid patterns 100% cover，理論上 = 0 |
| **`rmse_A_vs_true`** | \(\mathrm{RMSE}(\tilde v_i,\ v_i)\) | reduced ridge 誤差 + quantization floor + compressor 誤差 |
| `reduced_ridge_float` | \(\mathrm{RMSE}(\hat v^{red}_i,\ v_i)\) | ridge 本身誤差 |
| `reduced_ridge_int8` | \(\mathrm{RMSE}(\hat v^{red,int8}_i,\ v_i)\) | int8 量化誤差 |
| `quantization_floor` | \(\mathrm{RMSE}(Q^{-1}(Q(v_i)),\ v_i)\) | 4-bit output 的資訊下界 |

**報告時不能把 `rmse_A_vs_true` 全部歸因於 RCG。**  
RCG 的貢獻要用 `rmse_A_vs_teacher` 來衡量；`rmse_A_vs_true` 是端到端結果，主要成分是 reduced ridge + quantization floor。

#### 3.4.2 Variant B 的 RMSE

Variant B 的 teacher 是量化後的真實 velocity：

\[
t_i = Q(v_i)
\]

| 指標 | 定義 |
|---|---|
| **`rmse_B_vs_teacher`** | \(\mathrm{RMSE}(\tilde v_i,\ Q^{-1}(t_i))\)；理想上 = 0（若 valid cover 100%） |
| **`rmse_B_vs_true`** | \(\mathrm{RMSE}(\tilde v_i,\ v_i)\)；端到端 decoder RMSE |

#### 3.4.3 「一個 quantization step」的精確定義

每個軸的 codebook step：

\[
\text{step}_a=\frac{\max_a-\min_a}{2^{bits}-1}
\]

- `bits=4` → 分母 15。
- `step_a` 的單位是 mm/s，**per-axis**。
- `E4` 的 tolerance 以 **per-axis** 比較：

\[
\mathrm{rmse\_A\_vs\_teacher}_a \le \text{step}_a
\]

- 若是 vector RMSE，tolerance 是：

\[
\sqrt{\text{step}_x^2+\text{step}_y^2}
\]

**不要**把單一軸的 step 當成 vector RMSE 的 tolerance，也不要把 step 當成「全軸 RMSE 單位」。

- 若 RCG valid cover 100%，`rmse_*_vs_teacher` 應該是 **0**；1-step 只是 cube cap/近似 cover 的 fallback tolerance。
- `REPORT.md` 必須註明 step_x、step_y 與使用的 tolerance。

### 3.5 BNN baseline 公平性

| 模型 | Input | Output | 用途 |
|---|---|---|---|
| BNN-1 | continuous features | continuous velocity | upper bound |
| BNN-2 | 同樣的 B binary bits | 同樣的 8 output bits | 公平比較 |
| RCG-A/B | 同樣的 B binary bits | 8 output bits | 主角 |

- 同樣 train/val split、同樣 output codebook。
- BNN 若無法用 torch，記錄原因並用 quantized MLP fallback；不要假裝是 BNN。

### 3.6 Seeds / determinism

- `SEED=0`。
- Ridge / numpy deterministic。
- PyTorch：`torch.manual_seed(0)`、`torch.use_deterministic_algorithms(True)`（若可用）。
- 所有隨機抽樣（noise trials）用固定 seed。

---

## 4. Pipeline

```
NWB
 -> bin spikes / resample velocity / trial split          (data.py)
 -> train-only standardization + top-K selection         (features.py)
 -> thermometer encode / decode / valid mask              (encoding.py)
 -> ridge (full + reduced) / int8                         (decoder.py)
 -> 4-bit velocity codebook                               (quantize.py)
 -> Variant A/B labels                                    (rcg_regression.py)
 -> per-output-bit RCG netlist + verification             (rcg_regression.py)
 -> BNN-1/BNN-2 baselines                                 (bnn_baseline.py)
 -> noise / bit-flip curves                               (noise.py)
 -> tables + Pareto + REPORT                              (evaluate.py)
```

---

## 5. 目錄結構

```
experiments/nlb_regression/
├── AGENT_SPEC.md          # 本文件
├── README.md
├── config.yaml
├── src/
│   ├── data.py
│   ├── features.py
│   ├── encoding.py
│   ├── decoder.py
│   ├── quantize.py
│   ├── rcg_regression.py
│   ├── bnn_baseline.py
│   ├── noise.py
│   └── evaluate.py
├── scripts/
│   ├── run_pipeline.py
│   ├── run_sweep.py
│   └── run_noise.py
├── tests/
│   ├── test_encoding.py
│   ├── test_quantize.py
│   └── test_rcg_cover.py
├── results/
└── REPORT.md
```

---

## 6. 每個檔案的要求

### 6.1 `config.yaml`

必須包含：

```yaml
seed: 0
dataset:
  nwb: /path/to/mc_maze_small_train.nwb
  bin_ms: 10
  lags: 6
  train_split: train
  val_split: val
features:
  selection: ridge_topk
  k: 4
  standardize: true
encoding:
  method: thermometer
  levels: 4
  thresholds: quantile
  quantiles: [0.2, 0.4, 0.6, 0.8]
  invalid: clamp
output:
  bits_per_axis: 4
  range: train_minmax
ridge:
  alphas: [1, 10, 100, 1000]
rcg:
  label_variants: [A, B]
  max_cubes: 20000
  milp_time_limit: 30
  max_bit_inputs: 16
bnn:
  enabled: true
  hidden: [64, 64]
  epochs: 100
  batch_size: 256
  lr: 0.001
noise:
  flip_probabilities: [0, 0.01, 0.02, 0.05, 0.1]
  trials: 100
```

### 6.2 `src/data.py`

函式：

```python
def load_session(path: str) -> dict:
    # returns:
    # {
    #   "spike_counts": np.ndarray [n_bins, n_units], float32,
    #   "velocity": np.ndarray [n_bins, 2], float32,
    #   "split": np.ndarray [n_bins], object ("train"/"val"/"none"),
    #   "meta": {...}
    # }
```

要求：

- 用 h5py 讀 `units/spike_times`、`units/spike_times_index`、`processing/behavior/hand_vel`、`intervals/trials`。
- 10 ms bins；velocity 用 `np.interp` 到 bin center。
- trial split 寫入 `split`；不在 trial 內的 bin 標 `none`。
- 快取 `results/dataset_cache.npz`；若存在且 config 相同，直接載入。

### 6.3 `src/features.py`

函式：

```python
def select_features(X_train, y_train, k: int, method: str = "ridge_topk") -> dict:
    # returns {"indices": [...], "mean": ..., "std": ...}

def transform(X, spec) -> np.ndarray:
    # standardize + select
```

要求：

- 只用 train rows 計算 mean/std 與 selection。
- Ridge top-K：先 fit 852-feature ridge，取 max |coef| 的 K 個 index。
- 可選 PCA；若使用，記錄 explained variance。

### 6.4 `src/encoding.py`

函式：

```python
def fit_thermometer(X_train_selected, levels: int, quantiles) -> dict:
    # thresholds [K, L], bin_means [K, L+1]

def encode(X, spec) -> np.ndarray:
    # [N, K*L] uint8

def decode(bits, spec) -> np.ndarray:
    # [N, K] float32; count ones -> bin_means

def valid_mask(bits, levels: int) -> np.ndarray:
    # [N] bool; monotone code
```

要求：

- Encode 只回 0/1 uint8。
- Decode 對 invalid code 用 count ones clamp。
- `valid_mask` 檢查每個 K-block 是否為單調 `0...01...1`。
- Reconstruction error：在 train/val 上量 `decode(encode(X))` 與 X 的 RMSE。

### 6.5 `src/decoder.py`

函式：

```python
def fit_ridge(X_train, y_train, alphas) -> dict:
    # {"alpha": best, "W": ..., "b": ..., "x_mean":..., "x_std":..., "y_mean":..., "y_std":...}

def predict(model, X) -> np.ndarray:
    # [N, 2] mm/s

def quantize_int8(model) -> dict:
    # per-axis scale, W_int, b_int
```

要求：

- Full ridge：852 features。
- Reduced ridge：K selected continuous features。
- Alpha 用 val RMSE 選。
- 報 float / int8 RMSE、R²、baseline std。
- 不得用 val 重新 fit。

### 6.6 `src/quantize.py`

函式：

```python
def fit_velocity_codebook(y_train, bits: int) -> dict:
    # per-axis min/max, levels, midpoints

def encode(y, codebook) -> np.ndarray:
    # [N, 2] uint8 codes

def decode(codes, codebook) -> np.ndarray:
    # [N, 2] float32 mm/s

def quantization_floor(y_val, codebook) -> dict:
    # RMSE x/y/all

def codebook_step(codebook) -> dict:
    # step_a = (max_a - min_a) / (2^bits - 1); per axis
```

要求：

- 4-bit default；可選 3-bit sweep。
- Range 只用 train。
- 報 quantization floor，作為 RCG 的 lower bound。
- 同時輸出 `step_x`、`step_y`；`REPORT.md` 必須註明這是 per-axis codebook spacing。

### 6.7 `src/rcg_regression.py`

函式：

```python
def make_truth_table(bits_train, labels, bit_index: int) -> dict:
    # unique encoded patterns + label; handle duplicates

def compile_bit(bits, labels, *, max_cubes, time_limit, max_inputs) -> dict:
    # maximal cubes, greedy/MILP cover, verify, gates/synapses/depth

def compile_all(bits_train, codes, variant: str, config) -> dict:
    # per output bit; total metrics; netlist JSON
```

要求：

- 輸入 \(B\) bits；若 \(B>max_inputs\)，直接報錯並要求降 K/L。
- Truth table：對每個 unique encoded pattern 取 label；若同一 pattern 有衝突 label，記錄衝突數並用多數/報錯。
- Cover：maximal cubes + greedy/MILP；若 MILP timeout，用 greedy 並標記。
- 驗證：所有 valid patterns 的 prediction 必須等於 label（coverage 100%）。
- 輸出每個 output bit 的 cubes、gates、synapses、depth（固定 3）。
- 重建 velocity：把 8 個 output bits 轉回 4-bit code，decode 成 velocity。
- **必須分開報**：
  - `rmse_vs_teacher`：RCG decode vs teacher decode（compressor/cover 誤差）；
  - `rmse_vs_true`：RCG decode vs true velocity（端到端）；
  - `step_x`、`step_y`：per-axis codebook spacing。
- 必須分 Variant A/B 兩個 JSON。

### 6.8 `src/bnn_baseline.py`

要求：

- BNN-1：continuous features → continuous velocity。
- BNN-2：binary bits → 8 output bits（sigmoid + threshold，或 straight-through）。
- 同樣 train/val、同樣 4-bit codebook。
- 報 RMSE、MAC/XNOR 估計、推論時間。
- 若 torch 不可用：記錄 `bnn_available=false`，用 quantized MLP fallback，並在報告中標明不是 BNN。

### 6.9 `src/noise.py`

要求：

- 對 encoded bits 做 bit flip：

\[
b' = b \oplus \text{Bernoulli}(p)
\]

- p ∈ `[0, 0.01, 0.02, 0.05, 0.1]`。
- 每個 p 跑 `trials=100`，固定 seed。
- Decode 用 clamp；量 RMSE mean/std。
- 可選：feature dropout（整個 K-block 設 0）、threshold jitter。
- 輸出 `noise_curve.json`。

### 6.10 `src/evaluate.py`

要求：

- 合併所有 JSON。
- 產生 `results/summary.csv`：

```
model,rmse_x,rmse_y,rmse_all,gates,synapses,neurons,depth,params,notes
```

- 產生 `REPORT.md` 表格與 Pareto 圖（matplotlib 可選）。
- 必須有：
  - float ridge / int8 ridge / reduced ridge；
  - quantization floor；
  - RCG-A / RCG-B；
  - BNN-1 / BNN-2；
  - noise curve 摘要。

### 6.11 `scripts/run_pipeline.py`

- 一鍵 E0–E5。
- CLI：

```bash
python experiments/nlb_regression/scripts/run_pipeline.py --config experiments/nlb_regression/config.yaml
```

- 支援 `--nwb` 覆寫。
- 失敗時印出明確錯誤，不要 silent fallback。

### 6.12 `scripts/run_sweep.py`

- K ∈ `[3,4,5]`、L ∈ `[3,4]`、bits ∈ `[3,4]`，但 \(K*L\le16\)。
- 寫 `results/sweep.csv`。
- 每個 setting 只跑 Variant A（除非時間允許 B）。

### 6.13 `scripts/run_noise.py`

- 跑 E7，寫 `noise_curve.json`。

### 6.14 `tests/`

- `test_encoding.py`：
  - thermometer round-trip；
  - invalid clamp；
  - `valid_mask` 正確。
- `test_quantize.py`：
  - 4-bit codebook 16 levels；
  - quantization floor 單調。
- `test_rcg_cover.py`：
  - 小 truth table（例如 3 inputs）cover 100%；
  - 衝突 label 會報錯。

---

## 7. 資料契約（JSON）

### `dataset_summary.json`

```json
{
  "nwb": "...",
  "n_units": 142,
  "n_bins": 29367,
  "n_train": 21536,
  "n_val": 7253,
  "bin_ms": 10,
  "lags": 6
}
```

### `encoding.json`

```json
{
  "k": 4,
  "levels": 4,
  "bits": 16,
  "selected_indices": [130, 556, 414, 272],
  "quantiles": [0.2, 0.4, 0.6, 0.8],
  "reconstruction_rmse": 0.0,
  "valid_ratio_train": 0.0,
  "valid_ratio_val": 0.0
}
```

### `ridge_baseline.json`

```json
{
  "alpha": 1000,
  "full": {"rmse_float": {...}, "rmse_int8": {...}},
  "reduced": {"rmse_float": {...}, "rmse_int8": {...}},
  "r2": {...},
  "baseline_std": {...}
}
```

### `quantization.json`

```json
{
  "bits": 4,
  "ranges": [[min_x,max_x],[min_y,max_y]],
  "floor_rmse": {"x":..., "y":..., "all":...}
}
```

### `rcg_variant_a.json` / `rcg_variant_b.json`

```json
{
  "variant": "A",
  "bits": 16,
  "label_source": "quantized_reduced_ridge",
  "per_output_bit": [
    {"bit": 0, "cubes": 0, "gates": 0, "cube_fan_in": 0, "covered": true}
  ],
  "total": {
    "gates": 0,
    "synapses": 0,
    "neurons": 0,
    "depth": 3,
    "T": 3
  },
  "rmse_vs_teacher": {"x":..., "y":..., "all":...},
  "rmse_vs_true": {"x":..., "y":..., "all":...},
  "step": {"x":..., "y":...},
  "valid_accuracy": 1.0,
  "conflicts": 0,
  "milp_timeouts": 0
}
```

- `rmse_vs_teacher`：compressor/cover 誤差；valid cover 100% 時應為 0。
- `rmse_vs_true`：端到端；包含 reduced ridge + quantization floor + compressor。
- `step`：`(max-min)/(2^bits-1)` per axis。
- Variant B 的 `label_source` 是 `quantized_true_velocity`；`rmse_vs_teacher` 是 relative to `Q(v)`。

### `noise_curve.json`

```json
{
  "variant": "A",
  "points": [
    {"p": 0.0, "rmse_mean":..., "rmse_std":...}
  ]
}
```

---

## 8. 實驗與驗收

| ID | 實驗 | 驗收 |
|---|---|---|
| E0 | Data / split / cache | 142 units、100 trials、train/val 數正確 |
| E1 | Quantization floor | 4-bit floor RMSE 有值；3-bit 可選 |
| E2 | Encoding fidelity | reconstruction RMSE 與 valid ratio 有值 |
| E3 | Ridge / int8 | full + reduced；int8 與 float 差距 < 5% |
| E4 | RCG Variant A | valid patterns 100% covered；`rmse_A_vs_teacher` 每軸 ≤ `step_a`（exact cover 應為 0）；`rmse_A_vs_true` 分開報，不作為 compiler 驗收 |
| E5 | RCG Variant B | RMSE 有值；與 BNN-2 比較 |
| E6 | BNN-1/2 | RMSE 有值；若不可用，記錄原因 |
| E7 | Noise / bit-flip | p 增加時 RMSE 單調不降；無 NaN |
| E8 | Sweep | K/L/bits 的 Pareto；\(B\le16\) |

### 失敗也要記錄

- 若 RCG cube 爆炸、MILP timeout、BNN 不可用、RMSE 比 baseline 差：
  - 寫入 `results/failures.json`；
  - 在 `REPORT.md` 的「失敗案例」說明；
  - 不要刪掉失敗結果。

---

## 9. Metrics 定義

### RMSE

\[
\text{RMSE}_a=\sqrt{\frac{1}{N}\sum_i(\hat v_{i,a}-v_{i,a})^2}
\]

\[
\text{RMSE}_{all}=\sqrt{\frac{1}{N}\sum_i\sum_a(\hat v_{i,a}-v_{i,a})^2}
\]

單位：mm/s。

### Quantization floor

用 train codebook 編碼/解碼 **true val velocity**，量 RMSE。  
這是 4-bit output 的下界。

### Gates / synapses / depth

- gates：threshold gates 總數（cube + OR）。
- synapses：所有 gate 的 fan-in 總和。
- neurons：input + gates。
- depth：netlist 最長路徑層數。
- T：depth + 1（若無 delay alignment）。

### Noise

- p：每個 bit 獨立翻轉機率。
- 每個 p 跑 100 trials，報 mean/std RMSE。

---

## 10. 實作規則

1. **No leakage**：feature selection、standardization、thermometer thresholds、velocity range 全部只用 train。
2. **Determinism**：seed 0；排序穩定；JSON 键排序。
3. **Fail loud**：資料缺失、維度不符、B>16、label 衝突，直接報錯。
4. **不要 silent fallback**：MILP timeout 要標記；BNN 不可用要標記。
5. **Cache**：dataset cache 要包含 config hash；config 變更就重算。
6. **測試**：encoding/quantize/RCG cover 必須有單元測試。
7. **報告**：所有數字都要有單位與 split。

---

## 11. 風險與 fallback

| 風險 | 徵兆 | Fallback |
|---|---|---|
| RCG cube 爆炸 | cubes > max_cubes | 降 K/L、B≤12；或 greedy + fan-in limit |
| MILP timeout | 超過 time_limit | 用 greedy，標記 timeout |
| Label 衝突 | 同一 pattern 多個 label | 報錯；檢查 encoding/quantization |
| Invalid pattern 太多 | valid ratio < 0.8 | 檢查 bit flip 或 encode bug |
| RCG Variant B 很差 | RMSE > BNN-2 + 50% | 分析 encoding loss vs cover loss；增加 L/K |
| BNN 不可用 | 沒有 torch | quantized MLP fallback；標記 |
| Ridge RMSE 太差 | R² < 0.1 | 改 5 ms bins、smoothing、更多 lags |

---

## 12. 時程

| 週 | 工作 |
|---|---|
| 1 | data.py、config、dataset cache；E0 |
| 2 | features.py、encoding.py、tests；E1–E2 |
| 3 | decoder.py、quantize.py；E3 |
| 4 | RCG pilot（K=4,L=4,B=16，單軸）；E4 |
| 5 | RCG-A/B 完整；E5 |
| 6 | BNN baseline；E6 |
| 7 | noise / bit-flip；E7 |
| 8 | sweep / Pareto；E8 |
| 9 | REPORT、失敗案例、限制 |

---

## 13. `REPORT.md` 模板

```markdown
# MC_Maze 4-bit Velocity Regression with RCG

## 0. 結果摘要
| model | RMSE x | RMSE y | RMSE all | gates | synapses | depth |
...

## 1. 資料與前處理
...

## 2. Quantization floor
...

## 3. Input encoding
...

## 4. Ridge baselines
...

## 5. RCG Variant A（compile ridge）
...

## 6. RCG Variant B（direct regression）
...

## 7. BNN baseline
...

## 8. Noise / bit-flip
...

## 9. Sweep / Pareto
...

## 10. 失敗案例
...

## 11. 限制
...

## 12. 重現
```bash
python experiments/nlb_regression/scripts/run_pipeline.py --config ...
```
```

---

## 14. Quick start

```bash
# 1. 資料（已存在；若缺失才下載）
NWB=experiments/nlb_regression/data/mc_maze_small_train.nwb
# curl -L -o "$NWB" \
#   "https://api.dandiarchive.org/api/dandisets/000140/versions/draft/assets/7821971e-c6a4-4568-8773-1bfa205c13f8/download/"

# 2. 安裝依賴
python -m pip install h5py numpy scipy pyyaml matplotlib
# optional: torch

# 3. 跑 pipeline
python experiments/nlb_regression/scripts/run_pipeline.py \
  --config experiments/nlb_regression/config.yaml \
  --nwb "$NWB"

# 4. 測試
python -m pytest experiments/nlb_regression/tests -q
```

---

## 15. 完成檢查清單

- [ ] `config.yaml` 與 `AGENT_SPEC.md` 一致
- [ ] E0–E8 都有結果或失敗記錄
- [ ] `results/rcg_variant_a.json` / `rcg_variant_b.json` 完整
- [ ] RCG valid coverage = 100%
- [ ] Quantization floor 有值
- [ ] BNN-2 公平比較有值（或標記不可用）
- [ ] Noise curve 有 mean/std
- [ ] `REPORT.md` 有表格、失敗案例、限制
- [ ] `pytest` 全綠
- [ ] 沒有使用 val 做 feature selection / threshold / range
