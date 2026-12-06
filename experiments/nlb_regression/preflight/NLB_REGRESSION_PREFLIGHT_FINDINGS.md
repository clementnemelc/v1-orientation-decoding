---
type: 結果報告
purpose: "`AGENT_SPEC.md` 的固定規格與驗收假設，在真實資料上是否成立？"
summary: |
  規格預設 pilot 在完美 RCG 下仍打不贏「永遠預測平均值」（199.94 對 197.54）；換掉編碼與 label 規則後天花板逼近 ridge（182.62 對 179.26），且可編譯成 61 cubes／69 gates／593 synapses，但 §6.7 的多數投票讓成本 +43%（182.62 → 261.41）。
status: active
date: 2026-11-07
produced_by: ["[[search_encoder.py]]", "[[check_compilable.py]]"]
cites: []
---
# NLB Regression — Preflight Findings

**日期**：2026-11-07
**範圍**：`AGENT_SPEC.md` v1.0 的 §3（固定規格）與 §8（驗收）在真實資料上是否成立
**資料**：`data/mc_maze_small_train.nwb`（142 units / 100 trials / 75 train·25 val / 10 ms bin / lag 0–5）
**Split**：train 21,536 bins、val 7,253 bins；所有 fit（mean/std、ridge、PCA/PLS、門檻、codebook）只用 train
**單位**：所有 RMSE 為 mm/s；`all` = `sqrt(mean over rows and axes)`（規格 §9）

---

## 0. 結論

1. **規格預設的 pilot（K=4, L=4, B=16）在完美 RCG 下仍然打不贏「永遠預測平均值」。**
   encoder 塌陷成 11–12 種 pattern，`rmse_all` 最佳 199.94；而「預測平均值」是 197.54。

2. **換掉編碼與 label 規則後，天花板可以逼近 ridge：182.62 vs 179.26（+1.9%）。**
   而且這份 truth table **可以被現有 cube 引擎編譯**：61 cubes / 69 gates / 593 synapses，
   8 個 output bit 全部 100% cover、0 spurious。

3. **成本幾乎全部來自規格自己的兩個決定，不是 RCG：**
   - 二值化本身只花 **+1.9%**；
   - §6.7 的「逐 bit 多數投票」花 **+43%**（182.62 → 261.41），
     比二值化貴 23 倍，還把結果推回「預測平均值」以下。

4. **`B ≤ 16` 是錯的不變量。** 真正的合法輸入空間是 (L+1)^K，不是 2^B。
   K=4,L=4 → 625；K=3,L=5 → 216。這個空間大小決定 cube 覆蓋成本，
   而 2^B − (L+1)^K 全是 don't-care（本例 32,768 個裡有 32,552 個）。

---

## 1. 參考線（val，7,253 bins）

| 模型 | RMSE x | RMSE y | RMSE all |
|---|---:|---:|---:|
| 永遠預測平均值（baseline std） | 141.20 | 138.15 | 197.54 |
| 4-bit quantization floor | 22.52 | 38.53 | — |
| reduced ridge（K=4 連續特徵） | 138.57 | 137.69 | 195.35 |
| **full ridge（852 連續特徵）** | **126.28** | **127.22** | **179.26** |

`step_x = 135.33`、`step_y = 118.03` mm/s（per-axis codebook spacing，§3.4.3）。
vector tolerance `sqrt(step_x² + step_y²) = 179.57` mm/s。

---

## 2. 缺口一：quantile 門檻整組塌陷

`probe_encoder_collapse.py` 的輸出：

```
feature 0: thresholds=[0.0, 0.0, 0.0, 0.0] distinct=1 <-- COLLAPSED
feature 1: thresholds=[0.0, 0.0, 0.0, 0.0] distinct=1 <-- COLLAPSED
feature 2: thresholds=[0.0, 0.0, 0.0, 0.0] distinct=1 <-- COLLAPSED
feature 3: thresholds=[0.0, 0.0, 0.0, 0.0] distinct=1 <-- COLLAPSED
```

原因：被選中的 unit 有 98.8%–99.4% 的 10 ms bin 是 0 次放電
（`n_unique=2`、`{0: 21404, 1: 132}`）。任何低於 0.99 的分位數都等於 0。

而且選特徵的準則本身把問題放大：`top-K by max|coef|` 選中的是
**稀疏、高槓桿**的 unit，而二值化正好抹掉這種優勢。實測選出的 4 個 index
（`col = lag×142 + unit`）是：

- col 130 = unit 130, lag 0；col 272 = unit 130, lag 1
- col 734 = unit 24, lag 5；col 592 = unit 24, lag 4

**K=4 其實只有 2 個獨立 unit**（各自取相鄰兩 lag）。放電率 0.6% 與 1.2%。

後果：有效位元數 `log2(#patterns)` = 3.46，不是 16。§11 擔心的 cube 爆炸永遠不會發生，
E4 會「完美通過」而什麼都沒測到。

---

## 3. 缺口二：label 不是輸入的函數

`make_truth_table`（§6.7）的前提是「同一 pattern → 同一 label」。實測不成立：

| 編碼 | 合法空間 | 實際 pattern 數 | Variant B 的衝突率 |
|---|---:|---:|---:|
| unit_raw K=4 L=4（規格預設） | 625 | 11–12 | 9/12 patterns |
| PCA K=4 L=4 | 625 | 622 | 2,111 / 4,976 (bit,pattern) = **42.4%** |

Variant B 的 teacher 是 Q(v)，速度連續。例：pattern 0 佔 20,796 rows，
其中 vx std = 142.3、vy std = 131.0 mm/s。這個 within-pattern 變異
對任何確定性 Boolean 函數都是不可約的。

因此 §3.4.2 的「`rmse_B_vs_teacher` 理想上 = 0」在數學上不可能；
實測該值是 143.35 / 140.32。

---

## 4. 缺口三：多數投票會抹平回歸訊號

`search_encoder.py` 同時量兩種 label 規則（294 組配置）：

- **ideal**：每個 pattern 發一個「最接近該 pattern 條件平均速度」的 4-bit code。
  條件平均是 pattern 的函數，所以 RCG 原理上可實作。
- **spec_rule**：§6.7 的逐 bit 多數投票。

逐 bit 多數之所以崩壞：4-bit code 的每個 bit 是該分布的一個門檻切分，
對近似單峰、以 0 為中心的分布，多數 bit 會把 code 推回**中間碼**，
也就是把預測值推回平均值。這正是實測結果：

| 配置 | ideal `all` | spec_rule `all` |
|---|---:|---:|
| pls_smooth K=3 L=5 B=15 | **182.62** | 261.41 |
| pca_smooth K=6 L=2 B=12 | 183.69 | 253.14 |
| pca_raw K=4 L=2 B=8 | 191.34 | 199.95 |
| unit_raw K=4 L=4 B=16（規格預設） | 199.94 | 201.84 |
| 參考：永遠預測平均值 | — | 197.54 |
| 參考：full ridge | 179.26 | — |

**全 294 組裡，spec_rule 的最佳值是 199.95 —— 比「預測平均值」還差。**

---

## 5. 成本分解

以最佳配置 pls_smooth（K=3, L=5, B=15；215 patterns / 216 合法碼）為基準：

| 步驟 | RMSE all | 相對 ridge |
|---|---:|---:|
| full ridge（852 連續特徵） | 179.26 | — |
| **＋ 二值化（16-bit code 表示條件平均）** | **182.62** | **+3.36 (+1.9%)** |
| **＋ 規格的多數投票規則** | **261.41** | **+82.15 (+45.8%)** |
| 對照：規格預設設定 ideal | 199.94 | +20.68 (+11.5%) |
| 對照：永遠預測平均值 | 197.54 | +18.28 (+10.2%) |

**二值化的代價只有 1.9%；規格自己的 label 規則才是主要損失，而且它讓整個方法退化到平均值以下。**

---

## 6. 可編譯性：最佳配置真的編得出來

`check_compilable.py`，pls_smooth K=3 L=5：

```
確立域 = 216 個合法碼（32,768 個 binary pattern 中有 32,552 個是 don't-care）
bit0: |E|=186 maximal=33 selected=26 cover_ok=True spurious=0 uncovered=0
bit1: |E|=201 maximal=40 selected=19 cover_ok=True spurious=0 uncovered=0
bit2: |E|=207 maximal=33 selected=17 cover_ok=True spurious=0 uncovered=0
bit3: |E|=  8 maximal= 4 selected= 3 cover_ok=True spurious=0 uncovered=0
bit4: |E|= 31 maximal=27 selected=14 cover_ok=True spurious=0 uncovered=0
bit5: |E|= 32 maximal=12 selected= 4 cover_ok=True spurious=0 uncovered=0
bit6: |E|= 35 maximal= 7 selected= 5 cover_ok=True spurious=0 uncovered=0
bit7: |E|=180 maximal=24 selected=17 cover_ok=True spurious=0 uncovered=0

netlist: unique_cubes=61 selected_total=105 gates=69 synapses=593 depth=3
```

| 指標 | 值 |
|---|---:|
| unique cubes | 61 |
| gates（cube + 8 OR） | 69 |
| synapses | 593 |
| depth | 3（結構值：input → cube → OR；**未用 `critical_path` 量測**） |
| valid cover | 8/8 bits 100% |
| spurious（覆蓋到 OFF-set） | 0 |
| val RMSE | x=124.91 y=133.23 all=182.62 |
| val unseen pattern rows | 0 / 7,253 |

值得注意的是 gates=69 **比既有的 sign surrogate（142 gates）還小**，
因為合法空間只有 216 個，32,552 個 don't-care 讓 cube 可以長得很大。
這說明「B≤16 會 cube 爆炸」是誤判：爆炸的來源是 pattern 空間大小，
不是 bit 數。

---

## 7. 建議的規格修訂

| # | 原條文 | 建議 |
|---|---|---|
| R1 | §3.2 thermometer 套在選中的單元 count 上 | 特徵必須是**連續投影**（train-only PLS 或 PCA）＋ 50 ms 因果平滑；不得用稀疏單元 count。`encoding.json` 必須記 `eff_bits = log2(#distinct patterns)` |
| R2 | §3.2 `K=4, L=4 ⇒ B=16` pilot | 改成掃 `(L+1)^K`（合法碼空間）與 don't-care 比例；`B≤16` 不是有效的不變量。實測最佳是 K=3, L=5（216 碼）而非 K=4, L=4 |
| R3 | §6.7「衝突用多數投票」 | 回歸任務改用「**pattern 條件平均速度的量化碼**」當 label。多數投票只保留給純布林任務（sign surrogate） |
| R4 | §3.4.2「`rmse_B_vs_teacher` 理想上 = 0」 | teacher 必須定義在 pattern 粒度（`Q(condition mean)`）；以 per-row `Q(v)` 定義時它永遠不是 0，會誤導成實作失敗 |
| R5 | §8 E4 tolerance = 1 step（135.33 / 118.03） | 實測 Variant A 的 teacher 誤差是 3.18 / 1.39，1 step 寬鬆 42–85 倍、無鑑別力。改成「≤ 5% of step」或相對 reduced ridge |
| R6 | §9 depth | 用 `biointegrator.structure.graph.critical_path` 量測，或明確標為結構常數。`rcg_alu4.py` 等 5 支腳本目前把 depth 寫死 |
| R7 | §6.7 `max_cubes` | 保留，但 MILP cover 必須改 sparse（dense 在 |E|=32k、cubes=20k 時需 5.2 GB） |
| R8 | Variant B 的期望值 | 以 182.62（ideal compressor）為參考而非「應為 0」；若用多數投票則不要報 Variant B —— 它必然低於基準 |

---

## 8. 限制與未解問題

1. **`182.62` 是 val 上 294 組配置的最佳值**，含 selection bias。真正 held-out 數字會更高。所有 fit 都在 train，但 (constructor, K, L) 是在 val 上選的（與 §6.5 用 val 選 alpha 一致），須在報告中註明。
2. **只驗證了 cover 與邏輯一致性**，沒有把 netlist 丟進 `biointegrator` 的 SNN engine 回放。`Task.evaluate` 在 216 patterns 上應可行，但未做。
3. **unseen pattern 的泛化行為未測**：本次 val 的 7,253 列全部落在已見 pattern 上（unseen=0），所以「cube 覆蓋到沒見過的合法碼時輸出什麼」沒有被驗證。cube 會覆蓋整個子立方體，等於隱含最近鄰外插，需要專門設計實驗。
4. **y 軸仍是弱點**：最佳 ideal 配置 y=133.23 vs ridge 127.22。PCA 版更差（140.98）。若要收斂，需 per-axis 的投影（PLS1 ×2）或非對稱 codebook。
5. **depth 只有結構值**，未量測；`T` 也因此不能主張。
6. **沒有 BNN baseline**（環境無 torch），所以 §3.5 的公平比較仍未做。
7. 本輪未動 `src/`、`config.yaml`、`tests/`、E0–E8 —— 那些取決於 R1–R8 是否被接受。

---

## 9. 重現

```powershell
$PY = "python"   # 有 numpy/scipy/h5py
cd experiments/nlb_regression/preflight

& $PY probe_encoder_collapse.py    # 門檻塌陷證據（~10 s）
& $PY probe_encoder_schemes.py     # 5 種門檻方案的 pattern 數與天花板（~10 s）
& $PY probe_pca_scaling.py         # PCA 622 patterns + 衝突率 + MILP 記憶體（~10 s）
& $PY search_encoder.py            # 7 constructors × 42 (K,L) = 294 組（~40 s）
& $PY check_compilable.py          # 編譯驗證（~5 s）
```

輸出：`encoder_search_result.{json,csv}`（294 列，機器可讀）、
`compilable_check_result.json`（per-bit gates/synapses/cover）。
