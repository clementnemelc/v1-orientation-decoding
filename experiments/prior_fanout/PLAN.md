# 實驗計畫：建構式閾值網路落後，是先驗資訊不足還是扇出限制？

2026-11-11 寫。這份檔案自足：上下文壓縮後，依此檔開始實驗。實驗資料夾：`experiments/prior_fanout/`。

## 背景與假設

使用者的假設：建構式閾值網路（C1／C3）表現不佳，原因是**先驗資訊不充分**與**扇出限制**。

C1／C3 的建構（`experiments/stringer_constructive/stringer_constructive.py:108-161`）：

1. 訓練組 z-score，`z > θ` 二值化，θ ∈ {0, 0.5, 1.0} 由訓練組 CV 選。
2. 唯一的先驗：每個神經元的偏好方向 `ψ_j = ½·arg Σ_t s_jt e^{i2θ_t}`（`sc.wiring`）。
3. 量化到最近的通道（16 個，每 11.25°）。C1 連 1 條 +1，C3 再加相鄰兩條。
4. 讀出：每個通道的 drive 除以扇入，做族群向量（`sc.decode`；`threshold_limit.decode_weighted` 是帶正負號權重的版本）。

丟掉的資訊：調諧強度（向量長度）、基礎發放率、不發放的證據、調諧曲線形狀、神經元之間的共變。

既有證據（`experiments/threshold_limit/result_stage1.json`，單試次、k=128、5 隻動物）：C1 18.94°、C3 17.78°（相對 C1 −1.16° [−1.60, −0.72]）、C1± 21.07°、C-osi 16.33°（扇出 1，加調諧強度）、NB 11.66°（NB − C1 −7.28° [−8.24, −6.32]）、NB-q4 12.24°、LDA 11.02°（LDA − NB −0.64°，CI 跨 0）。NB 同時增加了資訊與扇出，兩者沒有分開。

## 共同規則（沿用專案與先前任務）

- 不改動任何既有程式或結果檔；新結果只寫到 `experiments/prior_fanout/`。
- 先讀相關程式；找不到對應程式或資料就停下來回報，不要另寫一套。
- 每個部分先把事前標準寫進 `experiments/prior_fanout/README.md` 並存檔，之後才執行。看到結果後才做的分析標為 forking path。
- 做不到或結果與預期不同，照實報告，不要調參直到「好看」。
- 措辭：不寫「閾值網路天生不行」「已證明足夠」「打平」「勝過梯度訓練」「STDP」。
- 每個部分完成後跑回歸測試：`python -m biointegrator.tests.smoke_engine_equivalence` 與 `python -m pytest -q -p no:cacheprovider`（從 repo 根目錄）。
- 不 commit，除非使用者要求。
- 直譯器：`python`（有 numpy、scipy、sklearn、matplotlib、pytest、torch 2.15.0+cu132）；跑會讀下載資料的腳本時加 `-I`。
- 資料（不要複製進 repo）：`data/stringer_single_trial`（`prepared/` 內有 `*_sresp.npy`、`*_theta.npy`）。
- 重用：`threshold_limit.py` 的 `condition_split`、`build`、`apply_model`、`nb_parameters`、`tuning_strength`、`decode_weighted`、`decode_posterior`、`channel_labels`、`init_worker`；`constructive_advantage` 的 `THETAS`、`pick_params`、`margin_test`、`holm`；`stringer_constructive` 的 `wiring`、`encode`、`fit_scaler`、`random_ids`。Windows 主控台是 GBK，**print 不要用「µ」等非 GBK 字元**。

## 第 1 部分：先驗資訊 × 扇出格點（閉式，不用梯度）

### 設定

同 `threshold_limit` 第 1 階段：6 隻動物（主判定 5 隻：GT2、GT3、TX38、TX39、TX40；GT1 只描述）、k=128、seed 0–9、時間前半訓練、後半測試、只用訓練組 z-score。每個方法的 θ 由訓練組內 5 折連續 CV 選（每隻動物在 10 個 seed 上平均，同第 1 階段）。

### 格點（9 格；粗體為新增）

| 先驗資訊＼每個神經元的扇出 | 1 | 3 | 16 |
|---|---|---|---|
| D：只有偏好方向 ψ_j | C1（既有） | C3（既有） | **D16**：`w_jc = cos 2(φ_c − ψ_j)`，有正有負 |
| S：偏好方向 ＋ 調諧強度 r_j | **S1**：`r_j` 放在最近的通道 | **S3**：`r_j` 放在最近通道與左右相鄰通道 | **S16**：`w_jc = r_j · cos 2(φ_c − ψ_j)` |
| F：完整邊際分布（NB） | **F-top1**：每個神經元只保留置中後絕對值最大的 1 個通道 log-odds | **F-top3**：保留最大的 3 個 | NB（既有） |

- `r_j` = `threshold_limit.tuning_strength`（偏好方向向量長度 ÷ 發放次數），連續值，不量化。既有的 C-osi（`r_j` 四分位轉成 1–4）一併列出，作為 S1 的量化版。
- D、S 兩列用 `decode_weighted`（drive 除以 Σ|w|，再做族群向量）。
- F 列：log-odds `ℓ_jc` 先逐神經元減去自己 16 個通道的平均（神經元發放時對所有通道加同一常數，不改變後驗），再保留絕對值最大的 k 個，其餘設 0；偏置（含不發放的證據與類別先驗）保持完整；用 `decode_posterior` 讀出。
- 全部用浮點權重（主問題是資訊，不是精度）。另列 q4 版本（對稱 −7…+7）作描述。
- 不跑引擎（不進主判定；D16、S16、F 列是浮點權重）。

### 事前標準

以動物為單位（df=4），每隻動物先在 seed 上平均，配對 t 95% CI。

- **扇出效應**（3 個）：每一列 `MAE(列, 扇出 1) − MAE(列, 扇出 16)`。
- **資訊效應**（3 個）：每一欄 `MAE(D, 欄) − MAE(F, 欄)`。
- 這 6 個對 0 雙尾檢定，做 Holm。調整後 p < 0.05 且 CI 不含 0：**有效應**；其餘：**未定**。
- **哪個因素較大**：平均扇出效應 = 3 列扇出效應的平均；平均資訊效應 = 3 欄資訊效應的平均。對兩者的配對差 `平均資訊效應 − 平均扇出效應` 做 95% CI：下界 > 0 → **先驗資訊不足是較大的原因**；上界 < 0 → **扇出限制是較大的原因**；跨 0 → **兩者相當或無法區分**。
- 描述：每一格的突觸數（非零權重）與權重位元（浮點 32、q4 4），疊到任務 4 的帕累托圖（`experiments/threshold_limit/pareto/result.json` 的點）。

### 產出

`experiments/prior_fanout/`：`prior_fanout.py`（`--selfcheck`、`--data-dir`、`--workers`）、`result_part1.json`、`result_part1.csv`、`fig_prior_fanout.png`（3×3 熱圖或分組點圖，標 MAE 與 CI）、`fig_pareto_prior.png`、`README.md`（做法、事前標準、結果、局限）。

自檢至少要有：C1、C3、NB 重現第 1 階段的測試 MAE（≤ 1e-6）；D16 在 ψ 恰為通道中心時，權重最大值落在該通道；F-top16 等於 NB；top-k 只改權重、不改偏置。

## 第 2 部分：把同樣的先驗資訊餵給其他模型，是否也帶來提升？（第 1 部分完成後才做）

**repo 裡沒有 CNN。** 這批資料上做過的其他模型：R、Rb（ridge）、LDA、F2（T-QAT 等單層梯度閾值網路）、F3（代理梯度隱藏層）、T-delta、T-3f（局部規則）。校準資料上另有剪枝的 BPTT SNN（P，`experiments/constructive_vs_pruning/`）。開始第 2 部分前先向使用者確認「CNN」指的是不是這些模型；若使用者指的是另外的模型而 repo 裡沒有，停下來回報。

**現在先固定、之後不得依第 1 部分的結果改變的部分**：

- 先驗的內容：第 1 部分的三種資訊層級 D、S、F，都只用訓練組計算。
- 兩種餵法：
  1. **初始化**（單層、可訓練的模型：F2 的 T-QAT、T-delta、T-3f）：在模型自己的輸入線上算出先驗權重作為初值（F：NB 置中 log-odds；D、S：cos 形權重），再照原設定訓練。T-3f 只能用正權重，先驗權重截到 ≥ 0 後線性縮放到它原本的初值範圍 U(0.3, 0.6)。
  2. **輸入加權**（ridge R、Rb、LDA、F3）：每個神經元的輸入乘上它的調諧強度 r_j（S 層級的先驗），再照原流程選參與擬合。
- 每個模型比較「有先驗 vs 無先驗」，同一組超參數格點、同一種選參方式；完整訓練組與訓練減半（`threshold_limit` 第 5 階段的 half 條件）各做一次。
- 判定：每個（模型、餵法、訓練量）一個比較，以動物為單位配對，Holm 校正；調整後 p < 0.05 且 CI 上界 < 0 → **先驗帶來提升**；CI 下界 > 0 → **先驗變差**；其餘 **未定**。

第 2 部分開始前，把操作化細節（每個模型的格點、epoch、seed、產出檔名）補進 README 的事前段落並存檔，再執行。
