---
type: 結果報告
purpose: 讓 hidden unit 用 ridge 學權重（learned residual）再加上 gating，能不能把 C1 的 MAE 拉下來？
summary: |
  讓 hidden unit 學 ridge 權重再加 gating，C1 的 MAE 從 19.13 降到 19.02（−0.11°，5/5 動物，95% CI [−0.129, −0.091]）；單獨的 learned 或 gate 都不顯著。代價是 128 條 dense 權重，gate 只開 5–13% 的 trial。
status: active
date: 2026-11-18
produced_by: ["[[c1_causal_growth_learned.py]]"]
cites: []
---
# C1 causal test：learned residual unit + gating

**日期**：2026-11-18
**程式**：`c1_causal_growth_learned.py`
**資料**：Stringer 2019、5 隻動物、k=128、seeds 0–4、前半訓練／後半測試。
**選取**：fit（訓練半的 80%）學 weights；validation（20%）選 alpha/tau；test 完全沒碰。

---

## 1. 設計

對每個 animal/seed：

1. 在 fit 上找 miss rate 最高的通道 \(a\)。
2. 定義 residual：
   \[
   r_t = \mathbb{1}[\text{target}_t=a] - d_{t,a}
   \]
   也就是「這個 trial 應該投給 a 多少，實際投了多少」的差。
3. 用 **ridge regression（closed-form delta rule）** 在 128 個 input 上學 \(w\)：
   \[
   \hat r_t = w^\top x_t + b
   \]
4. 三個條件（alpha/tau 都在 validation 上選）：
   - **1 learned**：\(d_{t,a} \mathrel{+}= \alpha \hat r_t\)（所有 trial）。
   - **2 gate only**：\(d_{t,a} \mathrel{+}= \alpha \mathbb{1}[\hat r_t>\tau]\)（只在 predicted residual 大時加固定 boost）。
   - **1+2 learned+gate**：\(d_{t,a} \mathrel{+}= \alpha \hat r_t \mathbb{1}[\hat r_t>\tau]\)。
5. 用 test 的 circular MAE 評估。

---

## 2. 結果

| 動物 | baseline | 1 learned | 2 gate | 1+2 | Δ(1+2) |
|---|---:|---:|---:|---:|---:|
| GT1 | 16.54 | 16.52 | 16.56 | **16.41** | **−0.13** |
| GT2 | 19.88 | 19.84 | 19.85 | **19.77** | **−0.11** |
| GT3 | 18.36 | 18.14 | 18.24 | **18.25** | **−0.11** |
| TX39 | 18.95 | 18.87 | 18.89 | **18.84** | **−0.11** |
| TX40 | 21.94 | 21.85 | 21.86 | **21.85** | **−0.09** |
| **平均** | **19.13** | **19.04** | **19.08** | **19.02** | **−0.11** |

**配對（5 隻動物，df=4）**

| 條件 | Δ MAE | 95% CI | 判定 |
|---|---:|---|---|
| 1 learned | −0.090 | [−0.187, +0.006] | CI 含 0，未達顯著 |
| 2 gate | −0.053 | [−0.117, +0.012] | CI 含 0，未達顯著 |
| **1+2 learned+gate** | **−0.110** | **[−0.129, −0.091]** | **CI 不含 0，5/5 動物改善** |

- **1 和 2 單獨都不顯著**；**1+2 顯著**，但幅度很小（−0.11°，約 baseline 的 0.6%）。
- 5/5 動物都是負的（−0.09 到 −0.13），所以 CI 很窄。

---

## 3. 這個 hidden unit 長什麼樣

| 指標 | 數值 |
|---|---:|
| 輸入權重數 | 128（全滿，dense） |
| \(\|w\|_2\) | 0.35–0.46 |
| gate rate（test） | **5–13%** |
| alpha（1+2） | 0.9–4.0（常在 grid 上限 4） |
| tau（1+2） | 0–0.2 |

- 這是一個 **dense ridge unit**：用全部 128 個 input，不是 sparse/local；成本 129 條突觸。
- gate 只開 5–13% 的 trial；它把修正限制在「predicted residual 大」的少數 trial，避免傷正確 trial。
- alpha 常打到 grid 上限 4，表示最優 boost 可能更大；但也可能是 validation 在推邊界。

---

## 4. 為什麼只有 0.11°？

1. **只有一個 unit、只修一個通道**：C1 有 16 個通道，每個 channel 的 miss rate 都 ~0.8；修一個 channel 只能影響一小部分 trial。
2. **gate 只開 5–13%**：大部分 trial 沒有被修正；好處是不傷正確 trial，代價是效果有限。
3. **residual unit 的預測力有限**：\(\|w\|\) 只有 0.35–0.46；linear ridge 在 128 個 0/1 input 上能抓到的 residual 訊號不強。
4. **C1 的誤差是 near-miss、分散的**：單一 channel 的 bias 只能微調 population vector，不能解決整體的 variance。
5. **alpha 在邊界**：validation 選到 4.0，表示 boost 可能不夠或過度；沒有內點最優。

---

## 5. 與 top-k 版本的差別

| 版本 | 單元 | 權重 | gate | Δ miss | Δ over |
|---|---|---|---:|---:|---:|
| top-k=5 mean | 固定 1/k | 無 | 無 | +0.322 | +2.065 |
| top-k=10 conj | 固定 0/1 | 無 | h=1 | −0.034 | +1.505 |
| **learned+gate** | **ridge 128** | **學的** | **r_hat>tau** | **−0.110** | 未測試 |

- **學 weights 是關鍵**：固定 top-k 平均/0/1 沒有用；ridge 學出的方向讓 unit 有一點預測力。
- **gating 是關鍵**：沒有 gate 的 learned 版本只有 −0.09（CI 含 0）；加上 gate 後變 −0.11（CI 不含 0），且不傷正確 trial。
- 但代價是 **dense 128 權重**，不是原本想要的 sparse/local hidden unit。

---

## 6. 限制

- 只有 **一個 unit、一個 channel**；不是完整的 growth policy。
- Ridge 是 **closed-form、dense**，不是 local/sparse；與專案的 local-learning 前提有距離。
- alpha 常打到 grid 上限；需要更大的 grid 或正則化。
- 5 隻動物、df=4；效果很小（0.11°），不要過度宣稱。
- Over-excite 沒有在這個版本測試；先前的 over unit 顯示會傷正確 trial。
- 沒有 multiple-comparison 校正（三個條件）；1+2 的 CI 很窄，但仍應視為探索性。

---

## 7. 下一步

1. **多個 unit**：每個 miss channel 一個 unit（16 個），或迭代加 unit；看增益是否累積。
2. **Sparse learned unit**：用 L1／logistic 學 sparse weights，保持 k+1 的成本，而不是 dense 128。
3. **更大的 alpha grid**：確認 4.0 是邊界還是真的最優。
4. **把 gate 與 unit 分開訓練**：先用 logistic 學「這次會不會 miss」的 gate，再學 residual unit。
5. **Over unit 用 gating 重測**：只在 predicted over 且 margin 大時抑制，避免傷正確 trial。
6. **多 fold cross-fitting**：目前只有一個 80/20 split；用 5-fold 選 alpha/tau，降低變異。

---

## 8. 一句話

> 讓 hidden unit **學 weights**（ridge residual）加上 **gating**，C1 的 MAE 從 19.13 降到 19.02（−0.11°，5/5 動物，95% CI [−0.129, −0.091]）。方向是對的，但幅度很小：一個 dense unit 只修一個通道，且 gate 只開 5–13% 的 trial。
