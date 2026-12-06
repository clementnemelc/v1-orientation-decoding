---
type: 結果報告
purpose: C1 的錯誤在輸出通道 a 與輸入神經元 b 上的統計結構是什麼，能不能直接給出 hidden unit 的接線候選？
summary: |
  miss 是主要錯誤（每通道 0.803–0.876），over 只 2–6%；channel accuracy 16.1%，錯誤多半落在相鄰 1–2 格（平均 2.46 格 ≈ 27.7°）。因此可以先長 miss 單元（~84% trial、lift 0.3–0.5），每個單元 k+1 條突觸（k=5 → 6 條）。
status: active
date: 2026-11-18
produced_by: ["[[c1_error_stats.py]]"]
cites: []
---
# C1 錯誤統計：輸出神經元 (a) × 輸入神經元 (b)

**日期**：2026-11-18　**程式**：`experiments/stringer_constructive/c1_error_stats.py`
**資料**：Stringer 2019 prepared sresp；5 隻動物；k=128；seeds 0–4；前半訓練／後半測試；stage-1 θ。
**輸出**：`result_c1_error_stats.json`

---

## 1. 這份統計回答什麼

對每個 **error trial**：

- **a**：哪個輸出通道錯了。
  - **miss**：target channel \(c^*\) 沒有贏（target 輸給別人的通道）。
  - **over-excite**：某個非 target 通道 \(a\) 贏了，而且領先 target 超過 margin（預設 0.2）。
- **b**：哪些輸入神經元在這些 error trial 上發火。
  - 對每個 output a 與 sign（miss/over），算每個 input 的發火率，扣掉 baseline，取 top-k（預設 5）。

**這就是 hidden unit 的接線候選**：把 top-k 的 b 接到 a；miss 用 +1（興奮），over 用 −1（抑制）。

---

## 2. 定義與門檻

| 項目 | 定義 |
|---|---|
| target channel \(c^*\) | `round(θ / 11.25) mod 16` |
| predicted channel | `argmax_c drive_c` |
| drive | fan-in 歸一化後的通道活動（0–1） |
| miss | \(c^* \ne \hat c\)（target 沒有贏） |
| over-excite | \(\hat c = a \ne c^*\) 且 \(drive_a - drive_{c^*} > 0.2\) |
| b 的排名 | `fire_rate_error − fire_rate_base`（lift） |

> 用 **winner-based** 定義，不用絕對 drive 門檻。原因：drive 0.5 的絕對門檻會把 90% trial 都判成錯誤（見 §6），沒有鑑別力。

---

## 3. 整體結果

| 動物 | miss rate | over rate（per trial，至少一個 wrong winner） | error rate |
|---|---:|---:|---:|
| GT1 | 0.835 | 0.500 | 0.835 |
| GT2 | 0.854 | 0.579 | 0.854 |
| GT3 | 0.809 | 0.444 | 0.809 |
| TX39 | 0.843 | 0.525 | 0.843 |
| TX40 | 0.846 | 0.496 | 0.846 |

- **miss 是主要錯誤**：target channel 有 80–88% 的 trial 沒有贏。
- **over-excite（per trial）** 44–58%：因為 15 個非 target 通道中，只要有一個贏就算；但**特定通道**的 over rate 低很多（下一節）。

## 4. 每個輸出通道的錯誤率

| channel | miss rate | over rate（特定通道） |
|---:|---:|---:|
| 0 | 0.803 | 0.034 |
| 1 | 0.849 | 0.039 |
| 2 | 0.810 | 0.056 |
| 3 | 0.824 | 0.042 |
| 4 | 0.812 | 0.035 |
| 5 | 0.824 | 0.039 |
| 6 | 0.839 | 0.025 |
| 7 | 0.846 | 0.022 |
| 8 | 0.850 | 0.025 |
| 9 | 0.853 | 0.021 |
| 10 | 0.846 | 0.035 |
| 11 | 0.834 | 0.035 |
| 12 | 0.828 | 0.030 |
| 13 | 0.856 | 0.030 |
| 14 | 0.855 | 0.042 |
| 15 | **0.876** | 0.034 |

- **最常 miss**：channel 15（0.876）、13（0.856）、14（0.855）、9（0.853）。
- **最常 over**：channel 2（0.056）、3（0.042）、14（0.042）、1（0.039）。
- 特定通道的 over rate 只有 **2–6%**（非 target trial 中），接近隨機（1/15 ≈ 6.7%）；over 不是集中的，而是分散在 15 個通道。

---

## 5. 錯誤的幾何：多數是「鄰居」

把 target channel 與 predicted channel 的圓形距離（0–8）平均：

| 距離 | 比例 |
|---:|---:|
| 0（正確） | **16.1%** |
| 1 格（11.25°） | **27.4%** |
| 2 格（22.5°） | **18.5%** |
| 3 格（33.75°） | 11.5% |
| 4 格（45°） | 7.9% |
| ≥5 格 | 18.6% |

- 平均距離 **2.46 格 ≈ 27.7°**。
- C1 的 channel accuracy 只有 **16.1%**（chance 6.25%），但錯誤多半落在**相鄰 1–2 格**；population vector 的連續角度 MAE 19.13°，比 channel 距離好，是因為角度在通道內插值。
- 這解釋了為什麼 miss 率很高、但角度 MAE 沒有到 27°：**near-miss 佔多數**。

---

## 6. 為什麼不用絕對 drive 門檻

用 `--tau 0.5` 的絕對門檻，5 隻動物的 error rate 都 ~90–93%，miss/over 幾乎全部 trial 都成立；這是因為 16 通道的 drive 在 0–1 之間，0.5 對「單一通道是否活躍」太嚴格。**winner-based** 比較適合「哪個輸出 neuron 錯了」這個問題。

---

## 7. (a, b) 候選：top-5 input neurons

以下是每隻動物 **seed 0** 中，miss rate 最高的通道，對應的 top-5 input（subset index、original neuron ID、error 發火率 vs baseline）：

| 動物 | output a | top-5 b（subset index / original ID / error rate vs base） |
|---|---|---|
| GT1 | 8 | 38/id5978 0.71 vs 0.21；69/id11079 0.59 vs 0.22；1/id187 0.49 vs 0.13；103/id18314 0.61 vs 0.30；56/id8941 0.56 vs 0.25 |
| GT2 | 9 | 102/id13866 0.60 vs 0.26；14/id1801 0.51 vs 0.19；40/id4639 0.47 vs 0.15；26/id2947 0.44 vs 0.14；76/id9976 0.53 vs 0.26 |
| GT3 | 15 | 123/id13758 0.39 vs 0.10；23/id3110 0.39 vs 0.14；17/id2792 0.38 vs 0.17；5/id746 0.42 vs 0.22；120/id13206 0.36 vs 0.16 |
| TX39 | 14 | 104/id16285 0.55 vs 0.23；23/id2888 0.43 vs 0.13；124/id18189 0.48 vs 0.19；58/id9601 0.53 vs 0.28；10/id1201 0.59 vs 0.36 |
| TX40 | 11 | 120/id22111 0.51 vs 0.24；61/id10984 0.38 vs 0.14；7/id1613 0.43 vs 0.20；116/id21605 0.34 vs 0.15；115/id21350 0.29 vs 0.10 |

對 over-excite 的通道，top-5 也有明顯 lift，但事件數少很多（每通道 ~2–6% 非 target trial），所以 top-k 的變異較大。

---

## 8. 一個具體 error trial

GT1、seed 0、test 1595：

- true = 118.5°，target channel = 11。
- pred channel = 5；target drive = **0.0**，channel 5 drive = **1.0**（max_wrong）。
- active = 46 / 128；active subset 包含 5、6、14、16、…、126。
- 這是典型的 **miss + over**：channel 11 完全沒有拿到票（target drive 0），channel 5 100% 贏。

若要在這個 trial 補 hidden unit：
- **Miss(a=11)**：從「target=11 但 pred≠11」的 trial 中選 top-k inputs（例如 GT1 的 38、69、1、103、56），接 excitatory 到 channel 11。
- **Over(a=5)**：從「pred=5 但 target≠5」的 trial 中選 top-k inputs，接 inhibitory 到 channel 5。

---

## 9. 可行性結論

**可以統計，而且直接給出 hidden unit 的 (a,b) 接線候選。**

- **Miss 單元**：事件多（~84% trial），top-k inputs 的 lift 很大（0.3–0.5），適合先做。
- **Over 單元**：特定通道的事件少（~2–6%），top-k 的變異大；建議用 margin 或 soft residual 再過濾，不要對每個 over 事件都長單元。
- **建議的生長順序**：先補 miss（excitatory），再補 over（inhibitory）；每個 output 最多 1–2 個 unit，避免 16 通道 × 多單元爆炸。
- **成本**：每個 hidden unit 接 k 條 input + 1 條 output = k+1 條突觸；k=5 → 6 條。

## 10. 限制

- Channel accuracy 只有 16.1%；用 winner 定義會讓 miss 主導，over 被稀釋。
- top-k 是 **per seed** 的 subset index；不同 seed 的 128 子集不同，跨 seed 要按 original neuron ID 聚合（目前報告的是 seed 0 範例）。
- margin 0.2 是任意門檻；腳本支援 `--margin`，可做敏感度。
- 尚未做 causal test：接上 hidden unit 後是否真的降低 MAE，需要下一步的 growth 實驗。
