---
type: 結果報告
purpose: 把 top-k 錯誤 trial 的輸入神經元（b）接到單一輸出通道（a）的 additive bias，會不會改善 C1 的 MAE？
summary: |
  沒有改善：miss 單元 mean 版 +0.322°（CI 跨 0）、conj 版 −0.035°，over 單元則顯著變差（+2.065°、+1.715°）。k 增加到 10 也一樣（k=10 conj≥5 的 miss −0.034°），問題在怎麼接線與 gating，不在取幾個 input。
status: active
date: 2026-11-18
produced_by: ["[[c1_causal_growth.py]]", "[[c1_causal_growth_conj.py]]"]
cites: []
---
# C1 的 causal test：把 top-k 的 b 接到 a，會不會變好？

**日期**：2026-11-18
**程式**：`c1_causal_growth.py`（mean feature）、`c1_causal_growth_conj.py`（conjunction feature）
**資料**：Stringer 2019、5 隻動物、k=128、seeds 0–4、前半訓練／後半測試。
**選取**：只用訓練半（80% fit / 20% validation）選 channel、top-k inputs、weight；測試半完全沒碰。

---

## 1. 實驗設計

對每個 animal/seed：

1. 用 C1 的 wiring 與 drive，算 training 的 target/pred。
2. 在 fit 上找：
   - **miss channel \(a_m\)**：miss rate 最高的通道。
   - **over channel \(a_o\)**：over rate（margin > 0.2）最高的通道。
3. 在 fit 的 miss/over trials 上，取 top-k=5 的 input（by lift），得到 \(b_m\)、\(b_o\)。
4. Hidden unit 特徵 \(h_t\)：
   - **mean**：\(h_t=\frac1k\sum_{j\in b}x_{tj}\)（soft conjunction）。
   - **conj**：\(h_t=1[\sum_{j\in b}x_{tj}\ge 3]\)（硬 conjunction）。
5. 把 \(w_m h_t\) 加到 channel \(a_m\) 的 drive；把 \(w_o h_t\) 加到 \(a_o\)（w_o ≤ 0）。
6. \(w\) 在 validation 上選（miss: 0…2 或 0…4；over: −2…0 或 −4…0）。
7. 測試半評估 baseline / +miss / +over / +both 的 circular MAE。

---

## 2. 結果（mean feature）

| 動物 | baseline | +miss | +over | +both |
|---|---:|---:|---:|---:|
| GT1 | 16.54 | 16.54 | 20.59 | 20.59 |
| GT2 | 19.88 | 19.93 | 21.56 | 21.34 |
| GT3 | 18.36 | 18.32 | 18.77 | 19.02 |
| TX39 | 18.95 | 19.66 | 22.13 | 23.12 |
| TX40 | 21.94 | 22.84 | 22.95 | 23.41 |
| **平均** | **19.13** | **19.45** | **21.20** | **21.50** |

配對（5 隻動物，df=4）：
- **miss**：+0.322°，95% CI [−0.231, +0.875] → **沒有改善**。
- **over**：+2.065°，95% CI [+0.185, +3.944] → **顯著變差**。
- **both**：+2.363°，95% CI [+0.342, +4.384] → **變差**。

## 3. 結果（conjunction feature）

| 動物 | baseline | +miss | +over | +both |
|---|---:|---:|---:|---:|
| GT1 | 16.54 | 16.54 | 19.47 | 19.47 |
| GT2 | 19.88 | 19.84 | 21.50 | 21.43 |
| GT3 | 18.36 | 18.21 | 19.08 | 18.95 |
| TX39 | 18.95 | 18.91 | 21.57 | 21.52 |
| TX40 | 21.94 | 21.98 | 22.63 | 22.63 |
| **平均** | **19.13** | **19.09** | **20.85** | **20.80** |

配對：
- **miss**：−0.035°，95% CI [−0.125, +0.055] → **幾乎為零**（3 隻小改善、2 隻小變差）。
- **over**：+1.715°，95% CI [+0.423, +3.007] → **顯著變差**。
- **both**：+1.664°，95% CI [+0.343, +2.985] → **變差**。

## 3b. top-k=10 的敏感度（回應「資料很稀疏」）

直覺是對的：每個 miss trial 的 active input 只有 **18.5–32.6 / 128**，top-5 只覆蓋 **1.6–2.5** 個，top-10 覆蓋 **3.0–4.7** 個。資料確實稀疏；top-10 讓覆蓋加倍。

但 causal test 沒有變好：

| 設定 | Δ miss [95% CI] | Δ over | Δ both |
|---|---:|---:|---:|
| k=5, mean | +0.322 [−0.231, +0.875] | +2.065 | +2.363 |
| k=10, mean | +0.557 [−0.150, +1.263] | +1.864 | +2.400 |
| k=5, conj (≥3) | −0.035 [−0.125, +0.055] | +1.715 | +1.664 |
| k=10, conj (≥5) | **−0.034 [−0.070, +0.001]** | +1.505 | +1.469 |
| k=10, conj (≥3) | +0.819 [+0.038, +1.601] | +4.659 | +5.264 |

**覆蓋率**

| 設定 | active count（miss trial） | top-k 中發火的數量 |
|---|---:|---:|
| k=5 | 18.5–32.6 / 128 | 1.6–2.5 / 5 |
| k=10 | 18.5–32.6 / 128 | 3.0–4.7 / 10 |

- **k=10 的 conj(≥5) 幾乎不亮**：平均覆蓋 3.0–4.7 < 5，所以多數 miss trial 的 hidden unit 是 0；−0.034° 的「改善」只是少數 trial 的噪聲。
- **k=10 的 conj(≥3) 會亮，但變差**（miss +0.819°、over +4.659°）：覆蓋變大，但特徵不 specific，抑制/加權反而傷正確 trial。
- **k 不是瓶頸**：k=5 → 10 讓覆蓋加倍，卻沒有帶來可用的改善；問題在「怎麼接」與「怎麼 gating」，不是「取幾個 b」。

---

## 4. 結論：這個接法**沒有**改善 C1

- **Miss unit**：mean 版沒效；conjunction 版平均 −0.035°，CI 跨 0；最多只是噪声級的小變動。
- **Over unit**：兩個版本都**顯著變差**（+1.7 到 +2.1°）。抑制「最常 over 的通道」會把它在**正確 trial** 上也壓掉。
- **Both**：更差。
- **k=10 也一樣**：k=10 conj(≥5) 的 miss −0.034°，CI 上界 +0.001，實質為零；over 仍 +1.5°；k=10 conj(≥3) 更差（+0.819° / +4.659°）。**增加 k 沒有解決問題**。

這是**負面結果**，而且是可重現的：不是統計算錯，而是「top-k b → 單一通道 additive bias」這個 wiring 太粗糙。

---

## 5. 為什麼失敗

1. **單一通道的 bias 太粗**：C1 的誤差多是 **near-miss**（偏 1–2 格），需要微調 population vector；把一個通道的 drive 加一個純量，會同時影響**所有** trial，包括正確的 trial。
2. **top-k 特徵不是 error-specific**：top-k 是用 lift 選的，但這些 input 在正確 trial 也會發火；hidden unit 無法區分「這次是 miss」和「這次是正確」。
3. **Over unit 沒有 gating**：抑制 \(a_o\) 時，test 時不知道 target；當 \(a_o\) 剛好是正確通道時，unit 會把它壓掉，所以 over unit 一定傷正確 trial。
4. **Validation 選 w 不穩**：20% validation 太小；w 常落在 grid 邊界（0 或 ±2/±4），表示特徵與誤差的關係很弱或單調。
5. **C1 的錯誤不是「少數 input 沒接上」**：target channel 的 drive 低，常是因為 active neurons 的偏好通道分散；只補 top-k 的活動，未必能把 vector 拉回 target。
6. **Hidden unit 沒有學**：mean/conjunction 的輸入權重是固定的（1/k 或 0/1）， output weight 只有一個純量；這不是一個有 credit assignment 的 hidden neuron。

---

## 6. 下一步（如果要做成）

1. **讓 hidden unit 學 input weights**：用 delta rule／logistic 在 fit 的 error trials 上學 \(w_j\)，而不是固定 top-k 平均；目標是「預測 target=a」或「預測這次會 miss」。
2. **把 hidden unit 接到所有 output**：不是只加到 \(a\)，而是讓它成為 readout 的一個新特徵，讓 16 個通道共享；這樣不會只推一個通道。
3. **加 gating**：hidden unit 只在「pattern 出現且 target 可能為 a」時才啟動；例如用一個小 classifier 的機率當 gate，而不是硬加 bias。
4. **用 cross-fitting 選 unit**：多折 CV 選 \(a,b,w\)，只有 validation 改善超過門檻才加入；避免 20% val 的噪聲。
5. **Over unit 先不做**：over 事件少（每通道 2–6%），且抑制正確 trial 的風險高；先專注 miss。
6. **改目標**：用 soft target／population vector loss，而不是「單一通道 drive」；C1 的錯誤是角度誤差，不是單一 channel 的 binary 錯誤。

---

## 7. 一句話

> 統計上可以找到 (a,b)，但「top-k b → 單一通道加 bias」的 causal test **沒有改善** C1；miss 單元平均 0，over 單元顯著變差。k=5 或 10 都一樣：問題不在「哪些 input 發火」或「取幾個」，而在**怎麼把 b 接到 a（credit assignment／gating）**。
