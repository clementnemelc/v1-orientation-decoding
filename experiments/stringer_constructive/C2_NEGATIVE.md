---
type: 結果報告
purpose: 在 C2 的正例接線上再加一層抑制性反例（C→D），會不會提升精度？
summary: |
  加抑制性反例（C→D）方向正確但增益只有 −0.079°（CI [−0.223, +0.064]）；選對 negative pairs 比 random（+0.319°）或 excitatory（+0.877°）好，但 C2 的正例接線（12.961°）已吃掉大部分資訊。
status: active
date: 2026-11-18
produced_by: ["[[c2_negative.py]]"]
cites: []
---
# C2 只用正例 vs 疊加反例（抑制性 C→D）

**日期**：2026-11-18
**程式**：`c2_negative.py`
**資料**：5 隻主分析動物、seeds 0–4、k=128、bin、time split、θ 沿用 stage-1；cosine、200 epochs、lr 1e-3。
**問題**：C2 的 256 條連線只用正例（偏好通道的兩側）；如果對「C 輸入與 D 輸出不同時出現」加抑制性連線，會不會提升精度？

---

## 1. 設計

- **Positive C2**：每個 neuron j → c−1、c+1，+1。
- **Negative selected**：對每個 output channel c，選 `N_NEG=8` 個 neuron，分數為
  \[
  P(\text{fire}\mid \text{target}\ne c)-P(\text{fire}\mid \text{target}=c)
  \]
  也就是「c 不是目標時特別常發火」的 neuron；加一條 **−1** 的抑制連線到 c。共 128 條 negative synapses。
- **Negative random**：每個 channel 隨機選 8 個 neuron，同样 −1（控制「選得對不對」）。
- **Negative selected but excitatory**：同一批 selected pairs，但 +1（控制「多 128 條突觸」本身）。
- 所有條件都重新初始化、同樣 200 epochs、同樣 cosine 損失。

## 2. 結果

| 條件 | MAE | Δ vs positive | 95% CI（5 隻動物） |
|---|---:|---:|---|
| Positive C2（256） | **12.961** | — | — |
| **+ negative selected（384）** | **12.881** | **−0.079** | [−0.223, +0.064] |
| + negative random（384） | 13.280 | +0.319 | [+0.146, +0.492] |
| + selected but excitatory（384） | 13.837 | +0.877 | [+0.688, +1.065] |

- **Negative selected 只降 0.079°**，CI 跨 0；沒有達到 1° 的實質改善。
- **選對 negative pairs 是重要的**：random negative +0.32°、excitatory +0.88°；negative selected 比這兩個好。
- 但 **「抑制 C→D」本身沒有把 C2 從 12.96 推到更低**；它只是避免像 random/excitatory 那樣變差。

## 3. 怎麼解讀

1. **方向是對的**：C 與 D 不同時出現的 pair，確實帶有「不該投 D」的資訊；選這些 pair 比隨機選好 0.4°，比加興奮性好 0.96°。
2. **但增益很小**：0.08°（CI 含 0），遠不到 1°；C2 的正例接線已經把大部分方向資訊吃掉了，negative 只做微調。
3. **壓抑的代價**：negative 連線會壓低 D 的 drive；如果 C 在正確 D trial 也發火，會傷正確 trial。selected 已經盡量避開，但仍有 trade-off。
4. **不是「反例越多越好」**：這裡只加 128 條（8/channel）；更多 negative 可能更壓抑，需另外測。
5. **和 C2+units 比較**：C2+16 units 13.04；positive-only 12.96；negative 12.88。negative 比 units 好一點，但差距在噪声級。

## 4. 限制

- `N_NEG=8` per channel（128 條）只是一個設定；沒有掃 4/16/32。
- negative 分數用 training 的條件發火率；沒有做 CV 選 pair 數。
- 5 隻動物、df=4；CI 很寬。
- 只測 cosine；softmax/量化未測。
- 所有 negative weights 都初始化 −1/fan-in，再訓練；訓練後可能變小或變正，沒有檢查。

## 5. 一句話

> **加抑制性反例（C→D）方向正確，但增益只有 −0.079°（CI [−0.223, +0.064]），沒有實質提升。** 選對 negative pairs 比 random（+0.32°）或 excitatory（+0.88°）好，但 C2 的正例接線已經吃掉大部分資訊；negative 只能微調，不能把 12.96° 推到更低。
