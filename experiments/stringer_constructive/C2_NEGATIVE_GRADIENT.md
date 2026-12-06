---
type: 結果報告
purpose: 把 negative 版本再訓練到收斂或 fine-tune，抑制性反例的增益會不會變大？
summary: |
  再套用梯度訓練也沒改變結論：200 epochs −0.079°、收斂 −0.081°、fine-tune −0.091°，三者都只有 0.08–0.09°；positive-only 12.961° 已接近這個接線的上限。
status: active
date: 2026-11-18
produced_by: ["[[c2_negative_gradient.py]]"]
cites: []
---
# C2 + 抑制性反例：再套用梯度訓練（200 / 收斂 / fine-tune）

**日期**：2026-11-18　**程式**：`c2_negative_gradient.py`
**資料**：5 隻主分析動物、seeds 0–4、k=128、bin、time split、θ stage-1；cosine、lr 1e-3。
**negative**：每 channel 選 8 個「target≠c 時特別常發火」的 neuron，接 −1；共 128 條。

---

## 1. 條件

- **pos200**：positive C2（256），200 epochs。
- **neg200**：positive + negative（384），200 epochs。
- **posconv / negconv**：同條件，訓練到 training loss 收斂（50-epoch 相對下降 <0.1%，上限 3000）。
- **ft**：先訓 positive 200 epochs，再加 negative（−1），全部 fine-tune 200 epochs。

## 2. 結果

| 條件 | MAE | Δ vs pos200 | 95% CI |
|---|---:|---:|---|
| pos200 | **12.961** | — | — |
| neg200 | 12.881 | **−0.079** | [−0.223, +0.064] |
| posconv | 12.984 | +0.023 | — |
| **negconv** | **12.880** | **−0.081** | **[−0.140, −0.023]** |
| **ft** | **12.869** | **−0.091** | **[−0.138, −0.045]** |

- **200 epochs**：−0.079°，CI 含 0。
- **收斂**：−0.081°，CI 不含 0，但只有 0.08°。
- **fine-tune**：−0.091°，CI 不含 0，只有 0.09°。
- positive-only 訓練到收斂反而稍差（12.984 vs 12.961），是輕微過擬合。

## 3. 怎麼解讀

1. **梯度訓練沒有改變結論**：200 epochs、收斂、fine-tune 三種都只給 **0.08–0.09°**；從統計上看「不為 0」，但遠不到 1° 的實質改善。
2. **negative 的方向是對的**：選對 negative pairs 比 random（+0.32°）或 excitatory（+0.88°）好；但 C2 的正例接線已經把大部分方向資訊吃掉。
3. **fine-tune 比 joint 好一點點**（12.869 vs 12.881），但差距 0.01°，沒有實際意義。
4. **positive-only 已接近這個接線的上限**：再多 128 條抑制連線、再訓練到收斂，都只動 0.1°。
5. **這不是「梯度訓練不夠」**：三種訓練長度都試了，negative 的增益就是這麼小。

## 4. 限制

- `N_NEG=8` per channel（128 條）；沒有掃 4/16/32。
- negative pairs 用 training 條件發火率選，沒有 CV。
- 5 隻動物、df=4；CI 很寬。
- 只測 cosine；softmax/量化未測。
- 收斂判準是 training loss，不是測試；沒有用測試選 epoch。

## 5. 一句話

> **再套用梯度訓練（200 epochs、收斂、fine-tune）後，negative 抑制連線的增益只有 −0.08 到 −0.09°（CI 不含 0，但遠小於 1°）。** 方向正確，但 C2 正例接線已接近上限；negative 只能微調，不能帶來實質提升。
