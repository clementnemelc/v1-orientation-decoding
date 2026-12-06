---
type: 結果報告
purpose: 先把 C2 base 訓練好、再長 16 個 unit，還有沒有額外增益？
summary: |
  先訓練 C2 base（12.96°）再長 16 個 unit 得到 12.95°（Δ −0.01，95% CI [−0.13, +0.11]），joint fine-tune 12.99° 反而略差；一旦 base 的 256 條 synapses 訓練好，hidden units 幾乎不改變輸出。
status: active
date: 2026-11-18
produced_by: ["[[c2_base_then_units.py]]"]
cites: []
---
# 先訓練 C2 base，再長 16 個 unit

**日期**：2026-11-18
**程式**：`c2_base_then_units.py`
**動物**：GT2、GT3、TX38、TX39、TX40　**seeds**：0–4　**每階段 200 epochs**

---

## 1. 三階段

1. **Base only**：訓練 C2 的 256 條 base synapses（200 epochs）→ `Wb`。
2. **Base frozen + 16 units**：在 `Wb` 上長 16 個 unit，只訓練 unit（200 epochs）。
3. **Joint fine-tune**：base + 16 units 一起再訓練 200 epochs。

## 2. 結果

| 動物 | base only | +16 units（frozen base） | joint | Δ(units) | Δ(joint) |
|---|---:|---:|---:|---:|---:|
| GT2 | 13.47 | 13.30 | 13.32 | −0.17 | −0.15 |
| GT3 | 12.07 | 12.14 | 12.18 | +0.08 | +0.11 |
| TX38 | 11.04 | 11.08 | 11.12 | +0.04 | +0.08 |
| TX39 | 12.82 | 12.78 | 12.81 | −0.04 | −0.01 |
| TX40 | 15.41 | 15.46 | 15.52 | +0.05 | +0.11 |
| **平均** | **12.96** | **12.95** | **12.99** | **−0.01** | **+0.03** |

- **+16 units**：Δ = **−0.009°**，95% CI **[−0.132, +0.114]** → **完全沒有改善**。
- **Joint fine-tune**：Δ = **+0.029°**，95% CI **[−0.110, +0.168]** → 稍微變差（不顯著）。
- 5 隻動物中 2 隻小改善、3 隻小變差；幅度都 ≤0.17°。

## 3. 和所有版本並列

| 模型 | 可訓練參數 | MAE |
|---|---:|---:|
| C2 baseline（固定） | 0 | 18.06 |
| **Base only（256）** | **256** | **12.96** |
| **Base → +16 units** | 256 + 2,080 | **12.95** |
| Base → +16 units → joint | 2,336 | 12.99 |
| C2 + 16 units（fixed base） | 2,080 | 13.04 |
| From scratch（16 units） | 2,080 | 13.04 |
| Rb | 258 | 12.42 |
| B-G | — | 11.10 |

- **Base only 12.96** 已經和「base + 16 units」的 12.95 一樣；多 2,080 個參數沒有換到 accuracy。
- Base → units 的 12.95 也比 fixed-base + units 的 13.04 好，但差距只有 0.09°。

## 4. 怎麼解讀

1. **Hidden units 是多餘的**：一旦 base 的 256 條 synapses 被訓練好，16 個 unit 幾乎不改變輸出（Δ −0.01°）。
2. **之前的 units 是在補「未訓練的 base」**：fixed-base + units 的 13.04，是把 base 的錯誤交給 units 補；直接訓練 base 的 256 條 weights 就夠了，而且參數少 8 倍。
3. **C2 的價值在接線結構**：這 256 條 synapses 的位置（每個 neuron 接到 c−1、c+1）是有效的 prior；weights 需要學，但不需要額外的 hidden layer。
4. **這不是「不同 local optimum」**：base-only 和 base+units 的終點幾乎一樣；units 沒有帶來新的解，只是多餘的參數。
5. **成本**：base only 256 params / 144 neurons / ~1 KB；base+units 2,336 params / 2,320 synapses / ~9 KB；效果一樣。

## 5. 限制

- 只訓練原本的 256 條 base synapses（mask）；結構固定。
- 200 epochs per stage、full-batch Adam、cosine loss；沒有 early stopping。
- Units 是在 base 訓練後才長；不是同時長。
- 5 隻動物、df=4；CI 很窄但仍是 5 隻。
- 沒有 bias；沒有 weight decay 在 base delta 上（只有 1e-4 L2）。
- 沒有測 C1/C3 的 base → units 版本。

## 6. 一句話

> **先訓練 C2 base（12.96°），再長 16 個 unit，結果是 12.95°（Δ −0.01，95% CI [−0.13, +0.11]）——完全沒有改善。** 一旦 base 的 256 條 synapses 被訓練好，hidden units 就是多餘的；C2 的價值在接線結構，不在額外的隱藏層。
