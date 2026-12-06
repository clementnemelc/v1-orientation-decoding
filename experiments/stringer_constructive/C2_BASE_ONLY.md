---
type: 結果報告
purpose: 只訓練 C2 的 256 條 base synapses（不加 hidden unit）能到多準——C2 的價值在接線結構還是初始權重？
summary: |
  只訓練 C2 的 256 條 base synapses、不加 hidden unit，MAE 從 18.06 降到 12.96（−5.10°，5/5，95% CI [−5.59, −4.60]），比加 16 個 unit（13.04）還略好，參數少 8 倍；base 權重移動約 82% 但結構不變。
status: active
date: 2026-11-18
produced_by: ["[[c2_train_base_only.py]]"]
cites: []
---
# 只訓練 C2 base（256 條 synapses），不長隱藏層

**日期**：2026-11-18
**程式**：`c2_train_base_only.py`
**動物**：GT2、GT3、TX38、TX39、TX40　**seeds**：0–4　**epochs**：200
**模型**：C2 的 128×16 有效權重（256 個非零），只訓練這 256 條 synapses；**沒有 hidden unit**。

---

## 1. 結果

| 動物 | C2 baseline（固定） | 只訓練 base | Δ | 有 16 units（frozen base） | base 相對移動 |
|---|---:|---:|---:|---:|---:|
| GT2 | 18.85 | **13.47** | −5.38 | 13.37 | 81.4% |
| GT3 | 17.33 | **12.07** | −5.26 | 12.31 | 87.9% |
| TX38 | 15.45 | **11.04** | −4.41 | 11.09 | 81.7% |
| TX39 | 18.13 | **12.82** | −5.31 | 12.92 | 81.2% |
| TX40 | 20.53 | **15.41** | −5.12 | 15.49 | 81.2% |
| **平均** | **18.06** | **12.96** | **−5.10** | **13.04** | **81.9%** |

- 95% CI：**[−5.589, −4.604]**；5/5 動物大幅改善。
- **只訓練 256 條 base synapses，就達到 12.96°**；比加 16 個 unit（13.04）還略好。
- base weights 移動了 ~82%（相對 norm），但結構（哪 256 條 synapses）不變。

## 2. 和所有版本並列

| 模型 | 可訓練參數 | MAE | Δ vs C2 | 備註 |
|---|---:|---:|---:|---|
| C2 baseline | 0（固定） | 18.06 | — | 建構式 wiring |
| **只訓練 C2 base** | **256** | **12.96** | **−5.10** | **沒有 hidden unit** |
| C2 + 16 units（frozen base） | 2,080 | 13.04 | −5.02 | 2,320 synapses |
| C2 + 16 units（unfrozen base） | 2,336 | 12.99 | −5.07 | 2,320 synapses |
| From scratch（16 units） | 2,080 | 13.04 | −5.02 | 2,048 synapses |
| Rb | 258 | 12.42 | −5.64 | 線性 baseline |
| B-G | — | 11.10 | −6.96 | 二元梯度 |
| R | 258 | 10.78 | −7.28 | 浮點線性 |
| F3 | — | 10.00 | −8.06 | 梯度 hidden |
| CNN | 16.8k–34.2k | 9.06 | −9.00 | 全梯度 |

- **256 條 base synapses 就打平/略勝 2,080 個 unit 參數**；hidden units 幾乎是多餘的。
- 12.96° 已接近 Rb 的 12.42°，但還是比 Rb/B-G 差。

## 3. 這代表什麼

1. **C2 的價值在「接線結構」，不在「初始權重」**：這 256 條 synapses 的**位置**（每個 neuron 接到 c−1、c+1）是有用的先驗；把它們的權重從 1/fan-in 開始訓練，就能到 12.96。
2. **Hidden units 是多餘的**：base 本身有足夠 capacity；加 16 個 unit 只是增加 2,048 個參數，沒有帶來 accuracy。
3. **之前的「初始化沒幫助」要重新解讀**：不是 C2 結構沒用，而是 **C2 的初始權重（1/fan-in）不是好的初始化**；給同樣的 256 條接線自由訓練，它很強。
4. **建構式 vs 梯度的問題**：這不是「不同 local optimum」；這是「**固定權重 vs 訓練權重**」的差別。C2 的 connectivity 是 prior，weights 需要學。
5. **成本**：256 個 trainable weights、144 neurons（128 input + 16 output）、~1 KB；比 16 units 的 2,080 params / 2,320 synapses 小 8 倍，效果還略好。

## 4. 限制

- 只訓練**原本的 256 條 synapses**（mask），不是 dense 128×16；結構固定。
- 200 epochs、full-batch Adam、cosine loss；沒有 early stopping 或 lr schedule。
- 5 隻動物、df=4；CI 很窄但仍是 5 隻。
- Base 移動 ~82%；沒有 weight decay 在 delta 上（只有 1e-4 L2），可能有一部分是過擬合，但 test 大幅改善。
- 沒有 bias；加 bias 可能再好一點，但不在這次測試。
- 沒有和 C1/C3 的 base-only 版本比較。

## 5. 一句話

> **只訓練 C2 base 的 256 條 synapses、不加任何 hidden unit，MAE 從 18.06 降到 12.96（−5.10°，5/5，95% CI [−5.59, −4.60]）**；這比加 16 個 unit（13.04）還略好，參數少 8 倍。C2 的價值在**接線結構**，不在初始權重；hidden units 在這個設定下是多餘的。
