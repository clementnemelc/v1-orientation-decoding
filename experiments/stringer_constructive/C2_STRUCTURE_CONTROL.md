---
type: 結果報告
purpose: C2 base 的 12.96° 是「接線結構」的功勞，還是隨便 256 條 synapses 都能到？
summary: |
  在舊初始化（1/fan-in + delta）下 C2 structured 12.96°、random 15.49°、shuffled 15.43°，C2 分別好 2.53° 與 2.46°（5/5）；但這個結構優勢依賴初始化，下一輪重新初始化後不再成立。
status: superseded
date: 2026-11-18
produced_by: ["[[c2_base_random.py]]", "[[c2_base_shuffle.py]]"]
cites: []
---
# C2 結構對照：隨機位置與打亂位置

**日期**：2026-11-18
**程式**：`c2_base_random.py`、`c2_base_shuffle.py`
**問題**：C2 base 的 12.96° 是「接線結構」的功勞，還是隨便 256 條 synapses 都能到？
**設計**：同樣 256 條 synapses、同樣 fan-in 歸一化、同樣 200 epochs、同樣 cosine loss。

---

## 1. 兩個對照

| 對照 | 接線方式 | 保留什麼 | 破壞什麼 |
|---|---|---|---|
| **C2 structured** | 每個 neuron → 偏好通道 c 的 c−1、c+1 | 鄰居關係 | — |
| **Random** | 每個 neuron → 2 個隨機通道 | 突觸總數 256 | 鄰居關係、fan-in 分布 |
| **Shuffled pairs** | 把 C2 的 128 個 pair 隨機打亂給 neuron | 突觸總數、**每個 channel 的 fan-in** | neuron 與其偏好通道的對應 |

- Random 每隻動物/seed 抽 **3 次**；Shuffled 也抽 3 次；取平均與最小值。
- Shuffled 是更嚴格的對照：它保留 C2 的 fan-in 分布，只破壞「哪個 neuron 接到哪個 channel」。

## 2. 結果

| 動物 | C2 structured | Random 平均 | Random 最好 | Shuffled 平均 | Shuffled 最好 |
|---|---:|---:|---:|---:|---:|
| GT2 | 13.47 | 15.72 | 15.23 | 16.04 | 15.52 |
| GT3 | 12.07 | 14.96 | 14.42 | 14.67 | 14.04 |
| TX38 | 11.04 | 13.60 | 13.07 | 13.40 | 13.00 |
| TX39 | 12.82 | 15.20 | 14.58 | 15.31 | 14.87 |
| TX40 | 15.41 | 17.99 | 17.60 | 17.71 | 17.32 |
| **平均** | **12.96** | **15.49** | **14.98** | **15.43** | **14.95** |

**配對差異**

| 比較 | Δ（structured − 對照） | 95% CI | 5/5？ |
|---|---:|---|---|
| structured − random 平均 | **−2.53** | [−2.837, −2.226] | ✅ |
| structured − random 最好 | **−2.02** | [−2.350, −1.687] | ✅ |
| structured − shuffled 平均 | **−2.46** | [−2.627, −2.302] | ✅ |

- **Random 不是 13°，是 15.5°**；即使取每個 seed 最好的 random draw，平均也只有 14.98°。
- **C2 structured 12.96° 明顯更好**：比 random 平均好 2.53°，比 random 最好好 2.02°。
- **Shuffled（保留 fan-in）也 15.43°**：所以不只是「fan-in 分布」的功勞；**neighbor relation** 本身有價值。

## 3. 判準

> 隨機位置也到 13° 左右 → 「結構是 prior」不成立；C2 明顯更好 → 這句才成立。

- Random 平均 **15.49°**，不是 13°。
- C2 structured **12.96°**，比 random 好 **2.53°**（CI [−2.84, −2.23]），5/5。
- 比 random 最好（14.98°）好 **2.02°**（CI [−2.35, −1.69]）。
- 比 shuffled（15.43°）好 **2.46°**（CI [−2.63, −2.30]）。

**「C2 的價值在接線結構」現在有對照支持。** 而且不只是 fan-in 平衡：打亂 pair 後，即使 fan-in 一樣，還是掉到 15.43°。

## 4. 怎麼解讀

1. **C2 的 neighbor relation 是有效的 prior**：c−1、c+1 的接法讓每個 neuron 的兩個票落在偏好通道兩側；隨機接法沒有這個幾何關係，即使同樣 256 條 synapses、同樣訓練，還是差 2.5°。
2. **Fan-in 不是唯一原因**：Shuffled 保留了每個 channel 的 fan-in，仍然 15.43°；所以「哪個 neuron 接到哪個 channel」本身重要。
3. **12.96° 不是「隨便 256 條都能到」**：random 平均 15.49°，random 最好 14.98°，都明顯較差。
4. **Hidden units 仍然多餘**：base 的 256 條結構已經足夠；加 units 沒有改善（前一個實驗）。
5. **成本**：256 params、144 neurons、~1 KB；C2 structured 是這個規模下最好的版本。

## 5. 限制

- Random 的 fan-in 分布和 C2 不同；Shuffled 控制了這點，結論更強。
- 只抽 3 個 random/shuffled draws per seed；更多 draws 會讓 random 最好的估計更樂觀，但平均差異很大（2.5°），不影響結論。
- 只比較 2 channels per neuron；其他 random scheme（例如保留 in-degree、out-degree）可能有不同結果。
- 5 隻動物、df=4；200 epochs、full-batch Adam；沒有 early stopping。
- 只訓練原本的 256 條 synapses（mask）；不是 dense 128×16。

## 6. 一句話

> **C2 structured 12.96°；random 2 channels 15.49°；shuffled pairs（保留 fan-in）15.43°。** C2 比 random 好 2.53°（5/5，95% CI [−2.84, −2.23]），比 shuffled 好 2.46°（[−2.63, −2.30]）。**「C2 的價值在接線結構」現在成立**——不只是 fan-in 平衡，而是 neighbor relation 本身。
