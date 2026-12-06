---
type: 結果報告
purpose: 把 C1 上的 learned residual + gating 搬到 C2，以及把 top-k 放寬到 k=128，會不會更有效？
summary: |
  同樣的 learned residual + gating 搬到 C2 後改善 −0.175°（5/5，95% CI [−0.29, −0.059]），約為 C1 版 −0.11° 的 1.6 倍；但 top-k 無上限（k=128）反而災難，mean +2.69°、conj +5 到 +14°。
status: active
date: 2026-11-18
produced_by: ["[[c1_causal_growth_k.py]]", "[[c1_causal_growth_learned.py]]"]
cites: []
---
# C2 上的 causal test：learned residual + gating，以及 top-k 無上限

**日期**：2026-11-18
**程式**：`c1_causal_growth_k.py`（fixed feature）、`c1_causal_growth_learned.py`（ridge residual）
**重要更正**：先前所有 growth causal test 都是在 **C1** 上做的，不是 C2。這份報告把同樣的策略搬到 **C2**（兩側投票、沒有中心）。

---

## 1. C1 vs C2

| 模型 | 每個神經元投票 | 突觸／神經元 | baseline MAE |
|---|---|---:|---:|
| C1 | 中心 c | 1 | 19.13 |
| **C2** | **c−1 與 c+1，不投 c** | **2** | **18.14** |

C2 的 baseline 已經比 C1 好 ~1°；下面的 growth 測試都是在 C2 的 drive 上做。

---

## 2. top-k 無上限（k=128）的 fixed feature

當 top-k=128，hidden feature 不再是 sparse pattern，而是 **全部 128 個 input 的平均**（或全部 input 的 conjunction）。這是一個 **global activity** 訊號，不是 error-specific pattern。

| 條件 | C2 平均 MAE | Δ vs baseline |
|---|---:|---:|
| baseline C2 | 18.14 | — |
| k=128, mean | **20.83** | **+2.69** |
| k=128, conj ≥16 | **32.00** | **+13.86** |
| k=128, conj ≥24 | **28.29** | **+10.15** |
| k=128, conj ≥32 | **23.26** | **+5.12** |

- **全部變差**，而且差很多。
- 原因：k=128 的 mean 是「全部 input 的平均」，幾乎所有 trial 都差不多；把 α 倍的 global activity 加到單一 channel，會把**所有 trial** 的 population vector 推歪。
- conjunction 也一樣：threshold 16/24/32 還是會在很多 trial 觸發，固定 boost α 加到單一 channel，傷害更大。
- **無上限不是「更多資訊」，而是「失去 specificity」**；top-k 的用意本來就是稀疏化，k=128 等於取消這個機制。

> 這不是 C2 特有的問題；C1 上 k=128 也會一樣。top-k 的價值在於「選 error-specific 的少數 input」，不是「越多越好」。

---

## 3. C2 + learned residual + gating

設計與 C1 版相同：在 fit 上學 ridge residual \(r=1[\text{target}=a]-d_a\)，validation 選 α/τ，test 評估。

| 動物 | baseline | 1 learned | 2 gate | **1+2** | Δ(1+2) |
|---|---:|---:|---:|---:|---:|
| GT1 | 15.85 | 15.72 | 15.76 | **15.78** | −0.07 |
| GT2 | 18.85 | 18.82 | 18.63 | **18.63** | −0.22 |
| GT3 | 17.33 | 17.16 | 17.27 | **17.23** | −0.10 |
| TX39 | 18.13 | 18.08 | 18.04 | **17.95** | −0.18 |
| TX40 | 20.53 | 20.25 | 20.27 | **20.23** | −0.30 |
| **平均** | **18.14** | **18.01** | **17.99** | **17.96** | **−0.17** |

**配對（5 隻動物，df=4）**

| 條件 | Δ MAE | 95% CI | 判定 |
|---|---:|---|---|
| 1 learned | −0.132 | [−0.255, −0.009] | CI 不含 0 |
| 2 gate | −0.142 | [−0.252, −0.031] | CI 不含 0 |
| **1+2 learned+gate** | **−0.175** | **[−0.29, −0.059]** | **CI 不含 0，5/5 改善** |

- 在 C2 上，**1 和 2 單獨都顯著**（C1 上只有 1+2 顯著）。
- **1+2 的改善 −0.175° 是 C1 版（−0.11°）的約 1.6 倍**。
- 5/5 動物都改善（−0.07 到 −0.30）。

---

## 4. 模型大小

| 模型 | Synapses | 相對 C1 | 相對 C2 |
|---|---:|---:|---:|
| C1 | 128 | 1× | 0.5× |
| **C2 baseline** | **256** | 2× | 1× |
| C2 + 1 learned unit | **385**（256 + 128 + 1） | 3.0× | 1.5× |
| C2 + 16 learned units | **2,320**（256 + 16×129） | 18.1× | 9.1× |
| C3 | 384 | 3× | 1.5× |
| CNN（不含剪枝） | 16,776–34,176 | 131–267× | 65–133× |

- **C2 + 1 unit 的 385 條突觸，幾乎等於 C3 的 384 條**；但 C2+1 的 MAE 17.96，比 C3 baseline 18.06 略好。
- 1 個 unit：145 neurons（128 input + 16 output + 1 hidden），~1.5 KB fp32。
- 16 個 unit：160 neurons，~9.3 KB。

---

## 5. 怎麼解讀

1. **growth 策略在 C2 上比 C1 有效**：−0.175° vs −0.11°，且 1、2 單獨都顯著。
2. **top-k 無上限（k=128）在 C2 上完全失效**：mean +2.69°、conj +5 到 +14°；global activity 不是 error-specific feature，會推歪所有 trial。
3. **k=128 不是「更多資訊」**：它取消稀疏性，讓 hidden unit 對所有 trial 都一樣；top-k 的價值是選少數 error-specific inputs。
4. **C2 的兩側投票可能更適合 residual unit**：C2 的 drive 是鄰居平均，residual 比較平滑；加上 learned gate 後，修正比較不會傷正確 trial。
5. **效果仍然很小**：0.175° 是 baseline 的 ~1%；一個 unit 只修一個 channel。

---

## 6. 限制

- 只測 **一個 unit、一個 channel**；16 個 channel 各一個 unit 的效果未知。
- Ridge 是 **dense 128 weights**，不是 sparse/local；C2+1 的 385 條突觸裡有 128 條是 dense。
- α 常打到 grid 上限（4.0）；需要更大 grid 或正則化。
- 5 隻動物、df=4；top-k=128 的結果是 exploratory，沒有做多重比較校正。
- 沒有測 over-excite 的 unit；先前的 over unit 在 C1 上會傷正確 trial。

---

## 7. 一句話

> 之前測的是 **C1**；搬到 **C2** 後，learned residual + gate 的改善是 **−0.175°（5/5，95% CI [−0.29, −0.059]）**，比 C1 的 −0.11° 好。**top-k 無上限（k=128）反而災難**（+2.7 到 +14°）：global activity 不是 error-specific feature，top-k 的稀疏性是必要的。
