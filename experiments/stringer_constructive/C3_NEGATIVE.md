---
type: 結果報告
purpose: C3 加上抑制性反例（含先訓 base 再 fine-tune）有沒有增益，趨勢和 C2 一樣嗎？
summary: |
  C3 趨勢與 C2 相同但幅度更小：negative selected 只降 0.052°（CI 含 0）、fine-tune 降 0.054°（CI 不含 0），random +0.192°、excitatory +0.709° 都變差；C3 base 12.895° 已接近上限。
status: active
date: 2026-11-18
produced_by: ["[[c3_negative.py]]"]
cites: []
---
# C3：base vs base + negative（含先訓 base 再 fine-tune）

**日期**：2026-11-18　**程式**：`c3_negative.py`
**資料**：5 隻主分析動物、seeds 0–4、k=128、bin、time split、θ stage-1；cosine、lr 1e-3、200 epochs。
**C3 base**：每個 neuron → c−1、c、c+1（384 條）。
**Negative**：每 channel 選 8 個「target≠c 時特別常發火」的 neuron，接 −1（128 條）；共 512 條。

---

## 1. 結果

| 條件 | MAE | Δ vs C3 base | 95% CI |
|---|---:|---:|---|
| C3 base（384） | **12.895** | — | — |
| C3 + negative（512） | **12.844** | **−0.052** | [−0.148, +0.044] |
| C3 + random negative | 13.088 | +0.192 | [+0.097, +0.288] |
| C3 + selected but excitatory | 13.604 | +0.709 | [+0.485, +0.932] |
| **C3 base → negative fine-tune** | **12.841** | **−0.054** | **[−0.089, −0.019]** |

- joint negative：−0.052°，CI 含 0。
- fine-tune：−0.054°，CI 不含 0，但只有 0.05°。
- random negative +0.19°、excitatory +0.71°，都變差。

## 2. 和 C2 的趨勢並列

| 條件 | C2 | C3 |
|---|---:|---:|
| base | 12.961 | 12.895 |
| + negative selected | 12.881（−0.079） | 12.844（−0.052） |
| + random negative | 13.280（+0.319） | 13.088（+0.192） |
| + selected but excitatory | 13.837（+0.877） | 13.604（+0.709） |
| base → negative fine-tune | 12.869（−0.091） | 12.841（−0.054） |

**趨勢完全一樣，但 C3 的幅度更小**：

- 選對 negative pairs 比 random/excitatory 好；
- random 和 excitatory 都變差；
- fine-tune 有小幅、統計上不為 0 但實質 <0.1° 的改善；
- C3 base 本身比 C2 base 好一點（12.895 vs 12.961），negative 能加的更少。

## 3. 怎麼解讀

1. **C3 也存在類似趨勢**：negative 的方向是對的，但增益只有 0.05°；C3 的第三條中心線已經把更多資訊吃掉了。
2. **不是「negative 沒用」**：selected negative 比 random（+0.19°）和 excitatory（+0.71°）好得多；它只是相對於 C3 base 的增益很小。
3. **C3 base 已接近這個接線的上限**：再多 128 條抑制連線，只動 0.05°。
4. **C2 vs C3**：C3 base 較好；negative 的絕對增益 C2 較大（0.08 vs 0.05），但兩者都遠小於 1°。
5. **和 C2 一樣，fine-tune 比 joint 好一點點**，但差距 0.003°，沒有實際意義。

## 4. 限制

- `N_NEG=8` per channel（128 條）；沒有掃 4/16/32。
- negative pairs 用 training 條件發火率選，沒有 CV。
- 5 隻動物、df=4；CI 很寬。
- 只測 cosine；softmax/量化未測。
- 200 epochs、full-batch Adam；沒有收斂版（C2 已測，C3 未測）。

## 5. 一句話

> **C3 也有相同趨勢：negative selected 只降 0.052°（CI 含 0），fine-tune 降 0.054°（CI 不含 0）；random +0.19°、excitatory +0.71° 都變差。** 方向正確，但 C3 base 已經接近上限，negative 只能微調，不能帶來實質提升。
