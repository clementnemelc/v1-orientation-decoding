---
type: 結果報告
purpose: 每個通道各一個 residual unit，以及 sparse（OMP）learned unit，各自能換到多少改善與多少成本？
summary: |
  16 個 channel 各一個 residual unit 讓 C2 從 18.14 降到 16.12（−2.02°，95% CI [−2.977, −1.069]）；sparse 版要 k=20 才顯著（18.00，−0.143°，277 條突觸），k=5、10 的 CI 都含 0，gate 是必要的。
status: active
date: 2026-11-18
produced_by: ["[[c2_multi_unit.py]]", "[[c2_sparse_unit.py]]"]
cites: []
---
# C2：多個 unit 與 sparse learned unit

**日期**：2026-11-18
**程式**：`c2_multi_unit.py`、`c2_sparse_unit.py`
**資料**：Stringer 2019、5 隻動物、k=128、seeds 0–4、前半訓練／後半測試。
**基準**：C2（兩側投票、無中心）baseline **18.14°**。

---

## 1. 多個 unit（16 個 channel 各一個）

每個 channel 一個 gated ridge residual unit；fit 上學 weights，validation 選 α/τ，test 評估。

| 動物 | baseline C2 | 16 units | Δ |
|---|---:|---:|---:|
| GT1 | 15.85 | 14.91 | −0.94 |
| GT2 | 18.85 | 16.68 | −2.17 |
| GT3 | 17.33 | 14.34 | −2.99 |
| TX39 | 18.13 | 16.48 | −1.65 |
| TX40 | 20.53 | 18.17 | −2.36 |
| **平均** | **18.14** | **16.12** | **−2.02** |

- 95% CI：**[−2.977, −1.069]**；5/5 動物改善。
- 每個 seed 實際有 **15.6–16 個 unit**（少數 α=0）。
- **單一最佳 unit** 只給 −0.24°；16 個 unit 給 **−2.02°**，遠大於線性相加（協同/互補）。
- 這是目前 C2 上最大的改善：18.14 → 16.12，已優於 C1（19.13）與 C3（18.06）。

## 2. Sparse learned unit（OMP support + ridge + gate）

對 miss 最多的 channel，用 **OMP** 選 k 個 input，ridge refit，gate 後加到該 channel。k=5/10/20。

| k | 平均 MAE | Δ vs baseline | 95% CI | 判定 |
|---:|---:|---:|---|---|
| 5 | 18.06 | −0.079 | [−0.171, +0.013] | 不顯著 |
| 10 | 18.04 | −0.098 | [−0.202, +0.007] | 邊緣 |
| **20** | **18.00** | **−0.143** | **[−0.254, −0.032]** | **顯著** |

- **k=20 才達到顯著**；k=5/10 的 CI 都含 0。
- k=20 的 per-animal：GT1 −0.03、GT2 −0.12、GT3 −0.09、TX39 −0.21、TX40 −0.26（5/5 同向）。
- **k=20 的 −0.143° 已接近 dense 128 的 −0.175°**，但只用 20 條 input weights。
- 另外兩種 gate：
  - no-gate k=20：−0.109°（CI 含 0）→ gate 是必要的。
  - quantile gate（top 10%）：−0.129°（CI [−0.218, −0.041]）→ 與 absolute gate 差不多。

## 3. 模型大小

| 模型 | Synapses | 相對 C2 | 相對 C1 |
|---|---:|---:|---:|
| C1 | 128 | 0.5× | 1× |
| **C2 baseline** | **256** | **1×** | 2× |
| C2 + sparse k=5 | 261（256 + 5 + 1） | 1.02× | 2.04× |
| C2 + sparse k=10 | 266（256 + 10 + 1） | 1.04× | 2.08× |
| **C2 + sparse k=20** | **277（256 + 20 + 1）** | **1.08×** | 2.16× |
| C2 + dense 1 unit | 385（256 + 128 + 1） | 1.50× | 3.01× |
| **C2 + 16 dense units** | **2,320（256 + 16×129）** | **9.06×** | 18.1× |
| C3 | 384 | 1.50× | 3× |
| CNN（不含剪枝） | 16,776–34,176 | 65–133× | 131–267× |

- **多個 unit**：2,320 條突觸、160 neurons、~9.3 KB，換 −2.02°。
- **sparse k=20**：277 條突觸、145 neurons、~1.1 KB，換 −0.143°。
- sparse k=20 用 **C2 的 1.08 倍大小**，拿到 dense 單一 unit 約 82% 的增益。

## 4. 怎麼解讀

1. **多個 unit 是有效的**：16 個 channel 各自補 residual，C2 從 18.14 降到 16.12；單一 unit 只有 −0.24，16 個 unit 是 −2.02，遠大於線性相加。
2. **sparse 需要 k≈20**：k=5/10 不顯著，k=20 才顯著；C2 的 residual 訊號分散在約 20 個 input，太少會漏掉。
3. **gate 是必要的**：k=20 no-gate 只有 −0.109（CI 含 0）；gated 是 −0.143（CI 不含 0）。
4. **成本效益**：
   - 想要最大 accuracy：16 個 dense units（2,320 synapses，−2.02°）。
   - 想要小模型：sparse k=20（277 synapses，−0.143°）。
   - dense 單一 unit（385 synapses，−0.175°）不如 sparse k=20 划算。
5. **C2 比 C1 更適合這套 growth**：C2 的 baseline 已較好，多 unit 的增益也更大。

## 5. 限制

- 16 個 unit 是**獨立**學的，沒有做 greedy/sequential selection；unit 之間的交互作用沒有最佳化。
- Ridge 是 **dense 128 weights**；sparse 版用 OMP+ridge，但 k=20 仍是 20 條 input，不是生物可行的 local rule。
- α 常打到 grid 上限 4.0；需要更大 grid 或正則化。
- 只有 5 隻動物、df=4；多 unit 的 CI 很寬（[−2.98, −1.07]）。
- 沒有測 over-excite unit；先前的 over unit 會傷正確 trial。
- 沒有做 multiple-comparison 校正（多個 k、多個 gate）。

## 6. 一句話

> **多個 unit** 讓 C2 從 18.14 降到 16.12（−2.02°，2,320 synapses）；**sparse k=20** 只用 277 synapses 就得到 −0.143°（5/5，CI [−0.254, −0.032]）。多 unit 的協同效果遠大於單一 unit；sparse 則需要約 20 個 input 才夠。
