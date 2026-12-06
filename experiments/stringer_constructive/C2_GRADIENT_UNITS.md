---
type: 結果報告
purpose: C2 base 凍結、只用梯度訓練 16 個外加 dense unit，能到多準、要多少成本？
summary: |
  C2 凍結、只訓練 16 個 dense unit 的 2,080 個參數，MAE 從 18.14 降到 13.49（−4.65°，5/5，95% CI [−5.39, −3.90]），訓練 0.1 秒/seed；比 ridge 16 units（16.12）好 2.6°，因為 16 個 unit 是 jointly trained。
status: active
date: 2026-11-18
produced_by: ["[[c2_gradient_units.py]]"]
cites: []
---
# C2 + 16 dense units：只訓練 unit 的突觸，不訓練 C2 本體

**日期**：2026-11-18
**程式**：`c2_gradient_units.py`
**資料**：Stringer 2019、5 隻動物、k=128、seeds 0–4、前半訓練／後半測試。
**設計**：C2 的 256 條 base synapses **凍結**；只訓練外加的 16 個 dense unit（128×16 input weights + 16 bias + 16 output scale）。

---

## 1. 結果

| 動物 | C2 baseline | +16 gradient units | Δ |
|---|---:|---:|---:|
| GT1 | 15.85 | **12.25** | −3.61 |
| GT2 | 18.85 | **13.69** | −5.16 |
| GT3 | 17.33 | **12.52** | −4.81 |
| TX39 | 18.13 | **13.36** | −4.77 |
| TX40 | 20.53 | **15.65** | −4.88 |
| **平均** | **18.14** | **13.49** | **−4.65** |

- 95% CI：**[−5.39, −3.90]**；5/5 動物改善。
- 這是目前 C2 上最大的改善；比 ridge 16 units 的 16.12 好 **2.6°**。
- 接近 CNN 的 9.06，但模型小 8–16 倍。

## 2. 與其他版本比較

| 版本 | 訓練什麼 | MAE | Δ vs C2 | 模型大小 | 訓練時間 |
|---|---|---:|---:|---:|---:|
| C2 baseline | 無 | 18.14 | — | 256 synapses | 0 |
| C2 + ridge 16 units | 16 個 unit（closed-form） | 16.12 | −2.02 | 2,320 synapses | ~秒 |
| **C2 + gradient 16 units** | **16 個 unit（Adam）** | **13.49** | **−4.65** | **2,320 synapses** | **0.10–0.12 s/seed（CPU）** |
| C2 + sparse k=20 | 1 個 unit（20 inputs） | 18.00 | −0.14 | 277 synapses | ~秒 |
| CNN（不含剪枝） | 整個 CNN | 9.06 | −9.08 | 16,776–34,176 params | 24.5 min（180 runs） |
| MLP | 整個 MLP | 8.64 | −9.50 | 37,136 params | 同上 |

- **只訓練 16 個 unit，就能把 C2 從 18.14 拉到 13.49**；C2 本體完全沒動。
- **gradient 比 ridge 好 2.6°**：joint training on the angle loss 比「每個 channel 獨立 ridge residual」更有效。
- **訓練時間 0.1 秒/seed**（CPU）；25 seeds 約 2.5 秒。CNN 的 24.5 分鐘是 180 runs 的總時間，不能直接比，但量級差很多。

## 3. 模型大小

| 項目 | 數量 |
|---|---:|
| C2 base synapses（凍結） | 256 |
| 16 units 的 input synapses | 2,048（16×128） |
| 16 units 的 output synapses | 16 |
| **總 synapses** | **2,320** |
| 16 units 的 bias | 16 |
| **trainable params** | **2,080**（2,048 weights + 16 bias + 16 alpha） |
| 總 neurons | 160（128 input + 16 output + 16 hidden） |
| 記憶體（fp32） | ~9.3 KB |

- 這和 ridge 16 units 的 2,320 synapses 一樣；差別只在**訓練方式**（gradient vs closed-form）。
- 只有 2,080 個 trainable params，C2 的 256 條 base synapses 完全凍結。

## 4. 怎麼解讀

1. **C2 本體不需要梯度**：把 C2 的 wiring 凍結，只學 16 個 unit 的 weights，就能得到 −4.65°；這支持「base 固定、只學外加 unit」的設計。
2. **joint training 很重要**：ridge 版每個 channel 獨立學 residual，只有 −2.02°；gradient 版讓 16 個 unit 一起 minimize angle loss，得到 −4.65°。unit 之間會互相補償。
3. **linear unit 就夠**：這裡的 unit 是 \(h_a=xW_a+b_a\)，沒有 nonlinearity；16×128 的線性修正已經很強。
4. **和 CNN 的差距**：13.49 vs 9.06；CNN 有 16.8k–34.2k params、24.5 min 訓練；這裡 2,080 params、0.1 s/seed。這是「小模型、只學外加 unit」的 trade-off。
5. **這仍然是梯度訓練**：gradient 只穿過 16 個 unit，不穿過 C2；如果你要的是「完全不用梯度」，ridge 16 units 是 16.12，sparse k=20 是 18.00。

## 5. 限制

- 這是 **gradient training of the units**，不是 local learning rule；C2 base 凍結，但 unit 的 weights 用 Adam 學。
- 線性 unit；沒有 tanh/nonlinearity。
- 5 隻動物、df=4；CI [−5.39, −3.90] 很寬。
- 16 個 unit 是 joint training，但沒有做 unit pruning；2,080 params 可能仍有冗餘。
- 沒有測 over-excite unit。
- 訓練時間 0.1 s/seed 是 CPU、full-batch、200 epochs；不同硬體/實作會變。

## 6. 一句話

> **C2 凍結，只訓練 16 個 dense unit 的 2,080 個 synapses/params**：MAE 從 18.14 降到 **13.49**（−4.65°，5/5，95% CI [−5.39, −3.90]），訓練 0.1 秒/seed。這比 ridge 16 units（16.12）好 2.6°，因為 16 個 unit 是 jointly trained；C2 本體完全沒有梯度。
