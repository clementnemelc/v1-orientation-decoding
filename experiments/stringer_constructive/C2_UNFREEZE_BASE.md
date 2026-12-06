---
type: 結果報告
purpose: 不凍結 C2 base、讓 256 條 base synapses 與 16 個 unit 一起訓練，會不會更好？
summary: |
  不凍結 C2 base（256 條 + 16 units 一起訓練）得到 12.99°，比 frozen 13.04° 好 0.04°（95% CI [−0.130, +0.043]，不顯著）；base weights 移動約 45% 卻沒換到 accuracy。
status: active
date: 2026-11-18
produced_by: ["[[c2_unfreeze_base.py]]"]
cites: []
---
# C2 base 不凍結：256 條 base synapses + 16 units 一起訓練

**日期**：2026-11-18
**程式**：`c2_unfreeze_base.py`
**動物**：GT2、GT3、TX38、TX39、TX40　**seeds**：0–4　**epochs**：200
**對照**：`result_c2_init_experiment.json` 的 frozen C2+units（同一批動物/seeds/epochs）。

---

## 1. 設計

- C2 base：128 個 input × 2 條側投票 = **256 條 synapses**；初始化為 `wc / fan_in`。
- **不凍結**：這 256 條 base weights 可以動（用 mask 只更新原本存在的 256 條），加上 16 個 unit（2,048 weights + bias + scale）一起用 Adam 訓練。
- 總 trainable：**2,336**（256 base + 2,080 units）。
- 同一個 cosine loss、同一個初始化、200 epochs、full train。

## 2. 結果

| 動物 | frozen C2+units | unfrozen base+units | Δ (unfrozen − frozen) | base 相對移動 |
|---|---:|---:|---:|---:|
| GT2 | 13.37 | 13.31 | −0.06 | 42.5% |
| GT3 | 12.31 | 12.23 | −0.08 | 49.5% |
| TX38 | 11.09 | 11.08 | −0.01 | 43.5% |
| TX39 | 12.92 | 12.79 | −0.12 | 43.7% |
| TX40 | 15.49 | 15.54 | +0.06 | 44.5% |
| **平均** | **13.04** | **12.99** | **−0.04** | **44.7%** |

- 95% CI：**[−0.130, +0.043]**，**不顯著**。
- 5 隻動物中 4 隻小幅改善、1 隻小幅變差；幅度都 ≤0.12°。
- **base weights 移動了 ~45%**（相對 norm），但沒有換來 accuracy。

## 3. 判準

| 項目 | 結果 |
|---|---|
| unfrozen 比 frozen 好 ≥1° | ❌（−0.04°） |
| 95% CI 不含 0 | ❌（[−0.13, +0.04]） |
| base 有大幅移動 | ✅（~45%），但沒有用 |

**結論：不凍結 C2 base 也沒有幫助。** base 可以大幅漂移，但終點幾乎一樣；它不是一個有價值的先驗，也不是一個有害的約束。

## 4. 和之前結果的關係

| 版本 | MAE | Δ vs C2 baseline |
|---|---:|---:|
| C2 baseline | 18.06 | — |
| C2+units（frozen base） | 13.04 | −5.02 |
| **C2+units（unfrozen base）** | **12.99** | **−5.07** |
| From scratch（16 units） | 13.04 | −5.02 |
| Rb | 12.42 | −5.64 |
| B-G | 11.10 | −6.96 |

- frozen / unfrozen / from-scratch 三者幾乎一樣（12.99–13.04）。
- 這再次說明：**C2 base 的初始化不是關鍵**；16 個 unit 自己就能學到差不多的函數，base 凍不凍結都一樣。

## 5. 限制

- base 只更新原本的 256 條 synapses（mask），不是把 128×16 全部 dense 化；這樣才是「不凍結 C2 base」而不是換一個模型。
- 沒有 weight decay 在 base delta 上（只有 1e-4 的 L2）；base 移動 ~45% 可能有一部分是過擬合，但 test 沒有變好。
- 5 隻動物、df=4；CI 很窄但仍是 5 隻。
- 200 epochs、linear units、full-batch Adam；沒有 early stopping。

## 6. 一句話

> 不凍結 C2 base（256 條 synapses + 16 units 一起訓練）的結果是 **12.99°**，比 frozen 的 13.04° 好 **0.04°**（95% CI [−0.13, +0.04]，不顯著）；base weights 雖然移動了 ~45%，但沒有帶來 accuracy。**C2 初始化不管是凍結還是不凍結，都沒有幫助。**
