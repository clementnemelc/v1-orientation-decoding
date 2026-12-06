---
type: 規範
purpose: "這個 preflight 資料夾的用途、檔案與執行方式是什麼？（推斷）"
summary: |
  在寫 `src/` 與跑 E0–E8 前，先用真實資料驗證三個規格假設，結果三個都不成立（門檻塌成 0.0、98.8% 的 bin 是 0 次放電；合法碼空間 625、實際只出現 11–12 種；Variant B 衝突率 42.4%），主實驗 `search_encoder.py` 產出 294 組結果。
status: active
date: 2026-11-07
produced_by: []
cites: ["[[NLB_REGRESSION_PREFLIGHT_FINDINGS]]"]
---
# NLB Regression — Preflight

在寫 `src/` 與跑 E0–E8 之前，先驗證 **AGENT_SPEC.md 的假設本身站不站得住**。
這裡的每一支腳本都只回答一個問題，答案用真實資料量出來，不靠推論。

**狀態**：完成。結論見 [`NLB_REGRESSION_PREFLIGHT_FINDINGS.md`](NLB_REGRESSION_PREFLIGHT_FINDINGS.md)。

## 為什麼要有這個資料夾

`AGENT_SPEC.md` §3 把 K、L、B、quantization、label variant 全部鎖死，但其中三個
數字在真實資料上不成立：

| 規格假設 | 實測 |
|---|---|
| thermometer 4 個分位數門檻有意義 | 門檻全部塌成 0.0（98.8% 的 bin 是 0 次放電） |
| B=16 ⇒ 2^16 種輸入 pattern | 合法碼空間是 (L+1)^K = 625，實際只出現 11–12 種 |
| 同一 pattern 有唯一 label | Variant B 有 42.4% 的 (bit, pattern) 衝突 |

如果直接照規格實作，E0–E8 會全部「通過」，但每個 RMSE 都只是「預測平均值」的
等級。這個資料夾用來擋住那件事。

## 檔案

| 檔案 | 用途 | 產出 |
|---|---|---|
| `common.py` | 共用：NWB 載入、10 ms bin、lag 特徵、ridge、thermometer、cube/cover 工具 | — |
| `probe_encoder_collapse.py` | 證明 quantile 門檻塌陷，並印出是哪 4 個特徵、為何被選中 | stdout |
| `probe_encoder_schemes.py` | 比較 5 種門檻方案對「pattern 數」與天花板的影響 | stdout |
| `probe_pca_scaling.py` | 用連續（PCA）編碼把空間撐到真實 622 patterns，量 label 衝突率 | stdout |
| `search_encoder.py` | **主實驗**：7 種特徵建構器 × 42 組 (K,L)，掃 K·L≤16 | `encoder_search_result.{json,csv}` |
| `check_compilable.py` | 把最佳配置的 truth table 丟進 repo 的 cube 引擎，量 gates/synapses/cover | `compilable_check_result.json` |

## 執行

```powershell
# 需要 h5py / numpy / scipy；用有裝這些的直譯器
$PY = "python"
cd experiments/nlb_regression/preflight
& $PY search_encoder.py      # ~40 s，寫出 294 組結果
& $PY check_compilable.py    # ~5 s，編譯驗證
& $PY probe_encoder_collapse.py
```

資料路徑由 `common.py` 從檔案位置推導（`../data/mc_maze_small_train.nwb`），
必須放在規格指定的位置。所有腳本都可以從任何 cwd 執行，輸出固定落在本資料夾。

## 數字怎麼讀

- **`ideal`（`mean_code_*`）**：每個 pattern 發一個「最接近該 pattern 條件平均速度」的
  4-bit code。這是任何 per-pattern code emitter 的天花板，且因為條件平均是 pattern 的
  函數，RCG 原理上可以實作。
- **`spec_rule`（`code_*`）**：規格 §6.7 的「衝突用多數投票」，即逐 bit 取多數。
  這個規則會把回歸訊號抹平 —— 見 findings 的成本分解。
- **`ceil_*`**：直接用條件平均速度（不量化），純資訊上限。
- 所有 RMSE 單位 mm/s，`all` 是 `sqrt(mean over rows and axes)`（規格 §9）。

## 不在這裡的東西

- 還沒有 `src/`、`config.yaml`、`tests/`、E0–E8 —— 那些要等 findings 的修訂被接受。
- 沒有 BNN baseline（環境無 torch）。
- 沒有 noise/bit-flip 曲線。
