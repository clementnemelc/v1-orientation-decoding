# 雙光子鈣成像的朝向解碼：建構式閾值網路 vs. 線性解碼器

用公開的小鼠 V1 雙光子鈣成像單次試驗資料（Stringer et al., 2021, *Cell*），比較三類解碼器估計刺激朝向的誤差：

- **不需訓練的建構式閾值網路**：0/1 脈衝輸入，每條突觸權重都是 +1，依每個神經元的偏好方向接線（C1、C3）；
- **用統計量設定、仍不用梯度的解碼器**：逐神經元的調諧曲線（樸素貝氏，NB）；
- **梯度訓練的閾值網路**（F2、F3），與**線性解碼器**（ridge，R；二值輸入的 ridge，Rb）。

這個 repo 只放重現下表所需的程式與結果。程式主要由 AI 工具（Claude Code）撰寫與執行。

## 主要結果與重現方式

全部數字是 k = 128 個神經元、5 隻動物（GT2、GT3、TX38、TX39、TX40；GT1 只作描述）、每隻 10 個神經元子集的單試次測試 MAE 平均。每個 session 前半訓練、後半測試。

| 方法 | 測試 MAE | 說明 | 產生的指令 | 結果檔 |
|---|---:|---|---|---|
| C1 | 18.94° | 不訓練；每個神經元 1 條 +1 突觸，接到最接近其偏好方向的通道 | 第 1 階段 | `experiments/threshold_limit/result_stage1.json` |
| C3 | 17.78° | 同上，再接左右相鄰通道，共 3 條 +1 突觸 | 第 1 階段 | 同上 |
| C1± | 21.07° | 偏好通道 +1、正交通道 −1；加入負權重反而更差 | 第 1 階段 | 同上 |
| NB | 11.66° | 逐神經元完整調諧統計（樸素貝氏）；補回 C1 與 R 差距的 89% | 第 1 階段 | 同上 |
| Rb | 12.42° | 二值輸入的 ridge | 第 1 階段 | 同上 |
| R | 10.78° | ridge（線性解碼器） | 第 1 階段 | 同上 |
| F3 | 10.00° | 梯度訓練的閾值網路，therm8 輸入（1,024 條線，R 的 8 倍）＋一層隱藏層；對 R 的 Holm 判定為「非劣」（Δ −0.77°，95% CI [−1.70, +0.15]，邊界 +1°） | 第 4 階段（GPU） | `experiments/threshold_limit/result_stage4.json` |

建構式網路比線性解碼器差 5.4°–8.2°：C3 − Rb = +5.36°、C1 − R = +8.16°。每一步的設計、統計方法與限制寫在 [`experiments/threshold_limit/README.md`](experiments/threshold_limit/README.md)。

## 重現步驟

```bash
python -m pip install -r requirements.txt
python get_data.py          # 下載資料並校驗 MD5（約 5.4 GB）
python -I experiments/threshold_limit/threshold_limit.py --selfcheck --data-dir data/stringer_single_trial
python -I experiments/threshold_limit/threshold_limit.py --stage 1 --workers 6 --data-dir data/stringer_single_trial
python -I experiments/threshold_limit/threshold_limit.py --stage 2 --workers 6 --data-dir data/stringer_single_trial
python    experiments/threshold_limit/threshold_limit.py --stage 3 --workers 6 --data-dir data/stringer_single_trial
python    experiments/threshold_limit/threshold_limit.py --stage 4 --workers 4 --device cuda --data-dir data/stringer_single_trial
```

所有指令都在 repo 根目錄執行。第 1 階段用閉式解，CPU 即可；第 3、4 階段用 PyTorch 訓練，沒有 GPU 時把 `--device cuda` 拿掉（會慢很多）。重跑會覆寫 `experiments/threshold_limit/` 裡的結果檔，可以用 `git diff` 和存檔版比對。

### 資料

| 資料 | 來源 | 授權 | 放在 |
|---|---|---|---|
| Stringer 單試次朝向刺激記錄，6 個 session | Janelia figshare，DOI [10.25378/janelia.8279387.v3](https://doi.org/10.25378/janelia.8279387.v3) | CC BY-NC 4.0 | `data/stringer_single_trial/gratings_static_<session>/` |
| `calcium_split.npz`（同一研究的試次平均資料，只有 `constructive_advantage` 第 1–5 階段用到） | Neuromatch Academy，[osf.io/p3aeb](https://osf.io/p3aeb/) | 依原研究 | `data/calcium_split.npz` |

`get_data.py` 寫有每個檔案的 figshare id 與 MD5；已存在且校驗相符的檔案不會重新下載。`data/` 不進 git。第一次執行時，程式會從原始檔建立 `data/stringer_single_trial/prepared/` 快取。

## 重現驗證紀錄

2026-12-06 在這個 repo 的乾淨副本裡（Windows 11、Python 3.13、上面的套件版本、RTX 5060）執行：

| 指令 | 耗時 | 結果 |
|---|---:|---|
| `get_data.py` | 11 秒（檔案已在本機，只做校驗） | 7 個檔案的 MD5 全部相符 |
| `--selfcheck`（只給原始檔，沒有 `prepared/` 快取） | 32 秒 | 通過；重建的快取與原本的逐陣列相同 |
| `--stage 1 --workers 6` | 72 秒 | `result_stage1.csv` 與存檔版逐位元組相同，`result_stage1.json` 0 處差異 |
| `--stage 4 --workers 4 --device cuda` | 2,052 秒 | `result_stage4.csv` 逐位元組相同，`result_stage4.json` 0 處差異；60 個模型的引擎脈衝輸出與硬閾值前向一致 |

沒有重跑的：第 2、3 階段（第 4 階段讀的是它們的存檔結果 `result_stage2.json`、`result_stage3.json`），以及 `get_data.py` 的實際下載（只測了校驗路徑）。

## 範圍與限制

- 單一資料集、單一任務（靜態光柵的朝向）。結論不外推到其他腦區或刺激。
- 成本（輸入線、突觸、權重位元、運算量）都是**代理量**，不是硬體量測。
- 「非劣」是對 +1° 邊界的單側判定，不是「相等」。
- `experiments/` 下其餘資料夾（`constructive_advantage`、`stringer_constructive`、`constructive_vs_pruning`、`local_digits`、`nlb_regression`、`prior_fanout`）是 `threshold_limit` 透過 import 用到的前置研究，各有自己的報告；它們的指令也已改成 `data/` 相對路徑，但這次只重跑了 `threshold_limit`。`nlb_regression` 需要的 MC_Maze 資料沒有放進 `get_data.py`。
- `biointegrator/` 是 tick 級脈衝網路模擬引擎，用來確認閾值網路的脈衝輸出與 numpy 計算一致。
