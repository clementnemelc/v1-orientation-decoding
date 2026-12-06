"""Task 8: GT1-only check of the tuning-strength differences; reads result_part1 (no rerun).  Criteria in README_gt1.md."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAG = "GT1_2019_04_17_1"
by_animal = json.loads((HERE / "result_part1.json").read_text(encoding="utf-8"))["by_animal_test"]
with (HERE / "result_part1.csv").open(encoding="utf-8") as handle:
    mae = {(int(r["seed"]), r["method"]): float(r["test_mae_deg"]) for r in csv.DictReader(handle) if r["tag"] == TAG}
out = {"animal": TAG, "source": "result_part1.json by_animal_test (mean of seeds 0-9); seed counts from result_part1.csv", "differences": {}}
for a, b in (("S1", "C1"), ("S3", "C3"), ("S16", "D16")):
    assert abs(sum(mae[s, a] for s in range(10)) / 10 - by_animal[a][TAG]) < 1e-9
    out["differences"][f"{a} - {b}"] = {"mae_a": by_animal[a][TAG], "mae_b": by_animal[b][TAG], "difference_deg": by_animal[a][TAG] - by_animal[b][TAG],
                                        "seeds_negative_of_10": sum(mae[s, a] < mae[s, b] for s in range(10))}
out["verdict"] = "方向一致" if all(v["difference_deg"] < 0 for v in out["differences"].values()) else "方向不一致"
(HERE / "gt1_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
for name, v in out["differences"].items():
    print(name, round(v["difference_deg"], 3), v["seeds_negative_of_10"], round(v["mae_a"], 2), round(v["mae_b"], 2))
print(out["verdict"].encode("ascii", "replace").decode())
