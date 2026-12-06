"""Draw a clean C2-rooted Hasse diagram from the existing factorial JSON."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DATA = json.load(open(HERE / "result_c2_factorial.json", encoding="utf-8"))
FACTORS = ("A", "B", "C", "K")
COLORS = {"A": "#c2410c", "B": "#2a78d6", "C": "#1baf7a", "K": "#7c3aed"}
LABELS = {"A": "A 完整分布  D→F", "B": "B 扇出  2→16", "C": "C 8 道門檻", "K": "K 神經元  128→1024"}


def key_to_set(k):
    return frozenset(k.split("+")) if k != "C2" else frozenset()


def main():
    W, H = 1900, 1180
    img = Image.new("RGB", (W, H), "#ffffff")
    d = ImageDraw.Draw(img)
    fp = r"C:\Windows\Fonts\msyh.ttc"
    f_title = ImageFont.truetype(fp, 34)
    f_sub = ImageFont.truetype(fp, 17)
    f_node = ImageFont.truetype(fp, 20)
    f_val = ImageFont.truetype(fp, 18)
    f_leg = ImageFont.truetype(fp, 17)

    means = {key_to_set(k): v for k, v in DATA.items()}
    layers = {r: sorted([k for k in means if len(k) == r], key=lambda k: [f in k for f in FACTORS], reverse=True) for r in range(5)}

    # geometry
    node_w, node_h = 150, 70
    spacing = 265
    pos = {}
    for r, layer in layers.items():
        for i, key in enumerate(layer):
            x = W / 2 + (i - (len(layer) - 1) / 2) * spacing
            y = H - 130 - r * 215
            pos[key] = (x, y)

    # edges first
    for key in means:
        for f in FACTORS:
            if f in key:
                continue
            nk = key | {f}
            if nk not in means:
                continue
            x0, y0 = pos[key]
            x1, y1 = pos[nk]
            delta = means[nk] - means[key]
            width = int(round(2 + min(7, abs(delta) * 1.1)))
            color = COLORS[f]
            if delta > 0:
                # dashed: error rises
                n = 24
                for t in range(n):
                    if t % 2 == 0:
                        xa = x0 + (x1 - x0) * t / n
                        ya = y0 + (y1 - y0) * t / n
                        xb = x0 + (x1 - x0) * (t + 1) / n
                        yb = y0 + (y1 - y0) * (t + 1) / n
                        d.line([(xa, ya), (xb, yb)], fill=color, width=width)
            else:
                d.line([(x0, y0), (x1, y1)], fill=color, width=width)

    # nodes
    for key, (x, y) in pos.items():
        label = "C2" if not key else "+".join(f for f in FACTORS if f in key)
        val = means[key]
        # blue scale: darker for lower MAE
        t = max(0.0, min(1.0, (val - 5) / 35))
        fill = (
            int(31 + 150 * t),
            int(78 + 100 * t),
            int(121 + 100 * t),
        )
        text_color = "white" if val < 20 else "#0b0b0b"
        box = [x - node_w / 2, y - node_h / 2, x + node_w / 2, y + node_h / 2]
        d.rounded_rectangle(box, radius=9, fill=fill, outline="#0b0b0b", width=2)
        d.text((x, y - 11), label, font=f_node, fill=text_color, anchor="mm")
        d.text((x, y + 16), f"{val:.2f}°", font=f_val, fill=text_color, anchor="mm")

    # title and subtitle
    d.text((46, 30), "C2 起點：A / B / C / K 全因子哈斯圖", font=f_title, fill="#0b0b0b")
    d.text((48, 78), "節點＝測試 MAE（5 隻動物、10 seeds 平均）；C2＝兩側投票、fan-out 2、bin、k=128", font=f_sub, fill="#444444")
    d.text((48, 104), "實線＝誤差下降；虛線＝誤差上升；線寬 ∝ |ΔMAE|", font=f_sub, fill="#444444")

    # legend
    yy = 142
    for f in FACTORS:
        d.line([(50, yy + 9), (108, yy + 9)], fill=COLORS[f], width=5)
        d.text((120, yy), LABELS[f], font=f_leg, fill="#0b0b0b")
        yy += 31
    d.text((50, yy + 4), "最低：A+B+C+K 6.68°", font=f_leg, fill="#0b0b0b")
    d.text((50, yy + 34), "C2 17.89°；A+C 與 A+C+K 仍最差（≈39–40°）", font=f_leg, fill="#0b0b0b")

    img.save(HERE / "c2_hasse_clean.png")
    print("wrote", HERE / "c2_hasse_clean.png")


if __name__ == "__main__":
    main()
