import csv, os, random
import numpy as np
from PIL import Image, ImageDraw

random.seed(0)
CSV, OUT, W, H = "data/interim/rdd2022_images.csv", "data/interim", 320, 180
BINS = [(8, 8), (10, 10), (12, 12), (14, 14)]

by_country = {}
for r in csv.DictReader(open(CSV)):
    by_country.setdefault(r["path"].split("/")[4], []).append(r)

def tile(path):
    im = Image.open(path)
    im.draft("RGB", (W * 2, H * 2))
    im = im.convert("RGB")
    im.thumbnail((W, H))
    return im

for country, rs in sorted(by_country.items()):
    bits = np.array([[int(b) for b in bin(int(r["phash"], 16))[2:].zfill(64)] for r in rs],
                    dtype=np.float32)
    pairs = []
    for s in range(0, len(bits), 2000):
        A = bits[s:s + 2000]
        d = A @ (1 - bits).T + (1 - A) @ bits.T
        for i, j in zip(*np.nonzero(d <= 14)):
            if i + s < j:
                pairs.append((i + s, j, int(d[i, j])))
    hist = np.bincount([p[2] for p in pairs], minlength=15)
    print(f"{country:16} pairs by distance 0..14: {hist.tolist()}")

    rows = []
    for lo, hi in BINS:
        pool = [p for p in pairs if lo <= p[2] <= hi]
        rows += random.sample(pool, min(3, len(pool)))
    sheet = Image.new("RGB", (2 * W + 60, max(1, len(rows)) * (H + 10)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (i, j, dist) in enumerate(rows):
        y = k * (H + 10)
        draw.text((5, y + H // 2), f"d={dist}", fill="black")
        sheet.paste(tile(rs[i]["path"]), (60, y))
        sheet.paste(tile(rs[j]["path"]), (60 + W, y))
    sheet.save(f"{OUT}/pairs_{country}.jpg")