import csv, os
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

P, FIG = "data/processed/vehicles", "docs/eda/figures"
NAMES = {0: "Car", 1: "Bus", 2: "Truck"}

def load(row):
    src, f, split = row
    W, H = Image.open(f"{P}/images/{split}/{f}.jpg").size
    out = []
    for line in open(f"{P}/labels/{split}/{f}.txt"):
        c, cx, cy, w, h = line.split()
        if int(c) in NAMES:
            out.append((f, src, split, NAMES[int(c)], float(cx), float(cy), float(w) * W, float(h) * H))
    return out

if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    man = list(csv.DictReader(open(f"{P}/manifest_vehicles.csv")))
    with Pool() as pool:
        out = pool.map(load, [(r["source"], r["file"], r["split"]) for r in man], chunksize=64)
    b = pd.DataFrame([x for o in out for x in o],
                     columns=["file", "source", "split", "cls", "cx", "cy", "px_w", "px_h"])
    b["size"] = np.sqrt(b.px_w * b.px_h)
    b["bucket"] = pd.cut(b["size"], [0, 32, 96, 1e9], labels=["small", "medium", "large"])

    print("== Boxes per image ==")
    for src in ("coco", "ua-detrac"):
        print(f"{src:9} {(b.source == src).sum() / sum(r['source'] == src for r in man):.1f}")
    print("\n== Box size buckets (share; small < 32 px, large > 96 px at 640) ==")
    print(pd.crosstab([b.source, b.cls], b.bucket, normalize="index").round(3).to_string())
    print("\nMedian box size (px):\n", b.groupby(["source", "cls"])["size"].median().round(1).to_string())
    print("\n== Box centre height (0 = top, 1 = bottom) ==")
    print(b.groupby("source")["cy"].describe()[["25%", "50%", "75%"]].round(2).to_string())

    bins = np.logspace(0, 3, 60)
    for (src, cls), g in b.groupby(["source", "cls"]):
        plt.hist(g["size"], bins=bins, histtype="step", label=f"{src} {cls}")
    for x in (32, 96):
        plt.axvline(x, color="grey", ls="--")
    plt.xscale("log"); plt.xlabel("box size, sqrt(w*h) px at 640"); plt.ylabel("boxes")
    plt.legend(); plt.tight_layout(); plt.savefig(f"{FIG}/vehicle_box_sizes.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, src in zip(ax, ["coco", "ua-detrac"]):
        g = b[b.source == src]
        a.hist2d(g.cx, g.cy, bins=40, range=[[0, 1], [0, 1]], cmap="magma")
        a.invert_yaxis(); a.set_title(f"{src} box centres"); a.set_xlabel("x"); a.set_ylabel("y")
    plt.tight_layout(); plt.savefig(f"{FIG}/vehicle_box_centres.png", dpi=150); plt.close()