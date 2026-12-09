import csv, os
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

P, FIG = "data/processed/defects", "docs/eda/figures"
NAMES = {3: "Pothole", 4: "Crack"}

def group_of(f, src):
    return f[4:].rsplit("_", 1)[0] if src == "rdd2022" else "CRACK500"

def load(row):
    src, f, split = row
    im = Image.open(f"{P}/images/{split}/{f}.jpg")
    W, H = im.size
    im.draft("L", (160, 160))
    bright = float(np.asarray(im.convert("L")).mean())
    boxes = []
    for line in open(f"{P}/labels/{split}/{f}.txt"):
        c, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        boxes.append((f, int(c), cx, cy, w * W, h * H))
    return (f, src, group_of(f, src), split, W, H, bright, len(boxes)), boxes

if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    rows = [(r["source"], r["file"], r["split"]) for r in csv.DictReader(open(f"{P}/manifest_defects.csv"))]
    with Pool() as pool:
        out = pool.map(load, rows, chunksize=64)

    imgs = pd.DataFrame([o[0] for o in out],
                        columns=["file", "source", "group", "split", "W", "H", "brightness", "n_boxes"])
    boxes = pd.DataFrame([b for o in out for b in o[1]],
                         columns=["file", "cls", "cx", "cy", "px_w", "px_h"])
    boxes = boxes.merge(imgs[["file", "source", "group", "split"]], on="file")
    boxes["cls"] = boxes["cls"].map(NAMES)
    boxes["size"] = np.sqrt(boxes.px_w * boxes.px_h)
    boxes["bucket"] = pd.cut(boxes["size"], [0, 32, 96, 1e9], labels=["small", "medium", "large"])
    imgs.to_csv("data/interim/eda_images.csv", index=False)
    boxes.to_csv("data/interim/eda_boxes.csv", index=False)

    # 1. Class balance
    counts = boxes.pivot_table(index="group", columns="cls", values="file", aggfunc="size", fill_value=0)
    t1 = imgs.groupby("group").agg(images=("file", "size"),
                                   background=("n_boxes", lambda s: round((s == 0).mean(), 3)))
    t1 = t1.join(counts)
    t1["boxes_per_img"] = ((t1["Pothole"] + t1["Crack"]) / t1["images"]).round(2)
    print("\n== Class balance by country/source ==\n", t1.to_string())

    # 2. Box sizes at training scale (px, longest side 640)
    print("\n== Box size buckets (share of boxes; small < 32 px, large > 96 px) ==")
    print(pd.crosstab([boxes.source, boxes.cls], boxes.bucket, normalize="index").round(3).to_string())
    print("\nMedian box size (px):\n", boxes.groupby(["source", "cls"])["size"].median().round(1).to_string())

    # 3. Position in frame
    print("\n== Box centre height (0 = top, 1 = bottom), RDD2022 ==")
    print(boxes[boxes.source == "rdd2022"].groupby("cls")["cy"].describe()[["25%", "50%", "75%"]].round(2).to_string())

    # 4. Lighting
    t4 = imgs.groupby("group").agg(median=("brightness", "median"),
                                   dark=("brightness", lambda s: round((s < 60).mean(), 3)),
                                   very_bright=("brightness", lambda s: round((s > 200).mean(), 3)))
    print("\n== Brightness (0-255; dark < 60, very bright > 200) ==\n", t4.round(1).to_string())

    # Figures
    counts.plot.bar(stacked=True, figsize=(8, 4), color=["#2e8b57", "#c0392b"])
    plt.ylabel("boxes"); plt.title("Defect boxes by country / source"); plt.tight_layout()
    plt.savefig(f"{FIG}/class_balance.png", dpi=150); plt.close()

    bins = np.logspace(0, 3, 60)
    for (src, cls), g in boxes.groupby(["source", "cls"]):
        plt.hist(g["size"], bins=bins, histtype="step", label=f"{src} {cls}")
    for x in (32, 96):
        plt.axvline(x, color="grey", ls="--")
    plt.xscale("log"); plt.xlabel("box size, sqrt(w*h) px at 640"); plt.ylabel("boxes")
    plt.legend(); plt.tight_layout(); plt.savefig(f"{FIG}/box_sizes.png", dpi=150); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, src in zip(ax, ["rdd2022", "crack500"]):
        g = boxes[boxes.source == src]
        a.hist2d(g.cx, g.cy, bins=40, range=[[0, 1], [0, 1]], cmap="magma")
        a.invert_yaxis(); a.set_title(f"{src} box centres"); a.set_xlabel("x"); a.set_ylabel("y")
    plt.tight_layout(); plt.savefig(f"{FIG}/box_centres.png", dpi=150); plt.close()

    for grp, g in imgs.groupby("group"):
        plt.hist(g.brightness, bins=50, range=(0, 255), histtype="step", density=True, label=grp)
    plt.xlabel("mean brightness"); plt.ylabel("density"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f"{FIG}/brightness.png", dpi=150); plt.close()