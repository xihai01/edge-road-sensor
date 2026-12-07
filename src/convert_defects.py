import csv, glob, math, os
from multiprocessing import Pool
import numpy as np, cv2, yaml
import xml.etree.ElementTree as ET
from PIL import Image

OUT, MAX_SIDE = "data/processed/defects", 640
C500_MIN_AREA = 50   # px: smaller crack fragments are specks
C500_SEG = 160       # px: max length of one box along a sparse crack
C500_FILL = 0.15     # components filling less of their box than this get segmented

cmap = yaml.safe_load(open("configs/rdd2022_class_map.yaml"))
excluded = set(cmap.pop("exclude_subsets", []))
rdd_split = {r["image"]: r["split"] for r in csv.DictReader(open("configs/rdd2022_split.csv"))}
c500_split = {r["photo"]: r["split"] for r in csv.DictReader(open("configs/crack500_split.csv"))}

def save(img_path, name, split, boxes):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    s = min(1.0, MAX_SIDE / max(W, H))
    if s < 1:
        im = im.resize((round(W * s), round(H * s)), Image.LANCZOS)
    os.makedirs(f"{OUT}/images/{split}", exist_ok=True)
    os.makedirs(f"{OUT}/labels/{split}", exist_ok=True)
    im.save(f"{OUT}/images/{split}/{name}.jpg", quality=90)
    lines = []
    for c, x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                         f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    with open(f"{OUT}/labels/{split}/{name}.txt", "w") as f:
        f.write("".join(l + "\n" for l in lines))
    n3 = sum(l.startswith("3 ") for l in lines)
    return name, split, n3, len(lines) - n3

def rdd(job):
    xml_path, img_path = job
    stem = os.path.splitext(os.path.basename(img_path))[0]
    boxes = []
    for o in ET.parse(xml_path).getroot().iter("object"):
        code = o.find("name").text
        if code not in cmap:
            raise ValueError(f"unmapped class {code!r} in {xml_path}")
        if cmap[code] is None:
            continue
        b = o.find("bndbox")
        boxes.append((cmap[code], *[float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]))
    return ("rdd2022",) + save(img_path, f"rdd_{stem}", rdd_split[stem + ".jpg"], boxes)

def crack_boxes(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), connectivity=8)
    boxes = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < C500_MIN_AREA:
            continue
        if area / (w * h) >= C500_FILL or max(w, h) <= C500_SEG:
            boxes.append((4, x, y, x + w, y + h))
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == k)
        along = xs if w >= h else ys
        edges = np.linspace(0, max(w, h), math.ceil(max(w, h) / C500_SEG) + 1)
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            m = (along >= a) & ((along < b) if i < len(edges) - 2 else True)
            if m.sum() >= 10:
                boxes.append((4, x + xs[m].min(), y + ys[m].min(), x + xs[m].max() + 1, y + ys[m].max() + 1))
    return [b for b in boxes if (b[3] - b[1]) * (b[4] - b[2]) >= 256]

def c500(job):
    img_path, mask_path = job
    stem = os.path.splitext(os.path.basename(img_path))[0]
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    assert Image.open(img_path).size == (mask.shape[1], mask.shape[0]), img_path
    return ("crack500",) + save(img_path, f"c500_{stem}", c500_split[stem.rsplit("_", 2)[0]], crack_boxes(mask))

if __name__ == "__main__":
    root = "data/raw/rdd2022/RDD2022"
    keep = lambda p: p.split("/")[4] not in excluded
    imgs = {os.path.splitext(os.path.basename(p))[0]: p
            for p in glob.glob(f"{root}/*/train/**/*.jpg", recursive=True) if keep(p)}
    rdd_jobs = [(x, imgs[os.path.splitext(os.path.basename(x))[0]])
                for x in sorted(glob.glob(f"{root}/*/train/**/*.xml", recursive=True)) if keep(x)]
    seen, c500_jobs = set(), []
    for split in ("traincrop", "valcrop", "testcrop"):
        for m in sorted(glob.glob(f"data/raw/crack500/CRACK500/{split}/*.png")):
            name = os.path.basename(m)
            if name not in seen:          # 4 crops appear in two official folders
                seen.add(name)
                c500_jobs.append((m[:-4] + ".jpg", m))

    with Pool() as pool:
        rows = pool.map(rdd, rdd_jobs, chunksize=32) + pool.map(c500, c500_jobs, chunksize=32)

    with open(f"{OUT}/manifest_defects.csv", "w", newline="") as f:
        csv.writer(f).writerows([("source", "file", "split", "potholes", "cracks")] + rows)
    for src in ("rdd2022", "crack500"):
        for split in ("train", "val", "test"):
            r = [x for x in rows if x[0] == src and x[2] == split]
            print(f"{src:9} {split:5} {len(r):6} imgs | potholes {sum(x[3] for x in r):6} | "
                  f"cracks {sum(x[4] for x in r):6} | background {sum(x[3] + x[4] == 0 for x in r):6}")