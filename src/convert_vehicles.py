import csv, glob, json, os, random
import xml.etree.ElementTree as ET
from multiprocessing import Pool
import yaml
from PIL import Image, ImageDraw

OUT, MAX_SIDE, STEP, SEED, VAL_FRAC = "data/processed/vehicles", 640, 10, 42, 0.15
COCO, DETRAC = "data/raw/coco", "data/raw/ua-detrac"
cmap = yaml.safe_load(open("configs/vehicle_class_map.yaml"))

FORCE_TRAIN = {"MVI_41063", "MVI_41073"}

def save(im, name, split, boxes):
    W, H = im.size
    s = min(1.0, MAX_SIDE / max(W, H))
    if s < 1:
        im = im.resize((round(W * s), round(H * s)), Image.LANCZOS)
    os.makedirs(f"{OUT}/images/{split}", exist_ok=True)
    os.makedirs(f"{OUT}/labels/{split}", exist_ok=True)
    im.save(f"{OUT}/images/{split}/{name}.jpg", quality=90)
    lines, counts = [], [0, 0, 0]
    for c, x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            lines.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                         f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
            counts[c] += 1
    with open(f"{OUT}/labels/{split}/{name}.txt", "w") as f:
        f.write("".join(l + "\n" for l in lines))
    return [name, split] + counts

def coco(job):
    path, image_id, split, boxes = job
    return ["coco"] + save(Image.open(path).convert("RGB"), f"coco_{image_id}", split, boxes)

def detrac(job):
    seq, num, path, boxes, ignored, split = job
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    for box in ignored:
        d.rectangle(box, fill=(114, 114, 114))   # grey out unlabelled regions
    return ["ua-detrac"] + save(im, f"detrac_{seq}_{num:05d}", split, boxes)

if __name__ == "__main__":
    rng = random.Random(SEED)

    # ---- COCO: pool train2017 + val2017, random 70/15/15
    coco_jobs, crowd_skipped = [], 0
    for cs in ["train2017", "val2017"]:
        d = json.load(open(f"{COCO}/annotations/instances_{cs}.json"))
        cats = {c["id"]: cmap["coco"][c["name"]] for c in d["categories"] if c["name"] in cmap["coco"]}
        keep = {int(l) for l in open(f"configs/coco_vehicle_ids_{cs}.txt") if l.strip()}
        boxes, crowd = {}, set()
        for a in d["annotations"]:
            if a["image_id"] in keep and a["category_id"] in cats:
                if a["iscrowd"]:
                    crowd.add(a["image_id"])
                x, y, w, h = a["bbox"]
                boxes.setdefault(a["image_id"], []).append((cats[a["category_id"]], x, y, x + w, y + h))
        imgs = {i["id"]: i for i in d["images"]}
        crowd_skipped += len(keep & crowd)
        coco_jobs += [(f"{COCO}/images/{cs}/{imgs[i]['file_name']}", i, cs, boxes[i])
                      for i in sorted(keep - crowd)]
    rng.shuffle(coco_jobs)
    n = len(coco_jobs)
    coco_jobs = [(p, i, "train" if k < 0.70 * n else "val" if k < 0.85 * n else "test", b)
                 for k, (p, i, cs, b) in enumerate(coco_jobs)]
    with open("configs/coco_split.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image_id", "split")] + sorted((j[1], j[2]) for j in coco_jobs))
    print(f"COCO: {n} images, {crowd_skipped} skipped for vehicle crowd boxes")

    # ---- UA-DETRAC: official test kept; val = whole locations from official train
    def parse(xml_path):
        r = ET.parse(xml_path).getroot()
        ign = r.find("ignored_region")
        ignored = [(float(b.get("left")), float(b.get("top")),
                    float(b.get("left")) + float(b.get("width")), float(b.get("top")) + float(b.get("height")))
                   for b in (ign.findall("box") if ign is not None else [])]
        return r.get("name"), r.findall("frame"), ignored

    train_xml = sorted(glob.glob(f"{DETRAC}/DETRAC-Train-Annotations-XML/*.xml"))
    test_xml = sorted(glob.glob(f"{DETRAC}/DETRAC-Test-Annotations-XML/*.xml"))
    frames_per_loc = {}
    for x in train_xml:
        seq, frames, _ = parse(x)
        frames_per_loc[seq[:7]] = frames_per_loc.get(seq[:7], 0) + len(frames)
    locs = sorted(frames_per_loc)
    rng.shuffle(locs)
    total, val_locs, filled = sum(frames_per_loc.values()), set(), 0
    for loc in locs:
        if filled < VAL_FRAC * total:
            val_locs.add(loc)
            filled += frames_per_loc[loc]

    detrac_jobs, seq_split = [], []
    for x in train_xml + test_xml:
        seq, frames, ignored = parse(x)
        split = ("test" if x in test_xml else "train" if seq in FORCE_TRAIN or seq[:7] not in val_locs else "val")
        seq_split.append((seq, split))
        for fr in frames:
            num = int(fr.get("num"))
            if (num - 1) % STEP:
                continue
            boxes = []
            for t in fr.iter("target"):
                b, vt = t.find("box"), t.find("attribute").get("vehicle_type")
                if vt not in cmap["ua_detrac"]:
                    raise ValueError(f"unmapped vehicle type {vt!r} in {seq}")
                l, tp = float(b.get("left")), float(b.get("top"))
                boxes.append((cmap["ua_detrac"][vt], l, tp, l + float(b.get("width")), tp + float(b.get("height"))))
            detrac_jobs.append((seq, num, f"{DETRAC}/DETRAC-Images/{seq}/img{num:05d}.jpg", boxes, ignored, split))
    with open("configs/ua_detrac_split.csv", "w", newline="") as f:
        csv.writer(f).writerows([("sequence", "split")] + sorted(seq_split))
    print(f"UA-DETRAC: {len(detrac_jobs)} frames (every {STEP}th) | val locations: {sorted(val_locs)}")

    with Pool() as pool:
        rows = pool.map(coco, coco_jobs, chunksize=32) + pool.map(detrac, detrac_jobs, chunksize=32)

    with open(f"{OUT}/manifest_vehicles.csv", "w", newline="") as f:
        csv.writer(f).writerows([("source", "file", "split", "car", "bus", "truck")] + rows)
    for src in ("coco", "ua-detrac"):
        for split in ("train", "val", "test"):
            r = [x for x in rows if x[0] == src and x[2] == split]
            print(f"{src:9} {split:5} {len(r):6} imgs | car {sum(x[3] for x in r):6} | "
                  f"bus {sum(x[4] for x in r):5} | truck {sum(x[5] for x in r):5}")