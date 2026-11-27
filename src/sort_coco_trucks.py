import csv, json, math, os, random
import torch
from PIL import Image, ImageDraw
import open_clip

ROOT, OUT, MIN_SIZE, PAD, CONF = "data/raw/coco", "data/interim/trucks", 32, 0.1, 0.85
LIGHT = ["a photo of a pickup truck", "a photo of a van", "a photo of an SUV",
         "a photo of a small delivery van"]
HEAVY = ["a photo of a semi-trailer truck", "a photo of a dump truck", "a photo of a box truck",
         "a photo of a tanker truck", "a photo of a garbage truck", "a photo of a cement mixer truck",
         "a photo of a fire truck", "a photo of a large lorry"]
os.makedirs(f"{OUT}/crops", exist_ok=True)

# 1. Crop every non-crowd truck box in the vehicle subset
rows = []
for split in ["train2017", "val2017"]:
    d = json.load(open(f"{ROOT}/annotations/instances_{split}.json"))
    truck = next(c["id"] for c in d["categories"] if c["name"] == "truck")
    keep = {int(l) for l in open(f"configs/coco_vehicle_ids_{split}.txt") if l.strip()}
    imgs = {i["id"]: i for i in d["images"]}
    for a in d["annotations"]:
        if a["category_id"] != truck or a["iscrowd"] or a["image_id"] not in keep:
            continue
        x, y, w, h = a["bbox"]
        path = f"{OUT}/crops/{a['id']}.jpg"
        if not os.path.exists(path):
            im = Image.open(f"{ROOT}/images/{split}/{imgs[a['image_id']]['file_name']}").convert("RGB")
            im.crop((max(0, x - w * PAD), max(0, y - h * PAD),
                     min(im.width, x + w * (1 + PAD)), min(im.height, y + h * (1 + PAD)))).save(path, quality=90)
        rows.append(dict(ann_id=a["id"], image_id=a["image_id"], split=split,
                         size=round(math.sqrt(w * h), 1), crop=path))
print(f"{len(rows)} truck crops")

# 2. CLIP zero-shot: probability of 'heavy' = summed probability of the heavy descriptions
device = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tok = open_clip.get_tokenizer("ViT-B-32")
model = model.to(device).eval()
with torch.no_grad():
    t = model.encode_text(tok(LIGHT + HEAVY).to(device))
    t /= t.norm(dim=-1, keepdim=True)
    for i in range(0, len(rows), 64):
        batch = rows[i:i + 64]
        x = torch.stack([preprocess(Image.open(r["crop"]).convert("RGB")) for r in batch]).to(device)
        f = model.encode_image(x)
        f /= f.norm(dim=-1, keepdim=True)
        p = (100 * f @ t.T).softmax(dim=-1)[:, len(LIGHT):].sum(-1).cpu().tolist()
        for r, ph in zip(batch, p):
            r["p_heavy"] = round(ph, 3)

for r in rows:
    r["guess"] = "heavy" if r["p_heavy"] >= 0.5 else "light"
    r["status"] = ("small" if r["size"] < MIN_SIZE else
                   "confident" if max(r["p_heavy"], 1 - r["p_heavy"]) >= CONF else "review")

with open(f"{OUT}/truck_labels.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

for s in ["small", "confident", "review"]:
    sel = [r for r in rows if r["status"] == s]
    print(f"{s:9} {len(sel):5} | guessed heavy {sum(r['guess'] == 'heavy' for r in sel):5}")

# 3. Contact sheets of confident guesses, to judge whether they can be trusted
random.seed(0)
for g in ["heavy", "light"]:
    pool = [r for r in rows if r["status"] == "confident" and r["guess"] == g]
    sheet = Image.new("RGB", (1200, 800), "white")
    draw = ImageDraw.Draw(sheet)
    for k, r in enumerate(random.sample(pool, min(24, len(pool)))):
        im = Image.open(r["crop"])
        im.thumbnail((190, 170))
        sheet.paste(im, ((k % 6) * 200 + 5, (k // 6) * 200 + 5))
        draw.text(((k % 6) * 200 + 5, (k // 6) * 200 + 180), f"{r['ann_id']}  p={r['p_heavy']}", fill="black")
    sheet.save(f"{OUT}/sheet_confident_{g}.jpg")