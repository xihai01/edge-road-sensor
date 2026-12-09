import glob, random, sys
from PIL import Image, ImageDraw

prefix = sys.argv[1]                       # e.g. c500_ or rdd_
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
COL = {0: "blue", 1: "orange", 2: "purple", 3: "red", 4: "lime"}
paths = random.sample(glob.glob(f"data/processed/*/images/*/{prefix}*.jpg"), 12)
sheet = Image.new("RGB", (1600, 1200), "white")
for k, p in enumerate(paths):
    im = Image.open(p).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    for line in open(p.replace("/images/", "/labels/")[:-4] + ".txt"):
        c, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        d.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H],
                    outline=COL[int(c)], width=3)
    im.thumbnail((400, 400))
    sheet.paste(im, ((k % 4) * 400, (k // 4) * 400))
sheet.save(f"data/interim/preview_{prefix.rstrip('_')}.jpg")