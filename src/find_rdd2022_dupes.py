import glob, os, csv
import numpy as np
from multiprocessing import Pool
from PIL import Image
import imagehash

ROOT, OUT, NEAR = "data/raw/rdd2022/RDD2022", "data/interim/rdd2022_images.csv", 10

def info(p):
    im = Image.open(p)
    w, h = im.size
    im.draft("L", (256, 256))          # fast decode at reduced size
    im = im.convert("L")
    return p, str(imagehash.phash(im)), round(float(np.asarray(im).mean()), 1), w, h

if __name__ == "__main__":
    if not os.path.exists(OUT):
        paths = [p for p in sorted(glob.glob(f"{ROOT}/*/train/**/*.jpg", recursive=True))
                 if "/China_Drone/" not in p]
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with Pool() as pool:
            rows = pool.map(info, paths, chunksize=64)
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerows([("path", "phash", "brightness", "width", "height")] + rows)

    by_country = {}
    for r in csv.DictReader(open(OUT)):
        by_country.setdefault(r["path"].split("/")[4], []).append(r)

    for country, rs in sorted(by_country.items()):
        bits = np.array([[int(b) for b in bin(int(r["phash"], 16))[2:].zfill(64)] for r in rs],
                        dtype=np.float32)
        n, parent, pairs = len(bits), list(range(len(bits))), 0
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for s in range(0, n, 2000):
            A = bits[s:s + 2000]
            d = A @ (1 - bits).T + (1 - A) @ bits.T      # Hamming distances
            for i, j in zip(*np.nonzero(d <= NEAR)):
                if i + s < j:
                    pairs += 1
                    parent[find(i + s)] = find(j)
        groups = {}
        for i in range(n):
            groups.setdefault(find(i), []).append(i)
        multi = sorted((g for g in groups.values() if len(g) > 1), key=len, reverse=True)
        share = sum(map(len, multi)) / n
        print(f"{country:16} {n:6} imgs | near pairs {pairs:6} | in a near-dup group {share:6.1%} "
              f"| largest group {len(multi[0]) if multi else 1}")
        if multi:
            print("   largest group e.g.:", [os.path.basename(rs[i]["path"]) for i in multi[0][:3]])