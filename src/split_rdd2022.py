import csv, os, random, sys
import numpy as np

CSV, OUT = "data/interim/rdd2022_images.csv", "configs/rdd2022_split.csv"
NEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SEED, RATIOS = 42, {"train": 0.70, "val": 0.15, "test": 0.15}

by_country = {}
for r in csv.DictReader(open(CSV)):
    by_country.setdefault(r["path"].split("/")[4], []).append(r)

rows = []
for country, rs in sorted(by_country.items()):
    bits = np.array([[int(b) for b in bin(int(r["phash"], 16))[2:].zfill(64)] for r in rs],
                    dtype=np.float32)
    n, parent = len(rs), list(range(len(rs)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for s in range(0, n, 2000):
        A = bits[s:s + 2000]
        d = A @ (1 - bits).T + (1 - A) @ bits.T
        for i, j in zip(*np.nonzero(d <= NEAR)):
            if i + s < j:
                parent[find(i + s)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    groups = list(groups.values())
    random.Random(SEED).shuffle(groups)
    groups.sort(key=len, reverse=True)   # largest first; ties stay shuffled

    filled = dict.fromkeys(RATIOS, 0)
    for gid, g in enumerate(groups):
        split = max(RATIOS, key=lambda k: RATIOS[k] * n - filled[k])
        filled[split] += len(g)
        if gid == 0:
            first = split
        rows += [(os.path.basename(rs[i]["path"]), country, split, f"{country}_{gid}") for i in g]
    print(f"{country:16} {len(groups):5} groups | share {({k: round(v / n, 3) for k, v in filled.items()})} "
          f"| largest group {len(groups[0])} -> {first}")

with open(OUT, "w", newline="") as f:
    csv.writer(f).writerows([("image", "country", "split", "group")] + sorted(rows))