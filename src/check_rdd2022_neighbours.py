import glob, os, random, statistics
from PIL import Image
import imagehash

random.seed(0)
N, NEAR = 300, 10   # pairs sampled per country; hash distance counted as "near-identical"
root = "data/raw/rdd2022/RDD2022"

def h(p):
    return imagehash.phash(Image.open(p))

for country in sorted(glob.glob(f"{root}/*/")):
    name = os.path.basename(country.rstrip("/"))
    if name == "China_Drone":
        continue
    imgs = sorted(glob.glob(f"{country}train/**/*.jpg", recursive=True))
    starts = random.sample(range(len(imgs) - 1), min(N, len(imgs) - 1))
    nb = [h(imgs[i]) - h(imgs[i + 1]) for i in starts]
    rnd = [h(a) - h(b) for a, b in (random.sample(imgs, 2) for _ in range(N))]
    print(f"{name:16} e.g. {os.path.basename(imgs[0])}")
    print(f"  neighbours: median {statistics.median(nb):4.1f} | near-identical {sum(d <= NEAR for d in nb) / N:5.1%}")
    print(f"  random:     median {statistics.median(rnd):4.1f} | near-identical {sum(d <= NEAR for d in rnd) / N:5.1%}")