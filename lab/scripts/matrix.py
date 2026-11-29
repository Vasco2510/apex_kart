import json, sys, itertools
import numpy as np
rows = [r for r in json.load(open(sys.argv[1])) if r["status"] != "invalid" and r["results"]]
names = sys.argv[2].split(",")
rng = np.random.default_rng(0)
print("Pairwise: row ahead of column (races won head-to-head / n), mean pos diff row-col [95% CI]")
for a, b in itertools.permutations(names, 2):
    d = np.array([{x["name"]: x["native_position"] for x in r["results"]}[a] - {x["name"]: x["native_position"] for x in r["results"]}[b] for r in rows])
    bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    print(f"  {a:13s} vs {b:13s} ahead {sum(d<0):2d}/{len(d)}  diff {d.mean():+.2f} [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}]")
