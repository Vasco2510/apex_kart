import json, sys, collections
import numpy as np
rows = json.load(open(sys.argv[1]))
ref, cands = "student5a", sys.argv[2].split(",")
valid = [r for r in rows if r["status"] != "invalid" and r["results"]]
print(f"races {len(rows)} valid {len(valid)}; invalid:", [(r["track"], r["seed"], r.get("error")) for r in rows if r not in valid])
t = collections.defaultdict(lambda: dict(pos=[], fin=0, w=0, pod=0))
for r in valid:
    for a in r["results"]:
        s = t[a["name"]]; p = a["native_position"]
        s["pos"].append(p); s["fin"] += bool(a["finished"]); s["w"] += p == 1; s["pod"] += p <= 3
for n, s in sorted(t.items(), key=lambda kv: np.mean(kv[1]["pos"])):
    print(f"{n:11s} meanpos {np.mean(s['pos']):.2f}  finished {s['fin']}/{len(s['pos'])}  wins {s['w']}  podiums {s['pod']}")
rng = np.random.default_rng(0)
tracks = sorted({r["track"] for r in valid})
for c in cands:
    d, per = [], collections.defaultdict(list)
    for r in valid:
        m = {a["name"]: a["native_position"] for a in r["results"]}
        if c in m and ref in m:
            d.append(m[c] - m[ref]); per[r["track"]].append(m[c] - m[ref])
    d = np.array(d); bs = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    tm = {k: np.mean(v) for k, v in per.items()}
    print(f"{c}-{ref} pos {d.mean():+.2f} 95% CI [{np.percentile(bs,2.5):+.2f}, {np.percentile(bs,97.5):+.2f}] "
          f"(races: {c} ahead {sum(d<0)}, behind {sum(d>0)}; tracks by mean: {c} better {sum(v<0 for v in tm.values())}, "
          f"worse {sum(v>0 for v in tm.values())}, tie {sum(v==0 for v in tm.values())})")
    print("   per-track mean diff:", {k: round(v, 2) for k, v in sorted(tm.items(), key=lambda kv: kv[1])})
print("Races where a candidate did NOT finish and student5a did:")
for r in valid:
    m = {a["name"]: a for a in r["results"]}
    for c in cands:
        if c in m and ref in m and not m[c]["finished"] and m[ref]["finished"]:
            print(f"   {r['track']:22s} seed {r['seed']:>11} {c:11s} dist {m[c]['overall_distance']:.0f} vs 5a {m[ref]['overall_distance']:.0f} (5a time {m[ref]['finish_time']:.0f}s)")
print("Per-track mean position:")
for tr in tracks:
    rs = [r for r in valid if r["track"] == tr]
    pm = collections.defaultdict(list); fm = collections.Counter()
    for r in rs:
        for a in r["results"]:
            pm[a["name"]].append(a["native_position"]); fm[a["name"]] += bool(a["finished"])
    print(f"   {tr:22s} " + "  ".join(f"{n} {np.mean(p):.1f} ({fm[n]}/{len(p)})" for n, p in sorted(pm.items())))
