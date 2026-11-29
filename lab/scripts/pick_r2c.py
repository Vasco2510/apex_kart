import json, re, sys, glob, os
log, d = sys.argv[1], sys.argv[2]
r = [json.loads(l) for l in open(log)]
snaps = sorted(int(re.search(r"u(\d+)\.pt$", p).group(1)) for p in glob.glob(os.path.join(d, "model_u*.pt")))
rows = []
for n in snaps:
    w = [x["position"] for x in r if n - 200 < x["update"] <= n + 200 and "position" in x]
    rows.append((n, len(w), sum(w) / len(w) if w else float("nan")))
ok = sorted([x for x in rows if x[1] >= 200], key=lambda x: x[2])
A = ok[0]; B = next(x for x in ok[1:] if abs(x[0] - A[0]) >= 400)
print("snapshot  n_updates_in_window  mean_position   (window (N-200, N+200])")
for n, c, m in rows:
    print(f"u{n:05d}  {c:4d}  {m:.3f}" + ("  <- A" if n == A[0] else "  <- B" if n == B[0] else "") + ("" if c >= 200 else "  (excluded: <200)"))
print(f"CHOICE A=u{A[0]:05d} B=u{B[0]:05d}")
