import json, sys, numpy as np
rows = [r for r in json.load(open(sys.argv[1])) if r["status"] != "invalid" and r["results"]]
c = ["ppo_a_u04600", "ppo_b_u3000", "ppo_c_u05000"]
s = {n: (np.mean([a["native_position"] for r in rows for a in r["results"] if a["name"] == n]),
         sum(a["native_position"] == 1 for r in rows for a in r["results"] if a["name"] == n)) for n in c}
best = min(v[0] for v in s.values())
tied = [n for n in c if s[n][0] <= best + 0.1]
w = max(tied, key=lambda n: (s[n][1], -s[n][0]))
print(w)
print(f"# winner rule: lowest mean pos; within 0.1 -> most wins. stats {s}; tied {tied}", file=sys.stderr)
