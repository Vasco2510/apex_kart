"""Race agent manifests through the library's own run_race, the path a real competition would use."""
from __future__ import annotations
import argparse
import collections
import json
import os
import random
import shutil
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

os.environ.setdefault("SDL_VIDEO_HIGHDPI_DISABLED", "1")
sys.path.insert(0, str(Path(__file__).parent.parent))
from racer.bench_teacher import TRACKS


MIN_LIMIT = 900.0   # Wall seconds; real races take 2-10 min.


def one_race(job, attempts=2):
    """Each race runs in its own process group under a wall-clock limit.

    Engines can hang in their rendering setup when another app holds the GPU (seen overnight with a game
    open: three races stuck for ten hours at 0% CPU). action_timeout does not cover that, so a race that
    overruns is killed with all its engine and agent processes, then retried once.
    """
    out, max_seconds = Path(job[5]), job[7]
    limit = max(MIN_LIMIT, 3*max_seconds)
    for attempt in range(attempts):
        shutil.rmtree(out, ignore_errors=True)
        proc = subprocess.Popen([sys.executable, __file__, "--one", json.dumps(job)], start_new_session=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            continue
        try:
            return json.loads((out/"row.json").read_text())
        except (OSError, ValueError) as e:
            error = f"no row: {e}"
            break
    else:
        error = f"hung {attempts}x for {limit:.0f}s"
    return {"track": job[1], "seed": job[2], "status": "invalid", "error": error, "results": []}


def _one_race(job):
    from stk_agent.config import RaceSettings
    from stk_agent.evaluation import run_race
    manifests, track, seed, slots, kart, out, laps, max_seconds = job
    # "name@rev" races the track in reverse: a layout the agent has not seen, from known scenery.
    name, _, direction = track.partition("@")
    settings = RaceSettings(track=name, seed=seed, kart=kart, laps=laps, player_slot=0, max_seconds=max_seconds,
                            reverse=direction == "rev")
    try:
        report = run_race(manifests, settings, out, slots=slots, action_timeout=30.0)
        row = {"track": track, "seed": seed, "status": report["status"], "results": report["results"]}
    except Exception as e:
        row = {"track": track, "seed": seed, "status": "invalid", "error": str(e)[:300], "results": []}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out)/"row.json").write_text(json.dumps(row))


def wilson(wins, n, z=1.96):
    """95% interval, because a win rate from a few dozen races is far from exact."""
    if not n:
        return 0.0, 0.0
    p = wins/n
    d = 1 + z*z/n
    c = (p + z*z/(2*n))/d
    h = z*((p*(1-p)/n + z*z/(4*n*n))**0.5)/d
    return max(0.0, c-h), min(1.0, c+h)


def summarize(rows):
    table = collections.defaultdict(lambda: {"races": 0, "wins": 0, "finished": 0, "positions": [], "times": [],
                                             "tracks": collections.defaultdict(list)})
    invalid = [r for r in rows if r["status"] == "invalid"]
    for r in rows:
        for a in r["results"]:
            t = table[a["name"]]
            t["races"] += 1
            t["wins"] += a["native_position"] == 1
            t["finished"] += bool(a["finished"])
            t["positions"].append(a["native_position"])
            t["tracks"][r["track"]].append(a["native_position"])
            if a["finish_time"]:
                t["times"].append(a["finish_time"])
    for name, t in table.items():
        low, high = wilson(t["wins"], t["races"])
        print(f"{name:26s} races {t['races']:3d}  wins {t['wins']:3d} ({100*t['wins']/t['races']:3.0f}%, 95% CI {100*low:.0f}-{100*high:.0f}%)  "
              f"finished {t['finished']:3d}  mean pos {np.mean(t['positions']):.2f}")
    for name, t in table.items():
        print(f"\n{name} by track (positions):")
        for track, pos in sorted(t["tracks"].items()):
            print(f"  {track:22s} {pos}")
    if invalid:
        print(f"\nINVALID races: {len(invalid)}", [(r['track'], r.get('error', '')[:120]) for r in invalid[:5]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--kart", default="random")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=300.0, help="A racer still out after this has lost anyway")
    ap.add_argument("--rng-seed", type=int, default=0, help="Change it to race on fresh seeds")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.rng_seed)
    n = len(args.manifests)
    jobs = []
    for track in args.tracks:
        for s in range(args.seeds):
            seed = rng.randrange(2**31)
            # Grid slots rotate so no agent keeps the pole position.
            slots = [(i+s) % max(n, 4) for i in range(n)]
            jobs.append(([str(Path(m).resolve()) for m in args.manifests], track, seed, slots, args.kart,
                         str(out/f"{track}_{s}"), args.laps, args.max_seconds))
    rows = []
    with ThreadPoolExecutor(args.workers) as pool:
        for future in as_completed([pool.submit(one_race, j) for j in jobs]):
            r = future.result()
            rows.append(r)
            print(f"{len(rows)}/{len(jobs)} {r['track']:22s} {r['status']:10s} "
                  + " ".join(f"{a['name']}:{a['native_position']}" for a in r["results"]), flush=True)
            (out/"results.json").write_text(json.dumps(rows))
    summarize(rows)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        _one_race(json.loads(sys.argv[2]))
    else:
        main()
