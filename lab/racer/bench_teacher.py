"""Race the privileged teacher across every track without copying frames."""
from __future__ import annotations
import argparse
import dataclasses
import json
import multiprocessing as mp
import multiprocessing.util
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

os.environ.setdefault("SDL_VIDEO_HIGHDPI_DISABLED", "1")

# "mines" is excluded: loading it always segfaults PySuperTuxKart2 0.7.4 on this Mac
# (TrackObjectPresentationBillboard::updateGraphics, null active camera).
TRACKS = ("abyss black_forest candela_city cocoa_temple cornfield_crossing fortmagma gran_paradiso_island hacienda "
          "lighthouse minigolf olivermath ravenbridge_mansion sandtrack scotland snowmountain snowtuxpeak "
          "stk_enterprise volcano_island xr591 zengarden").split()
_engine = None


def _init():
    global _engine
    from stk_agent.config import RaceSettings
    from stk_agent.engine import Engine
    _engine = Engine(RaceSettings(quality="ld", width=160, height=90))
    # A pool worker joins its non-daemon children on exit, so an open engine would block shutdown forever.
    mp.util.Finalize(None, lambda: _engine.close(force=True), exitpriority=10)


def race(job):
    """One race; a dead engine is reported as a row and replaced, never left to block the pool."""
    try:
        return _race(job)
    except Exception as e:
        _engine.close(force=True)
        _init()
        return {"track": job[0], "seed": job[1], "slot": job[2], "kart": None, "finished": False, "position": 8,
                "time": None, "used": dict.fromkeys(("nitro", "drift", "fire", "rescue", "brake"), 0),
                "distance": 0.0, "offroad": 0.0, "speed": 0.0, "error": str(e)[:200]}


def _race(job):
    from stk_agent.config import Participant, RaceSettings
    from stk_agent.env import kart_state
    from stk_agent.types import ACTION_NAMES
    from .teacher import Params, Teacher, pulse
    track, seed, slot, overrides = job[:4]
    reverse = len(job) > 4 and job[4]
    settings = RaceSettings(track=track, seed=seed, quality="ld", width=160, height=90, max_seconds=420.0,
                            reverse=reverse)
    start = _engine.reset([Participant("a", slot)], settings)
    teacher = Teacher(start["track"], slot, Params(**overrides))
    snap = start["snapshot"]
    action, used = None, {"nitro": 0, "drift": 0, "fire": 0, "rescue": 0, "brake": 0}
    offroad, speed, steps = 0, 0.0, 0
    while True:
        if snap["frame_id"] % 2 == 0:
            label = pulse(teacher.act(snap["state"]), action is not None and action["fire"])
            action = {name: label[name] for name in ACTION_NAMES}
            teacher.observe(action)
            for key in used:
                used[key] += bool(action[key])
            if snap["frame_id"] > 301:
                k = kart_state(snap["state"], slot)
                offroad += not k["is_on_road"]
                speed += k["speed"]
                steps += 1
        snap = _engine.step({"a": action}, render=False)
        k = kart_state(snap["state"], slot)
        if k["has_finished_race"] or snap["sim_time"] >= settings.max_seconds or not snap["running"]:
            break
    return {"track": track, "seed": seed, "slot": slot, "kart": start["roster"][slot]["kart"],
            "finished": bool(k["has_finished_race"]), "position": k["position"],
            "time": k["finish_time"] if k["has_finished_race"] else None, "used": used,
            "distance": k["overall_distance"], "offroad": offroad/max(steps, 1), "speed": speed/max(steps, 1)}


def run(tracks, seeds, overrides=None, workers=8, slot=None, reverse=False):
    rng = random.Random(0)
    jobs = [(t, s, rng.randrange(4) if slot is None else slot, overrides or {}, reverse) for t in tracks for s in seeds]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init) as pool:
        return list(pool.map(race, jobs))


def report(rows):
    human = json.loads((Path(__file__).parent/"human_best.json").read_text())
    wins = sum(r["position"] == 1 for r in rows)
    for r in rows:
        if r.get("error"):
            print("ERROR", r["track"], r["seed"], r["error"])
    print(f"races {len(rows)}  wins {wins} ({100*wins/len(rows):.0f}%)  finished {sum(r['finished'] for r in rows)}  "
          f"mean pos {np.mean([r['position'] for r in rows]):.2f}  mean time {np.mean([r['time'] or 420 for r in rows]):.1f}s  "
          f"speed {np.mean([r['speed'] for r in rows]):.1f}  offroad {100*np.mean([r['offroad'] for r in rows]):.1f}%")
    for track in sorted({r["track"] for r in rows}):
        g = [r for r in rows if r["track"] == track]
        times = [r["time"] for r in g if r["time"]]
        best = human.get(track)
        print(f"  {track:22s} wins {sum(r['position']==1 for r in g)}/{len(g)}  pos {[r['position'] for r in g]}  "
              f"t {np.mean(times) if times else float('nan'):6.1f}s human_best {best if best is None else round(best,1)}  "
              f"nitro {np.mean([r['used']['nitro'] for r in g]):4.0f} drift {np.mean([r['used']['drift'] for r in g]):4.0f} "
              f"fire {np.mean([r['used']['fire'] for r in g]):3.0f} resc {np.mean([r['used']['rescue'] for r in g]):3.1f} "
              f"off {100*np.mean([r['offroad'] for r in g]):3.0f}% v {np.mean([r['speed'] for r in g]):4.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--set", nargs="*", default=[], help="Params override, name=value")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reverse", action="store_true", help="Drive every track in the opposite direction")
    args = ap.parse_args()
    overrides = {}
    for item in args.set:
        name, value = item.split("=")
        overrides[name] = type(getattr(__import__("racer.teacher", fromlist=["Params"]).Params(), name))(float(value))
    report(run(args.tracks, range(1000, 1000+args.seeds), overrides, args.workers, reverse=args.reverse))
