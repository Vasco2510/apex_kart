"""Convert the group's human demonstrations into training episodes."""
from __future__ import annotations
import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py
import numpy as np
from stk_agent.dataset import Episode, discover_episodes

sys.path.insert(0, str(Path(__file__).parent.parent))
from submission.policy import halve
from racer.store import EpisodeWriter, state_labels


def convert(job):
    path, out = job
    ep = Episode(path)
    slot = ep.meta["human_slot"]
    writer = EpisodeWriter(out, ep.settings["track"], ep.meta["roster"][slot]["kart"])
    prev_drift = 0.0
    with h5py.File(ep.path/"data.h5", "r") as f:
        actions = f["actions/value"][:]
        for i, frame in enumerate(ep.frames(0, len(ep))):
            tick = int(ep.rgb_tick_ids[i])
            a = actions[tick]
            kart = next(k for k in ep._state(f, tick)["karts"] if k["id"] == slot)
            writer.add(halve(frame), steer=a[0], acceleration=a[1], brake=a[2], nitro=a[3], drift=a[4], fire=a[5],
                       rescue=a[6], prev_drift=prev_drift, **state_labels(kart, tick))
            prev_drift = float(a[4])
    writer.finish()
    return len(writer.rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    jobs = [(p, args.out) for p in discover_episodes(args.root)]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        print("frames", sum(pool.map(convert, jobs)), "episodes", len(jobs))
