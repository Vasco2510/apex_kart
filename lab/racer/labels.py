"""Training targets derived from stored label rows, computed at load time so no episode is rewritten.

curv      the steering the racing line asks for, in [-2, 2]. Inside a skid the executed steer is a
          remapped value (racer/teacher.py), which jumps at every skid exit; the student predicts curv
          instead and submission/agent.py applies the remap from its own skid state.
stuck     1 once the kart has been stopped, or crawling off the road, long enough that only a rescue
          helps. Moving off-road is not stuck: those rows carry the recovery steering. Rows where a chaos
          event held the kart still do not count: the clock starts when the forced action ends.
steer_ok  0 where the stored steer cannot be turned into curv: skids the teacher only adopted from
          the student (legacy collector), and human skids.
drive_ok  0 where the controls do nothing useful: stuck rows and the rescue animation.
drift_ok  0 on human rows, whose skids follow a keyboard rather than the teacher's skid rule.
censored  1 where the stored steer sat at full lock outside a skid in a legacy episode: the real demand
          is at least that, so the loss only penalises predicting less turn.
"""
from __future__ import annotations
import numpy as np
from .store import INDEX, LEGACY_WIDTH

DERIVED = ("stuck", "steer_ok", "drive_ok", "drift_ok", "censored")
FULL = tuple(list(INDEX) + list(DERIVED))
FULL_INDEX = {name: i for i, name in enumerate(FULL)}

GO_TICK = 301
SKID_LOW, SKID_HIGH = 0.75, 2.0      # racer/teacher.py Params.skid_low / skid_high.
STOP_SPEED, STOP_ROWS, STOP_FROM = 2.0, 20, 10
CRAWL_SPEED, LOST_ROWS, LOST_FROM = 5.0, 50, 30
RECOVERY_ROWS = 150


def unskid(steer, direction):
    """Invert teacher.py's skid steer remap back to the curvature demand."""
    inward = (steer*direction + 1)/2*(SKID_HIGH - SKID_LOW) + SKID_LOW
    return inward*direction


def legacy_curv(rows):
    """curv, steer_ok and a corrected drift label for episodes written by the first collector.

    That collector's teacher adopted any skid the student started, then kept labelling it as its own.
    A run of drift labels is the teacher's only if it began on a step where the kart was not already
    skidding (prev_drift == 0); anything else is relabelled as 'release the skid' with steer masked.
    """
    steer, drift, prev = rows[:, INDEX["steer"]], rows[:, INDEX["drift"]], rows[:, INDEX["prev_drift"]]
    curv, ok, fixed = steer.copy(), np.ones(len(rows), np.float32), drift.copy()
    direction = 0.0
    for t in range(len(rows)):
        if drift[t] < 0.5:
            direction = 0.0
        elif prev[t] < 0.5:
            # Entry step: full lock toward the corner, which says nothing about how much turn it needs.
            direction = 1.0 if steer[t] >= 0 else -1.0
            curv[t], ok[t] = direction, 0.0
        elif direction:
            curv[t] = unskid(steer[t], direction)
            # The remap clips at full counter-steer, where the real demand is unknown. Full lock into
            # the corner inverts to 2*direction, which is what the new teacher writes there too.
            ok[t] = float(steer[t]*direction > -0.99)
        else:
            ok[t], fixed[t] = 0.0, 0.0
    return curv, ok, fixed


def runs(mask):
    """(start, stop) of each run of True values."""
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0])


def derive(rows, human):
    rows = np.asarray(rows, np.float32)
    n = len(rows)
    out = np.zeros((n, len(FULL)), np.float32)
    out[:, :LEGACY_WIDTH] = rows[:, :LEGACY_WIDTH]
    steer_ok = np.ones(n, np.float32)
    if human:
        # Keyboard skids use the game's skid steering directly; there is no curvature to recover.
        out[:, INDEX["curv"]] = rows[:, INDEX["steer"]]
        steer_ok[rows[:, INDEX["drift"]] > 0.5] = 0.0
    elif rows.shape[1] > LEGACY_WIDTH:
        out[:, INDEX["curv"]] = rows[:, INDEX["curv"]]
    else:
        curv, ok, fixed = legacy_curv(rows)
        out[:, INDEX["curv"]], out[:, INDEX["drift"]] = curv, fixed
        steer_ok = ok
    # Only round-3 episodes store the chaos flag; older ones were never forced.
    if rows.shape[1] > INDEX["forced"]:
        out[:, INDEX["forced"]] = rows[:, INDEX["forced"]]
    # Not clipped to +/-1 outside skids: skids start exactly when the demand passes 1, and a clipped
    # target would jump at every skid boundary (measured 0.44 vs 0.10 unclipped).
    skid = out[:, INDEX["drift"]] > 0.5
    censored = np.zeros(n, np.float32)
    if not human and rows.shape[1] == LEGACY_WIDTH:
        censored[~skid & (np.abs(rows[:, INDEX["steer"]]) >= 0.99)] = 1.0
    tick, speed, road = rows[:, INDEX["tick"]], np.abs(rows[:, INDEX["speed"]]), rows[:, INDEX["on_road"]]
    racing = (tick > GO_TICK + 180) & (out[:, INDEX["forced"]] < 0.5)
    stuck = np.zeros(n, np.float32)
    for a, b in runs(racing & (speed < STOP_SPEED)):
        if b - a >= STOP_ROWS:
            stuck[a + STOP_FROM:b] = 1.0
    for a, b in runs(racing & (road < 0.5) & (speed < CRAWL_SPEED)):
        if b - a >= LOST_ROWS:
            stuck[a + LOST_FROM:b] = 1.0
    drive_ok = 1.0 - stuck
    for t in np.nonzero(rows[:, INDEX["rescue"]] > 0.5)[0]:
        end = t + 1
        while end < n and end < t + RECOVERY_ROWS and not (road[end] > 0.5 and speed[end] > STOP_SPEED):
            end += 1
        drive_ok[t:end] = 0.0
    out[:, FULL_INDEX["stuck"]] = stuck
    out[:, FULL_INDEX["steer_ok"]] = steer_ok
    out[:, FULL_INDEX["drive_ok"]] = drive_ok
    out[:, FULL_INDEX["drift_ok"]] = 0.0 if human else 1.0
    out[:, FULL_INDEX["censored"]] = censored
    return out
