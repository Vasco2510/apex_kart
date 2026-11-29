"""PPO fine-tuning of the imitation student in the simulator, against the built-in bots.

The policy is the submitted network itself: a Gaussian on its curvature output and a Bernoulli per button
(acceleration, brake, nitro, drift, fire). Sampled outputs go through submission/agent.py's own skid, rescue
and fire logic, so a checkpoint saved here is a drop-in model.pt for the unchanged agent (which acts on the
means and 0.5 thresholds). A KL penalty to the frozen starting network keeps the policy, the speed/status
heads the rescue logic reads, and the powerup head close to what imitation learned.

Each worker process owns one engine and one race; rewards come from the privileged state, which the policy
never sees. Typical use, from the project root:
  python racer/ppo.py --init runs/student5a/model.pt --out runs/ppo_a/model.pt --envs 12 --seed 1
"""
from __future__ import annotations
import argparse
import collections
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

os.environ.setdefault("SDL_VIDEO_HIGHDPI_DISABLED", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"submission"))
from racer.bench_teacher import TRACKS                  # noqa: E402
from policy import STACK, Net, halve, stored            # noqa: E402

GO_TICK = 301
BUTTONS = 5      # acceleration, brake, nitro, drift, fire; rescue stays with the agent's own logic.


# --------------------------------------------------------------------------------------------- workers

def worker(conn, seed, difficulty, laps, max_seconds, reward_cfg):
    """One engine; replies to each action with the next frame, the step reward and episode bookkeeping."""
    from stk_agent.config import Participant, RaceSettings
    from stk_agent.engine import Engine
    from stk_agent.env import kart_state
    rng = random.Random(seed)
    engine = None

    def new_race():
        """Start a race, rebuilding the engine and retrying: a reset can time out or the server can crash."""
        nonlocal engine
        for attempt in range(10):
            try:
                if engine is None:
                    engine = Engine(RaceSettings(quality="sd", width=640, height=360))
                track = rng.choice(TRACKS)
                slot = rng.randrange(8)
                s = RaceSettings(track=track, seed=rng.randrange(2**31), quality="sd", width=640, height=360,
                                 difficulty=difficulty, laps=rng.choice(laps), max_seconds=max_seconds,
                                 policy_hz=30, tick_hz=60)
                snap = engine.reset([Participant("a", slot)], s)["snapshot"]
                return track, s, slot, snap, kart_state(snap["state"], slot)
            except Exception:
                if engine is not None:
                    try:
                        engine.close(force=True)
                    except Exception:
                        pass
                engine = None
                time.sleep(min(5 + 10*attempt, 60))
        raise RuntimeError("engine could not start a race after 10 attempts")

    track, settings, slot, snap, kart = new_race()
    stats = {"track": track, "rescues": 0, "return": 0.0}
    conn.send((stored(halve(snap["rgb"]["a"])), int(snap["frame_id"]), 0.0, False, None))
    while True:
        action = conn.recv()
        if action is None:
            break
        prev = kart
        try:
            for i in range(settings.action_repeat):
                snap = engine.step({"a": action}, render=i == settings.action_repeat-1)
            kart = kart_state(snap["state"], slot)
        except Exception as e:      # A dead engine ends the episode; the next race gets a fresh one.
            try:
                engine.close(force=True)
            except Exception:
                pass
            engine = None
            info = {**stats, "finished": False, "position": 8, "distance": float(prev["overall_distance"]),
                    "error": str(e)[:120]}
            track, settings, slot, snap, kart = new_race()
            stats = {"track": track, "rescues": 0, "return": 0.0}
            conn.send((stored(halve(snap["rgb"]["a"])), int(snap["frame_id"]), 0.0, True, info))
            continue
        tick = int(snap["frame_id"])
        reward = 0.0
        if tick > GO_TICK:
            # Rescues teleport the kart, so distance jumps are clipped to what a kart can drive in a step.
            progress = float(np.clip(kart["overall_distance"] - prev["overall_distance"], -3.0, 3.0))
            reward += reward_cfg["progress"]*progress
            reward += reward_cfg["overtake"]*(prev["position"] - kart["position"])
            if action["rescue"]:
                reward -= reward_cfg["rescue"]
                stats["rescues"] += 1
        finished = bool(kart["has_finished_race"])
        if finished:
            reward += reward_cfg["finish"] + reward_cfg["place"]*(8 - kart["position"])
        stats["return"] += reward
        done = finished or snap["sim_time"] >= settings.max_seconds or not snap["running"]
        info = None
        if done:
            info = {**stats, "finished": finished, "position": int(kart["position"]),
                    "distance": float(kart["overall_distance"])}
            track, settings, slot, snap, kart = new_race()
            stats = {"track": track, "rescues": 0, "return": 0.0}
            tick = int(snap["frame_id"])
        conn.send((stored(halve(snap["rgb"]["a"])), tick, reward, done, info))
    engine.close(force=True)


# --------------------------------------------------------------------------------------------- network

def heads(net, frames):
    """Net.forward split at the shared 256-d features, so the value head can read them (eval mode only)."""
    x = frames.float()/255.0 - 0.5
    newest = x[:, 0]
    wide = F.avg_pool2d(x.flatten(1, 2), 2)
    item = net.item(newest[..., 4:36, 145:177])
    prev = torch.zeros(len(frames), 1, device=frames.device)
    z = torch.cat((net.wide(wide), net.far(newest[..., 50:95, 80:240]), item,
                   net.gauge(newest[..., 124:180, 256:320]), prev), 1)
    z = net.core(z)
    return {"steer": 2*torch.tanh(net.steer(z)).squeeze(1), "buttons": net.buttons(z), "aux": net.aux(z),
            "status": net.status(z), "powerup": net.powerup(item)}, z


def load_net(path):
    net = Net()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["net"])
    return net


def bernoulli_kl(p_logits, q_logits):
    p, q = torch.sigmoid(p_logits), torch.sigmoid(q_logits)
    eps = 1e-6
    return p*torch.log((p+eps)/(q+eps)) + (1-p)*torch.log((1-p+eps)/(1-q+eps))


# --------------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="Imitation checkpoint to start from (also the KL anchor)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--rollout", type=int, default=128, help="Policy steps per env between updates")
    ap.add_argument("--updates", type=int, default=100000)
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--value-lr", type=float, default=5e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    # Against advantages normalised to unit std, a policy anchor of weight 1 pins the policy to the start; 0.05
    # lets the steering mean move ~0.1-0.2 curvature. The heads the agent's rescue/skid logic reads stay held tight.
    ap.add_argument("--kl", type=float, default=0.05, help="Weight of the policy KL (curvature, buttons) to the start")
    ap.add_argument("--kl-keep", type=float, default=1.0, help="Weight of the anchor on the speed/status/item heads")
    ap.add_argument("--sigma", type=float, default=0.2, help="Initial std of the curvature Gaussian")
    ap.add_argument("--difficulty", type=int, default=2)
    ap.add_argument("--laps", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--max-seconds", type=float, default=300.0)
    ap.add_argument("--save-every", type=int, default=20, help="Updates between saves of the latest checkpoint")
    ap.add_argument("--keep-every", type=int, default=200, help="Updates between kept snapshots (14 MB each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--reward-progress", type=float, default=0.1)
    ap.add_argument("--reward-overtake", type=float, default=0.5)
    ap.add_argument("--reward-rescue", type=float, default=0.4, help="Per rescue step; a rescue spans 3 steps")
    ap.add_argument("--reward-finish", type=float, default=5.0)
    ap.add_argument("--reward-place", type=float, default=1.0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available()
                           else "cpu") if args.device == "auto" else args.device)
    cuda = device.type == "cuda"
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if cuda else __import__("contextlib").nullcontext
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    net = load_net(args.init).to(device).eval()          # eval: dropout off, as in the agent.
    anchor = load_net(args.init).to(device).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    value = nn.Sequential(nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1)).to(device)
    log_std = nn.Parameter(torch.tensor(float(np.log(args.sigma)), device=device))
    # heads() must reproduce Net.forward exactly, or the saved model would act differently in the agent.
    probe = torch.randint(0, 255, (4, len(STACK), 3, 180, 320), dtype=torch.uint8, device=device)
    with torch.no_grad():
        a, _ = heads(net, probe)
        b = net(probe, torch.zeros(4, device=device))
        assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in ("steer", "buttons", "aux", "status")), "heads() drifted"
    opt = torch.optim.Adam([{"params": net.parameters(), "lr": args.lr},
                            {"params": list(value.parameters()) + [log_std], "lr": args.value_lr}])

    # The agent's own state machines (skid, rescue, fire pulse); its network is never used here.
    import agent as agent_mod
    states = [agent_mod.Agent({"checkpoint": args.init, "device": "cpu", "threads": 1}) for _ in range(args.envs)]
    for s in states:
        s.nets = s.net = None
    torch.set_num_threads(8)

    reward_cfg = {"progress": args.reward_progress, "overtake": args.reward_overtake, "rescue": args.reward_rescue,
                  "finish": args.reward_finish, "place": args.reward_place}
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for i in range(args.envs):
        parent, child = ctx.Pipe()
        # Not daemonic: each worker starts its own engine server process, which daemons may not do.
        p = ctx.Process(target=worker, args=(child, args.seed*1000 + i, args.difficulty, args.laps, args.max_seconds,
                                             reward_cfg))
        p.start()
        child.close()       # Otherwise a dead last worker never gives EOF and recv() would block forever.
        pipes.append(parent)
        procs.append(p)
    first = [c.recv() for c in pipes]
    frames_now = [f for f, *_ in first]
    ticks = [t for _, t, *_ in first]

    T, N = args.rollout, args.envs
    episodes = collections.deque(maxlen=200)
    started, total_steps, log = time.time(), 0, open(out.with_suffix(".log.jsonl"), "a")
    print(f"ppo: {N} envs, rollout {T}, device {device}", flush=True)
    for update in range(1, args.updates + 1):
        buf_obs = torch.zeros(T, N, len(STACK), 3, 180, 320, dtype=torch.uint8)
        buf_curv = torch.zeros(T, N)
        buf_bits = torch.zeros(T, N, BUTTONS)
        buf_logp = torch.zeros(T, N)
        buf_val = torch.zeros(T + 1, N)
        buf_rew = torch.zeros(T, N)
        buf_done = torch.zeros(T, N)
        buf_learn = torch.zeros(T, N)
        for t in range(T):
            stacks = []
            for i, s in enumerate(states):
                s.frames.appendleft(frames_now[i])
                stacks.append(np.stack([s.frames[min(k, len(s.frames)-1)] for k in STACK]).transpose(0, 3, 1, 2))
            obs = torch.from_numpy(np.stack(stacks))
            with torch.no_grad(), amp():
                o, z = heads(net, obs.to(device))
                v = value(z.float()).squeeze(1)
            mu = o["steer"].float().cpu()
            logits = o["buttons"][:, :BUTTONS].float().cpu()
            sigma = log_std.exp().detach().cpu()
            curv = mu + sigma*torch.randn_like(mu)
            bits = torch.bernoulli(torch.sigmoid(logits))
            logp = (torch.distributions.Normal(mu, sigma).log_prob(curv)
                    + torch.distributions.Bernoulli(logits=logits).log_prob(bits).sum(1))
            status = torch.sigmoid(o["status"].float()).cpu().numpy()
            speed = (o["aux"][:, 0].float()*30).cpu().numpy()
            for i, s in enumerate(states):
                tick = ticks[i]
                learn = 0.0
                if tick < GO_TICK:
                    action = dict(steer=0.0, acceleration=1.0 if tick >= s.boost_tick else 0.0, brake=False,
                                  nitro=False, drift=False, fire=False, rescue=False)
                else:
                    b = bits[i].tolist()
                    rescue = s._rescue(tick, float(speed[i]), float(status[i, 0]), float(status[i, 1]))
                    steer, drift = (0.0, False) if rescue else s._steer(float(curv[i]), b[3], float(speed[i]),
                                                                       float(status[i, 0]))
                    fire = b[4] > 0.5 and not s.was_firing
                    s.was_firing = fire
                    action = dict(steer=steer, acceleration=float(b[0] > 0.5), brake=b[1] > 0.5, nitro=b[2] > 0.5,
                                  drift=drift, fire=fire, rescue=rescue)
                    learn = 0.0 if rescue else 1.0
                pipes[i].send(action)
                buf_learn[t, i] = learn
            buf_obs[t] = obs
            buf_curv[t], buf_bits[t], buf_logp[t], buf_val[t] = curv, bits, logp, v.float().cpu()
            for i, c in enumerate(pipes):
                frame, tick, reward, done, info = c.recv()
                frames_now[i], ticks[i] = frame, tick
                buf_rew[t, i], buf_done[t, i] = reward, float(done)
                if done:
                    states[i].reset()
                    if info:
                        episodes.append(info)
            total_steps += N
        # Bootstrap value of the state after the rollout (frames_now is not yet in the history).
        with torch.no_grad(), amp():
            boot = []
            for i, s in enumerate(states):
                fr = [frames_now[i]] + list(s.frames)
                boot.append(np.stack([fr[min(k, len(fr)-1)] for k in STACK]).transpose(0, 3, 1, 2))
            _, z = heads(net, torch.from_numpy(np.stack(boot)).to(device))
            buf_val[T] = value(z.float()).squeeze(1).float().cpu()
        adv = torch.zeros(T, N)
        last = torch.zeros(N)
        for t in reversed(range(T)):
            nonterminal = 1.0 - buf_done[t]
            delta = buf_rew[t] + args.gamma*buf_val[t + 1]*nonterminal - buf_val[t]
            last = delta + args.gamma*args.lam*nonterminal*last
            adv[t] = last
        ret = adv + buf_val[:T]
        idx = torch.nonzero(buf_learn.flatten() > 0).squeeze(1)
        flat = lambda x: x.reshape(T*N, *x.shape[2:])  # noqa: E731
        f_obs, f_curv, f_bits, f_logp, f_ret, f_adv = map(flat, (buf_obs, buf_curv, buf_bits, buf_logp, ret, adv))
        stats = collections.defaultdict(list)
        if len(idx) >= args.minibatch:
            a = f_adv[idx]
            f_adv[idx] = (a - a.mean())/(a.std() + 1e-8)
            for _ in range(args.epochs):
                perm = idx[torch.randperm(len(idx))]
                for j in range(0, len(perm) - args.minibatch + 1, args.minibatch):
                    mb = perm[j:j + args.minibatch]
                    obs = f_obs[mb].to(device, non_blocking=True)
                    with amp():
                        o, z = heads(net, obs)
                        with torch.no_grad():
                            o0, _ = heads(anchor, obs)
                        v = value(z.detach().float()).squeeze(1)
                    mu = o["steer"].float()
                    logits = o["buttons"][:, :BUTTONS].float()
                    sigma = log_std.exp()
                    curv, bits = f_curv[mb].to(device), f_bits[mb].to(device)
                    logp = (torch.distributions.Normal(mu, sigma).log_prob(curv)
                            + torch.distributions.Bernoulli(logits=logits).log_prob(bits).sum(1))
                    ratio = torch.exp(logp - f_logp[mb].to(device))
                    adv_mb = f_adv[mb].to(device)
                    surr = -torch.min(ratio*adv_mb, ratio.clamp(1 - args.clip, 1 + args.clip)*adv_mb).mean()
                    vloss = F.smooth_l1_loss(v, f_ret[mb].to(device))
                    # Anchor: the policy's means and button probabilities, plus the heads the agent's rescue and
                    # skid logic reads (speed, status) and the item head.
                    kl = ((mu - o0["steer"].float())**2/(2*sigma.detach()**2)).mean()
                    kl = kl + bernoulli_kl(logits, o0["buttons"][:, :BUTTONS].float()).sum(1).mean()
                    keep = (F.mse_loss(o["aux"].float(), o0["aux"].float())
                            + bernoulli_kl(o["status"].float(), o0["status"].float()).sum(1).mean()
                            + F.kl_div(F.log_softmax(o["powerup"].float(), 1), F.softmax(o0["powerup"].float(), 1),
                                       reduction="batchmean"))
                    loss = surr + 0.5*vloss + args.kl*kl + args.kl_keep*keep
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(value.parameters()), 1.0)
                    opt.step()
                    with torch.no_grad():
                        log_std.clamp_(np.log(0.05), np.log(0.6))
                    stats["surr"].append(surr.item())
                    stats["vloss"].append(vloss.item())
                    stats["kl"].append(kl.item())
                    stats["keep"].append(keep.item())
                    stats["clipfrac"].append(((ratio - 1).abs() > args.clip).float().mean().item())
        ep = list(episodes)
        row = {"update": update, "steps": total_steps, "sps": round(total_steps/(time.time() - started), 1),
               "reward_step": round(float(buf_rew.mean()), 4), "sigma": round(float(log_std.detach().exp()), 4),
               **{k: round(float(np.mean(v)), 4) for k, v in stats.items()},
               "episodes": len(ep)}
        if ep:
            recent = ep[-50:]
            row.update(finish=round(np.mean([e["finished"] for e in recent]), 3),
                       position=round(np.mean([e["position"] for e in recent]), 2),
                       ep_return=round(np.mean([e["return"] for e in recent]), 2),
                       rescues=round(np.mean([e["rescues"] for e in recent]), 1))
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        last = time.time() - started > args.hours*3600 or update == args.updates
        if update % args.save_every == 0 or last:
            ck = {"net": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "step": total_steps,
                  "feed_prev_drift": False, "steer": "curv", "ppo_update": update}
            tmp = out.with_suffix(".tmp")
            torch.save(ck, tmp)
            os.replace(tmp, out)        # Atomic: an interrupted save never leaves a broken model.pt.
            if update % args.keep_every == 0 or last:
                torch.save(ck, out.with_name(f"{out.stem}_u{update:05d}.pt"))
        if last:
            break
    for c in pipes:
        try:
            c.send(None)
        except Exception:
            pass
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()


if __name__ == "__main__":
    main()
