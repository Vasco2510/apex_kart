"""Train the vision policy from stored episodes, holding out whole episodes for validation."""
from __future__ import annotations
import argparse
import collections
import contextlib
import re
import resource
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent.parent))
from submission.policy import STACK, Net
from racer.labels import FULL_INDEX as I, derive
from racer.store import decode, episodes

GO_TICK = 301
# The rescue button is no longer learned from the teacher's hidden timer; the status head predicts "stuck".
BUTTONS = ("acceleration", "brake", "nitro", "drift", "fire")
BUTTON_COLUMNS = [I[b] for b in BUTTONS]
# Rare decisions would otherwise be ignored: missing a fire or brake press costs far more than a steering error.
POS_WEIGHT = torch.tensor([1.0, 4.0, 3.0, 2.0, 6.0])
STATUS_POS_WEIGHT = torch.tensor([1.0, 3.0])


def source(path):
    """'human', or the collection round folder (teacher0, dagger1, ...)."""
    return Path(path).parent.name


def human_source(name):
    """Keyboard demonstrations: the group's dataset ('human') and races recorded live ('human_live')."""
    return name.startswith("human")


def held_out(path):
    """Stable split by episode name, so adding a collection round never moves an episode between sets."""
    return int(Path(path).stem[:8], 16) % 10 == 0


class Frames(Dataset):
    """Samples are (episode, frame) pairs; files stay closed until a loader worker needs them."""

    def __init__(self, paths):
        self.paths = paths
        self.labels, self.offsets, self.tracks, self.sources = [], [], [], []
        rows = []
        for e, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as z:
                labels = derive(z["labels"], human_source(source(path)))
                self.labels.append(labels)
                self.offsets.append(z["offsets"])
                self.tracks.append(str(z["track"]))
            self.sources.append(source(path))
            keep = np.nonzero(labels[:, I["tick"]] >= GO_TICK)[0]
            rows.append(np.stack((np.full(len(keep), e), keep), 1))
        self.rows = np.concatenate(rows)
        self.files = {}

    def __len__(self):
        return len(self.rows)

    def weights(self, human_share, rev_weight=1.0):
        """Each track gets equal mass; within a track, human rows get at most `human_share` of it.

        Lighthouse is 63% of the human set, so counting human rows into the track total would leave it
        with 5x less expert supervision than any other track.
        Reversed layouts ("name@rev") get `rev_weight` times a forward track's mass: at equal mass, 16 reversed
        layouts took about half the samples from the 20 forward tracks, and forward results got worse (student6a).
        """
        human = np.array([human_source(self.sources[e]) for e, _ in self.rows])
        tracks = np.array([self.tracks[e] for e, _ in self.rows])
        r = np.stack([self.labels[e][t] for e, t in self.rows])
        # Human skids follow a keyboard and the game's own skid steering, not the teacher's rule.
        event = (1.0 + 3*r[:, I["fire"]] + 3*r[:, I["brake"]] + 2*r[:, I["drift"]]*~human + np.abs(r[:, I["curv"]]))
        w = np.zeros(len(self.rows))
        for track in np.unique(tracks):
            for is_human in (False, True):
                m = (tracks == track) & (human == is_human)
                if m.any():
                    w[m] = event[m]/event[m].sum()
            has_expert = ((tracks == track) & ~human).any()
            m = (tracks == track) & human
            if m.any() and has_expert:
                w[m] *= human_share/(1 - human_share)
            if track.endswith("@rev"):
                w[tracks == track] *= rev_weight
        return w

    def _frame(self, e, t):
        f = self.files.get(e)
        if f is None:
            f = self.files[e] = open(self.paths[e].with_suffix(".bin"), "rb")
        a, b = self.offsets[e][t:t+2]
        f.seek(int(a))
        return decode(f.read(int(b-a)))

    def __getitem__(self, i):
        e, t = map(int, self.rows[i])
        stack = np.stack([self._frame(e, max(t-k, 0)) for k in STACK]).transpose(0, 3, 1, 2)
        return torch.from_numpy(stack), torch.from_numpy(self.labels[e][t])


def masked_mean(values, mask):
    return (values*mask).sum()/mask.sum().clamp(min=1.0)


def losses(net, frames, y, device):
    # The skid state is never an input: fed back at race time it turned the drift head into a latch.
    out = net(frames, torch.zeros(len(y), device=device))
    drive = y[:, I["drive_ok"]]
    target, censored = y[:, I["curv"]], y[:, I["censored"]]
    # On censored rows the demand is at least |target| in its direction: only too little turn is an error.
    shortfall = torch.clamp(torch.sign(target)*(target - out["steer"]), min=0)
    exact = F.smooth_l1_loss(out["steer"], target, beta=0.1, reduction="none")
    bound = F.smooth_l1_loss(shortfall, torch.zeros_like(shortfall), beta=0.1, reduction="none")
    steer = masked_mean(torch.where(censored > 0.5, bound, exact), drive*y[:, I["steer_ok"]])
    bce = F.binary_cross_entropy_with_logits(out["buttons"][:, :len(BUTTONS)], y[:, BUTTON_COLUMNS],
                                             pos_weight=POS_WEIGHT.to(device), reduction="none")
    keep = torch.ones_like(bce)
    keep[:, BUTTONS.index("drift")] = y[:, I["drift_ok"]]
    buttons = masked_mean((bce*keep).sum(1)/keep.sum(1), drive)
    status = F.binary_cross_entropy_with_logits(out["status"], torch.stack((y[:, I["on_road"]], y[:, I["stuck"]]), 1),
                                                pos_weight=STATUS_POS_WEIGHT.to(device))
    aux_target = torch.stack((y[:, I["speed"]]/30, y[:, I["energy"]]/5, y[:, I["position"]]/8, y[:, I["on_road"]]), 1)
    aux = F.smooth_l1_loss(out["aux"], aux_target)
    powerup = F.cross_entropy(out["powerup"], y[:, I["powerup"]].long())
    total = 2*steer + buttons + 0.5*status + 0.5*aux + 0.2*powerup
    return total, {"steer": steer.item(), "buttons": buttons.item(), "status": status.item(), "aux": aux.item(),
                   "powerup": powerup.item()}


def augment(frames):
    """Photometric jitter only: the renderer differs per OS, and a flip would mirror the HUD."""
    gain = torch.empty(len(frames), 1, 3, 1, 1, device=frames.device).uniform_(0.85, 1.15)
    shift = torch.empty(len(frames), 1, 3, 1, 1, device=frames.device).uniform_(-10, 10)
    return (frames.float()*gain + shift).clamp(0, 255).round().to(torch.uint8)


def validate(net, loader, device):
    pairs = [(losses(net, f.to(device), v.to(device), device)[1], len(f)) for f, v in loader]
    n = sum(c for _, c in pairs)
    return {k: sum(p[k]*c for p, c in pairs)/n for k in pairs[0][0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=192)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--human-share", type=float, default=0.15)
    ap.add_argument("--rev-weight", type=float, default=1.0, help="Mass of a reversed layout relative to a forward track")
    ap.add_argument("--select", nargs="+", help="Validation sources that choose the best checkpoint (default: newest dagger round)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    ap.add_argument("--no-amp", action="store_true", help="Disable bf16 autocast on CUDA")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    # Each loader worker keeps one handle per episode file open.
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(hard, 65536), hard))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = True
    # bf16 autocast only on CUDA: the network is GroupNorm/SiLU, which bf16 handles; losses stay float32.
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if cuda and not args.no_amp else contextlib.nullcontext
    paths = episodes(args.data)
    train = Frames([p for p in paths if not held_out(p)])
    val_paths = [p for p in paths if held_out(p)]
    print(f"episodes train {len(train.paths)} val {len(val_paths)}; frames train {len(train)}; {device}", flush=True)
    sampler = WeightedRandomSampler(train.weights(args.human_share, args.rev_weight), args.steps*args.batch, replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed))
    loader = DataLoader(train, args.batch, sampler=sampler, num_workers=args.workers, persistent_workers=True,
                        prefetch_factor=4, drop_last=True, pin_memory=cuda)
    rng = np.random.default_rng(0)  # fixed: validation rows must not move with --seed
    # Validation per source: the on-policy (dagger) set is what predicts closed-loop driving.
    val_loaders = {}
    for name in sorted({source(p) for p in val_paths}):
        group = Frames([p for p in val_paths if source(p) == name])
        rows = rng.choice(len(group), min(len(group), 3000), replace=False)
        val_loaders[name] = DataLoader(torch.utils.data.Subset(group, rows.tolist()), args.batch, num_workers=2)
        print(f"  val {name}: {len(group.paths)} episodes, {len(rows)} rows", flush=True)
    # Checkpoints are chosen on the newest dagger round. Round folders may carry a suffix ("dagger5rev"), so the
    # number is the leading digits; every source of the newest round counts, averaged.
    rounds = {n: int(re.match(r"\d*", n[6:]).group() or 0) for n in val_loaders if n.startswith("dagger")}
    if args.select:
        missing_sources = [s for s in args.select if s not in val_loaders]
        if missing_sources:
            raise SystemExit(f"--select sources without validation episodes: {missing_sources}")
        select = list(args.select)
    elif rounds:
        newest = max(rounds.values())
        select = sorted(n for n, r in rounds.items() if r == newest)
    else:
        select = [next((n for n in val_loaders if not human_source(n)), next(iter(val_loaders)))]
    print("checkpoint selection on", select, flush=True)
    net = Net().to(device)
    if args.init:
        missing = net.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True)["net"], strict=False)
        print("init from", args.init, missing, flush=True)
    opt = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, log, started = float("inf"), collections.defaultdict(list), time.time()
    for step, (frames, y) in enumerate(loader, 1):
        frames, y = augment(frames.to(device, non_blocking=cuda)), y.to(device, non_blocking=cuda)
        with amp():
            total, parts = losses(net, frames, y, device)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        for k, v in parts.items():
            log[k].append(v)
        if step % 250 == 0:
            print(f"  step {step} {step*args.batch/(time.time()-started):5.0f} img/s", flush=True)
        if step % 1000 == 0 or step == args.steps:
            net.eval()
            with torch.inference_mode(), amp():
                vals = {name: validate(net, loader_, device) for name, loader_ in val_loaders.items()}
            net.train()
            score = float(np.mean([2*vals[s]["steer"] + vals[s]["buttons"] + 0.5*vals[s]["status"] for s in select]))
            print(f"step {step} {step*args.batch/(time.time()-started):5.0f} img/s train "
                  + " ".join(f"{k} {np.mean(v[-1000:]):.4f}" for k, v in log.items()), flush=True)
            for name, v in vals.items():
                print(f"    val {name:9s} " + " ".join(f"{k} {x:.4f}" for k, x in v.items()), flush=True)
            checkpoint = {"net": {k: v.cpu() for k, v in net.state_dict().items()}, "step": step, "val": vals,
                          "feed_prev_drift": False, "steer": "curv"}
            torch.save(checkpoint, out.with_suffix(".last.pt"))
            if score < best:
                best = score
                torch.save(checkpoint, out)
                print(f"    best so far on {'+'.join(select)}: {score:.4f}", flush=True)


if __name__ == "__main__":
    main()
