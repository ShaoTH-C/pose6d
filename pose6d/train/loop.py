import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..net import PoseNet, scale
from .augment import augment
from .dataset import Stream, one_thread

PEAK_LR, DECAY, CLIP = 3e-4, 1e-2, 5.0
MASK_WEIGHT = 1.0
LOG_EVERY, PRINT_EVERY = 200, 50  # steps
SAVE_EVERY = 170  # seconds
KEEP_EVERY = 400_000  # samples


def pose_loss(out, q, mask, core, sym):
    """Total, mask part, coordinate part (nats over the core of the mask, best symmetry per instance) and mean absolute coordinate error."""
    logit, pred, log_b = (t.float() for t in out)
    b, seen = scale(log_b), core[:, 0]
    n = seen.sum((1, 2))
    filled, n = (n > 0).sum().clamp(min=1), n.clamp(min=1)[:, None]
    twins = torch.einsum("bsij,bjhw->bsihw", sym[..., :3], q) + sym[..., 3, None, None]
    err = (pred[:, None] - twins).abs().sum(2)
    nll, best = (((err / b + 3 * b.log()) * seen[:, None]).sum((2, 3)) / n).min(1)
    l1 = (err.detach() * seen[:, None]).sum((2, 3)).gather(1, best[:, None]) / n / 3
    bce, nll = F.binary_cross_entropy_with_logits(logit, mask), nll.sum() / filled
    return MASK_WEIGHT * bce + nll, bce, nll, l1.sum() / filled


def one_cycle(done, total, peak=PEAK_LR, warm=0.05):
    """Learning rate after `done` of `total` samples: cosine up from peak / 25, cosine down to peak / 1e4."""
    p = min(1.0, done / total)
    low, p = (peak / 25, p / warm) if p < warm else (peak / 1e4, (1 - p) / (1 - warm))
    return low + (peak - low) * (1 - math.cos(math.pi * p)) / 2


class Duty:
    """Keeps the card busy only `share` of the time and waits while the pause file exists."""

    def __init__(self, share=1.0, share_file=None, pause_file=None, reread=20.0):
        self.share, self.share_file, self.pause_file, self.reread, self.next = share, share_file, pause_file, reread, 0.0

    def hold(self, deadline=math.inf):
        while self.pause_file and os.path.exists(self.pause_file) and time.monotonic() < deadline:
            time.sleep(2)
        if self.share_file and time.monotonic() > self.next:
            self.next = time.monotonic() + self.reread
            try:
                with open(self.share_file) as f:
                    self.share = min(1.0, max(0.05, float(f.read())))
            except (OSError, ValueError):
                pass  # being rewritten, keep the last value

    def rest(self, busy):
        time.sleep(busy * (1 / self.share - 1))


class Trainer:
    """Network, optimiser and running average with everything a checkpoint needs."""

    def __init__(self, obj_ids, device, backbone=True, total=3_200_000, seed=0):
        self.device, self.total, self.seed, self.step, self.done = device, total, seed, 0, 0
        torch.manual_seed(seed)
        self.net = PoseNet(obj_ids, pretrained=backbone).to(device, memory_format=torch.channels_last).train()
        flat = [p for p in self.net.parameters() if p.ndim < 2]
        self.opt = torch.optim.AdamW([{"params": [p for p in self.net.parameters() if p.ndim > 1], "weight_decay": DECAY}, {"params": flat, "weight_decay": 0.0}], lr=PEAK_LR)
        self.scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
        self.gen = torch.Generator(device)
        self.ema = {k: v.clone() for k, v in self.net.state_dict().items()}

    def fit(self, batch):
        """One step on a batch from the loader; returns the four values of pose_loss."""
        image, q, mask, core, idx, sym = (batch[k].to(self.device, non_blocking=True) for k in ("image", "q", "mask", "core", "obj", "sym"))
        for g in self.opt.param_groups:
            g["lr"] = one_cycle(self.done, self.total)
        self.gen.manual_seed(self.seed * 1_000_000_007 + self.done)
        x = augment(image, self.gen).contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
            out = self.net(x, idx)
        parts = pose_loss(out, q, mask, core, sym)
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(parts[0]).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), CLIP)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.step += 1
        self.done += len(image)
        self.average()
        return torch.stack([p.detach() for p in parts]).tolist()

    @torch.no_grad()
    def average(self, decay=0.999):
        weight = 1 - min(decay, (1 + self.step) / (10 + self.step))
        live = self.net.state_dict()
        names = [k for k, v in live.items() if v.is_floating_point()]
        torch._foreach_lerp_([self.ema[k] for k in names], [live[k] for k in names], weight)

    def state(self, cfg):
        return {"model": self.net.state_dict(), "ema": self.ema, "obj_ids": self.net.obj_ids, "centers": self.net.centers.cpu(), "extents": self.net.extents.cpu(),
                "step": self.step, "samples": self.done, "cfg": cfg}

    def full_state(self, cfg):
        return self.state(cfg) | {"opt": self.opt.state_dict(), "scaler": self.scaler.state_dict()}

    def resume(self, state):
        self.net.load_state_dict(state["model"])
        self.ema = {k: v.to(self.device) for k, v in state["ema"].items()}
        self.opt.load_state_dict(state["opt"])
        self.scaler.load_state_dict(state["scaler"])
        self.step, self.done = state["step"], state["samples"]


def write(path, state):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    for left in range(50, -1, -1):
        try:
            return os.replace(tmp, path)
        except PermissionError:  # windows, while somebody reads the old file
            if not left:
                raise
            time.sleep(0.2)


def segment(trainer, data, out, batch, workers, deadline, duty, cfg):
    """Trains from the trainer's position until all samples are done or the deadline (time.monotonic) has passed."""
    first, kept = trainer.step, trainer.done // KEEP_EVERY
    rows, work, busy, since = [], 0, 0.0, time.monotonic()

    def save():
        nonlocal kept
        write(out / "ckpt_last.pt", trainer.full_state(cfg))
        if trainer.done // KEEP_EVERY > kept or trainer.done + batch > trainer.total:
            write(out / f"ckpt_{trainer.step}.pt", trainer.state(cfg))
        kept = trainer.done // KEEP_EVERY

    def log():
        nonlocal rows, work, busy, since
        total, mask, xyz, l1 = (sum(c) / len(c) for c in zip(*rows))
        if not math.isfinite(total):
            raise RuntimeError(f"loss is {total} at {trainer.done} samples, the last checkpoint stays")
        now = time.monotonic()
        line = {"samples": trainer.done, "loss": total, "loss_mask": mask, "loss_xyz": xyz, "rate": batch * len(rows) / (now - since), "lr": trainer.opt.param_groups[0]["lr"],
                "time": time.time(), "step": trainer.step, "l1": l1, "rate_gpu": work / busy if busy else None, "share": duty.share}
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        rows, work, busy, since = [], 0, 0.0, now

    cuda = trainer.device == "cuda"
    loader = DataLoader(data, batch, sampler=Stream(len(data), trainer.done, trainer.total, trainer.seed), num_workers=workers, persistent_workers=workers > 0,
                        prefetch_factor=4 if workers else None, pin_memory=cuda, drop_last=True, worker_init_fn=one_thread)
    saved = time.monotonic()
    for items in loader:
        duty.hold(deadline)
        if time.monotonic() > deadline:
            break
        t = time.perf_counter()
        rows.append(trainer.fit(items))
        spent = time.perf_counter() - t
        if trainer.step > first + 1:  # the first step of a process sets up cuDNN
            work, busy = work + batch, busy + spent
            duty.rest(spent)
        if trainer.step % PRINT_EVERY == 0 or trainer.step == first + 1:
            print(f"{trainer.done:8d}  " + "  ".join(f"{sum(c) / len(c):.4f}" for c in zip(*rows[-PRINT_EVERY:])) + f"  {1000 * spent:.0f} ms", flush=True)
        if trainer.step % LOG_EVERY == 0:
            log()
        if time.monotonic() - saved > SAVE_EVERY:
            save()
            saved = time.monotonic()
    if rows:
        log()
    save()
