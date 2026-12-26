"""One segment of the training. Run it again to go on from runs/NAME/ckpt_last.pt."""
import argparse
import json
import sys
import time
from pathlib import Path

START = time.monotonic()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
HELD_OUT = {48, 49}


def scene_list(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="folder with cache/, lmo/models/ and runs/")
    p.add_argument("--run", required=True)
    p.add_argument("--minutes", type=float, default=20)
    p.add_argument("--share", type=float, default=1.0, help="busy share of the card")
    p.add_argument("--share-file", help="a file with the share, read again every 20 s")
    p.add_argument("--pause-file", help="training waits while this file exists")
    p.add_argument("--scenes", type=scene_list, default=scene_list("0-47"), help="like 0-47 or 0,3,5-7; those that are cached are used")
    p.add_argument("--samples", type=int, default=3_200_000, help="length of the learning rate schedule")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--backbone", type=Path, help="ImageNet weights of torchvision's resnet34; without it torchvision downloads them")
    p.add_argument("--vram-gb", type=float, default=3)
    a = p.parse_args()
    if HELD_OUT & set(a.scenes):
        p.error("scenes 48 and 49 are held out")

    import torch

    from pose6d.bop import load_models
    from pose6d.train.cache import Cache
    from pose6d.train.dataset import Crops, Objects
    from pose6d.train.loop import MASK_WEIGHT, Duty, Trainer, segment

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    scenes = [s for s in a.scenes if (a.data / "cache" / f"{s:06d}.idx.npy").exists()]
    if not scenes:
        p.error(f"none of the scenes is in {a.data / 'cache'}")
    objects = Objects(load_models(a.data / "lmo" / "models"))
    data = Crops(Cache(a.data / "cache", scenes), objects)
    out = a.data / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    last = out / "ckpt_last.pt"
    trainer = Trainer(objects.ids, device, backbone=not last.exists() and (a.backbone or True), total=a.samples)
    trainer.net.centers.copy_(torch.from_numpy(objects.centers))
    trainer.net.extents.copy_(torch.from_numpy(objects.extents))
    if last.exists():
        trainer.resume(torch.load(last, map_location="cpu", weights_only=True))
    if trainer.done + a.batch > a.samples:
        print(f"{a.run}: finished at {trainer.done} samples")
        return
    cfg = {"samples": a.samples, "batch": a.batch, "scenes": scenes, "instances": len(data), "seed": trainer.seed, "mask_weight": MASK_WEIGHT}
    print(f"{a.run}: from {trainer.done} of {a.samples} samples, {len(data)} instances of scenes {scenes}", flush=True)
    with open(out / "segments.jsonl", "a") as f:
        f.write(json.dumps({"time": time.time(), "from": trainer.done, "minutes": a.minutes, **cfg}) + "\n")
    segment(trainer, data, out, a.batch, a.workers, START + 60 * a.minutes, Duty(a.share, a.share_file, a.pause_file), cfg)
    print(f"{a.run}: {trainer.done} samples after {(time.monotonic() - START) / 60:.1f} min")


if __name__ == "__main__":
    main()
