"""Published LM-O results scored again here, next to the values on the BOP site.

python benchmarks/rescore_published.py [--data DIR] [--bop-python PATH] [--toolkit DIR]
Results already scored after their file was written are not run again.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose6d import bop  # noqa: E402
from pose6d.scoring import add_options, score  # noqa: E402

# AR, VSD, MSSD, MSPD as printed on https://bop.felk.cvut.cz/sub_info/ID/
PUBLISHED = {
    "cdpnv2-pbr": ("CDPNv2", 1351, (0.624, 0.445, 0.612, 0.815)),
    "gdrnpp-smodel": ("GDRNPP, single model", 3095, (0.686, 0.518, 0.664, 0.875)),
    "hccepose-r34": ("HccePose, ResNet-34", 7364, (0.732, 0.573, 0.736, 0.888)),
    "surfemb": ("SurfEmb", 2051, (0.663, 0.497, 0.640, 0.851)),
    "cosypose-pbr": ("CosyPose, PBR", 1292, (0.633, 0.480, 0.606, 0.812)),
    "gt": ("ground truth", "", (1.0, 1.0, 1.0, 1.0)),
}


def write_ground_truth(data, path):
    scene = bop.load_scene(data / "lmo" / "test" / "000002")
    rows = []
    for x in bop.load_targets(data / "lmo" / "test_targets_bop19.json"):
        T = dict(scene.gt[x["im_id"]])[x["obj_id"]]
        rows.append({**x, "score": 1, "R": T[:3, :3], "t": T[:3, 3]})
    path.parent.mkdir(exist_ok=True)
    bop.write_csv(path, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_options(ap)
    a = ap.parse_args()
    data = Path(a.data)
    lines = ["| method | BOP id | published AR / VSD / MSSD / MSPD | scored here | difference |", "|---|---|---|---|---|"]
    for name, (title, sub, published) in PUBLISHED.items():
        csv = data / ("results" if name == "gt" else "subs") / f"{name}_lmo-test.csv"
        if name == "gt" and not csv.exists():
            write_ground_truth(data, csv)
        done = data / "results" / f"{name}.scores.json"
        if done.exists() and done.stat().st_mtime > csv.stat().st_mtime:
            result = json.loads(done.read_text())
        else:
            result = score(csv, data, a.bop_python, a.toolkit)
            print(f"{name} {result['ar']:.4f} in {result['seconds']:.0f} s", flush=True)
        here = [result[k] for k in ("ar", "ar_vsd", "ar_mssd", "ar_mspd")]
        cells = (" / ".join(f"{v:.3f}" for v in published), " / ".join(f"{v:.4f}" for v in here),
                 " / ".join(f"{round(h - p, 4) + 0:+.4f}" for h, p in zip(here, published)))
        lines.append(f"| {title} | {sub} | " + " | ".join(cells) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
