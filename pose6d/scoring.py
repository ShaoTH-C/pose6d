"""Official BOP scores, computed by a bop_toolkit checkout in an interpreter of its own."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

KINDS = {"vsd": 100, "mssd": 10, "mspd": 10}  # recall values behind each average


def add_options(ap):
    """--data, --bop-python and --toolkit for an argparse parser."""
    ap.add_argument("--data", default=os.environ.get("POSE6D_DATA"), required="POSE6D_DATA" not in os.environ,
                    help="folder with the BOP datasets (lmo/...), scores go to its results/, default $POSE6D_DATA")
    ap.add_argument("--bop-python", metavar="PATH",
                    help="interpreter with numpy 1.x and the toolkit's packages, default $POSE6D_BOP_PYTHON or this one")
    ap.add_argument("--toolkit", metavar="DIR", help="bop_toolkit checkout, default $POSE6D_BOP_TOOLKIT or DATA/bop_toolkit")


def _commit(toolkit):
    stamp = toolkit / "COMMIT"
    if stamp.exists():
        return stamp.read_text().strip()[:7]
    return subprocess.check_output(["git", "-C", str(toolkit), "rev-parse", "--short=7", "HEAD"], text=True).strip()


def _collect(folder):
    total = json.loads((folder / "scores_bop19.json").read_text())
    out = {"ar": total["bop19_average_recall"], **{f"ar_{k}": total[f"bop19_average_recall_{k}"] for k in KINDS}}
    per_obj = {}
    for kind, count in KINDS.items():
        files = list(folder.glob(f"error={kind}_*/scores_*.json"))
        if len(files) != count:
            raise RuntimeError(f"{len(files)} score files for {kind} in {folder}, expected {count}")
        for f in files:
            for obj, recall in json.loads(f.read_text())["obj_recalls"].items():
                row = per_obj.setdefault(obj, dict.fromkeys(["ar", *(f"ar_{k}" for k in KINDS)], 0.0))
                row[f"ar_{kind}"] += recall / count
                row["ar"] += recall / count / len(KINDS)
    return {**out, "per_obj": dict(sorted(per_obj.items(), key=lambda x: int(x[0])))}


def score(csv, data, bop_python=None, toolkit=None):
    """Scores METHOD_DATASET-SPLIT.csv against data/DATASET and writes data/results/METHOD.scores.json.

    bop_python and toolkit default to $POSE6D_BOP_PYTHON (or this interpreter) and $POSE6D_BOP_TOOLKIT (or data/bop_toolkit).
    """
    csv, data = Path(csv).resolve(), Path(data).resolve()
    bop_python = bop_python or os.environ.get("POSE6D_BOP_PYTHON") or sys.executable
    toolkit = Path(toolkit or os.environ.get("POSE6D_BOP_TOOLKIT") or data / "bop_toolkit").resolve()
    if not csv.is_file():
        raise FileNotFoundError(f"no file {csv}")
    if csv.stem.count("_") != 1 or "-" not in csv.stem.split("_")[1]:
        raise ValueError(f"{csv.name} is not named METHOD_DATASET-SPLIT.csv, the toolkit reads the dataset from the name")
    dataset = data / csv.stem.split("_")[1].split("-")[0]
    if not dataset.is_dir():
        raise FileNotFoundError(f"no dataset in {dataset}")
    if not (toolkit / "scripts" / "eval_bop19_pose.py").is_file():
        raise FileNotFoundError(f"no bop_toolkit in {toolkit}: clone https://github.com/thodan/bop_toolkit and "
                                "give the folder with --toolkit or POSE6D_BOP_TOOLKIT")
    if shutil.which(bop_python) is None:
        raise FileNotFoundError(f"no interpreter {bop_python}: give one with the toolkit's packages with --bop-python or POSE6D_BOP_PYTHON")
    evals = data / "results" / "bop_eval"
    folder = evals / csv.stem
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "toolkit.log"
    t0 = time.time()
    with log.open("w") as f:
        cmd = [bop_python, Path(__file__).with_name("_bop_raster.py"), toolkit, data, csv, evals]
        code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        said = [x for x in log.read_text(errors="replace").splitlines() if x.strip()]
        last = said[-1] if said else f"exit code {code}"
        raise RuntimeError(f"bop_toolkit failed in {bop_python}: {last} (log: {log})")
    out = {**_collect(folder), "source": f"bop_toolkit {_commit(toolkit)}", "seconds": round(time.time() - t0, 1)}
    (data / "results" / f"{csv.stem.split('_')[0]}.scores.json").write_text(json.dumps(out, indent=1))
    return out
