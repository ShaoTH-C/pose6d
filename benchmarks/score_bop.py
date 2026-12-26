"""Official BOP scores of one result file: the command `pose6d score` without installing the package.

python benchmarks/score_bop.py METHOD_lmo-test.csv [--data DIR] [--bop-python PATH] [--toolkit DIR]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose6d.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["score", *sys.argv[1:]]))
