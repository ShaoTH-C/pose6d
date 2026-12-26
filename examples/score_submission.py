"""Official score of a BOP result file: python examples/score_submission.py METHOD_lmo-test.csv DATA
Needs the dataset in DATA and a checkout of bop_toolkit, see pose6d score --help."""
import sys

from pose6d.scoring import score

result = score(sys.argv[1], sys.argv[2])
print(f"AR {result['ar']:.3f}")
for obj, row in result["per_obj"].items():
    print(f"  object {obj:>2}  {row['ar']:.3f}")
