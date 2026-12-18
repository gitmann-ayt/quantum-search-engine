"""Write the reproducible databases to data/students_16.csv and data/students_32.csv.

    python scripts/generate_database.py            # default seed 420
    python scripts/generate_database.py --seed 7   # a different (still reproducible) database

Note: the fixed test/demo scenarios in grover_search/scenarios.py were chosen
for seed 420. With another seed the scenario tests will report different
match counts.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grover_search.database import DATA_DIR, DEFAULT_SEED, generate_database  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    for size in (16, 32):
        db = generate_database(size, args.seed)
        path = DATA_DIR / f"students_{size}.csv"
        db.to_csv(path)
        print(f"wrote {path} ({size} records, seed {args.seed})")


if __name__ == "__main__":
    main()
