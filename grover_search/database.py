"""Reproducible student database and its binary encoding.

Every record has four searchable attributes. Each attribute is encoded in a
small fixed number of bits so the quantum lookup circuit can load it into a
data register:

    attribute   values                         bits   encoding
    ---------   ----------------------------   ----   -------------------------
    department  CS, EE, Math, Physics           2     index in DEPARTMENTS
    gpa         2.00 .. 4.00                    2     band index (see GPA_BANDS)
    age         18 .. 25                        3     age - AGE_MIN
    eligible    True / False                    1     1 = eligible

The database size N must be a power of two (16 or 32 in this project), so the
record index fits exactly in n = log2(N) qubits.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

DEPARTMENTS: tuple[str, ...] = ("CS", "EE", "Math", "Physics")

# Lower edge of each GPA band. Band b covers [GPA_BANDS[b], GPA_BANDS[b+1]).
GPA_BANDS: tuple[float, ...] = (0.0, 2.5, 3.0, 3.5)
# GPA thresholds a query may use; each one is exactly the lower edge of a band,
# so "gpa >= threshold" is equivalent to "band >= band_of(threshold)".
GPA_THRESHOLDS: tuple[float, ...] = (2.5, 3.0, 3.5)

AGE_MIN = 18
AGE_MAX = 25

# Number of qubits used to store each attribute.
FIELD_BITS: dict[str, int] = {"department": 2, "gpa_band": 2, "age": 3, "eligible": 1}
FIELDS: tuple[str, ...] = ("department", "gpa_band", "age", "eligible")

DEFAULT_SEED = 420

_FIRST_NAMES = (
    "Ayesha", "Ali", "Fatima", "Hamza", "Zainab", "Usman", "Maryam", "Bilal",
    "Hira", "Omar", "Sana", "Ahmed", "Noor", "Hassan", "Iqra", "Saad",
    "Amna", "Danish", "Mahnoor", "Fahad", "Areeba", "Talha", "Laiba", "Zain",
)
_LAST_NAMES = (
    "Khan", "Ahmed", "Malik", "Hussain", "Raza", "Siddiqui", "Qureshi", "Butt",
    "Sheikh", "Iqbal", "Chaudhry", "Mirza", "Anwar", "Javed", "Aslam", "Farooq",
)


def gpa_band(gpa: float) -> int:
    """Return the band index (0..3) that a GPA falls into."""
    band = 0
    for b, edge in enumerate(GPA_BANDS):
        if gpa >= edge:
            band = b
    return band


@dataclass(frozen=True)
class Student:
    id: int
    name: str
    department: str
    gpa: float
    age: int
    eligible: bool

    def field_value(self, field: str) -> int:
        """Integer value of an attribute as it is stored in qubits."""
        if field == "department":
            return DEPARTMENTS.index(self.department)
        if field == "gpa_band":
            return gpa_band(self.gpa)
        if field == "age":
            return self.age - AGE_MIN
        if field == "eligible":
            return int(self.eligible)
        raise KeyError(field)


class StudentDatabase:
    """An ordered list of N students, where N is a power of two."""

    def __init__(self, students: list[Student]):
        n = len(students)
        if n < 2 or n & (n - 1):
            raise ValueError(f"database size must be a power of two >= 2, got {n}")
        for i, s in enumerate(students):
            if s.id != i:
                raise ValueError(f"record {i} has id {s.id}; ids must be 0..N-1 in order")
            if s.department not in DEPARTMENTS:
                raise ValueError(f"record {i}: unknown department {s.department!r}")
            if not AGE_MIN <= s.age <= AGE_MAX:
                raise ValueError(f"record {i}: age {s.age} outside {AGE_MIN}..{AGE_MAX}")
            if not 0.0 <= s.gpa <= 4.0:
                raise ValueError(f"record {i}: gpa {s.gpa} outside 0..4")
        self.students = list(students)

    @property
    def size(self) -> int:
        return len(self.students)

    @property
    def num_index_qubits(self) -> int:
        return int(math.log2(self.size))

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, i: int) -> Student:
        return self.students[i]

    def __iter__(self):
        return iter(self.students)

    # ---------------------------------------------------------------- I/O
    def to_csv(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "name", "department", "gpa", "age", "eligible"])
            writer.writeheader()
            for s in self.students:
                row = asdict(s)
                row["gpa"] = f"{s.gpa:.2f}"
                row["eligible"] = "yes" if s.eligible else "no"
                writer.writerow(row)

    @classmethod
    def from_csv(cls, path: str | Path) -> "StudentDatabase":
        students = []
        with Path(path).open(newline="") as f:
            for row in csv.DictReader(f):
                students.append(
                    Student(
                        id=int(row["id"]),
                        name=row["name"],
                        department=row["department"],
                        gpa=float(row["gpa"]),
                        age=int(row["age"]),
                        eligible=row["eligible"].strip().lower() in ("yes", "true", "1"),
                    )
                )
        return cls(students)

    def to_rows(self) -> list[dict]:
        """Records as plain dictionaries (handy for pandas / Streamlit)."""
        return [
            {
                "id": s.id,
                "name": s.name,
                "department": s.department,
                "gpa": round(s.gpa, 2),
                "age": s.age,
                "eligible": "yes" if s.eligible else "no",
            }
            for s in self.students
        ]


def generate_database(size: int = 32, seed: int = DEFAULT_SEED) -> StudentDatabase:
    """Create a reproducible random database: the same (size, seed) always gives
    the same records."""
    rng = np.random.default_rng(seed)
    students = []
    used_names: set[str] = set()
    for i in range(size):
        while True:
            name = f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
            if name not in used_names:
                used_names.add(name)
                break
        department = str(rng.choice(DEPARTMENTS))
        gpa = float(np.clip(round(rng.normal(3.0, 0.45), 2), 2.0, 4.0))
        age = int(rng.integers(AGE_MIN, AGE_MAX + 1))
        eligible = bool(rng.random() < 0.6)
        students.append(Student(i, name, department, gpa, age, eligible))
    return StudentDatabase(students)


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_database(size: int = 32) -> StudentDatabase:
    """Load the project's saved database (data/students_<size>.csv). If the file
    does not exist yet it is generated with the default seed."""
    path = DATA_DIR / f"students_{size}.csv"
    if path.exists():
        return StudentDatabase.from_csv(path)
    return generate_database(size, DEFAULT_SEED)
