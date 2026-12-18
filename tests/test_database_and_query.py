import pytest

from grover_search.database import (
    AGE_MAX,
    AGE_MIN,
    DATA_DIR,
    DEPARTMENTS,
    FIELD_BITS,
    StudentDatabase,
    generate_database,
    gpa_band,
    load_database,
)
from grover_search.query import Query
from grover_search.scenarios import SCENARIOS


def test_generation_is_reproducible():
    assert generate_database(32, seed=420).students == generate_database(32, seed=420).students
    assert generate_database(32, seed=420).students != generate_database(32, seed=421).students


@pytest.mark.parametrize("size", [16, 32])
def test_saved_csv_matches_generator(size):
    path = DATA_DIR / f"students_{size}.csv"
    assert path.exists(), "run scripts/generate_database.py"
    assert load_database(size).students == generate_database(size).students


def test_database_size_must_be_power_of_two():
    db = generate_database(32)
    with pytest.raises(ValueError):
        StudentDatabase(db.students[:24])


@pytest.mark.parametrize("size", [16, 32])
def test_encoded_values_fit_their_bits(size):
    for s in generate_database(size):
        for field, bits in FIELD_BITS.items():
            assert 0 <= s.field_value(field) < 2**bits
        assert s.department in DEPARTMENTS
        assert AGE_MIN <= s.age <= AGE_MAX


def test_gpa_bands():
    assert [gpa_band(g) for g in (2.0, 2.49, 2.5, 2.99, 3.0, 3.49, 3.5, 4.0)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_band_comparison_equals_gpa_comparison():
    db = generate_database(32)
    for threshold in (2.5, 3.0, 3.5):
        q = Query(min_gpa=threshold)
        for s in db:
            assert (s.gpa >= threshold) == (gpa_band(s.gpa) >= q.min_gpa_band())


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: f"N{s.size}-{s.name}")
def test_scenarios_have_expected_matches(sc):
    db = load_database(sc.size)
    assert tuple(sc.query.matching_indices(db)) == sc.expected
    assert sc.query.num_criteria >= 3


def test_query_validation():
    with pytest.raises(ValueError):
        Query()                      # no criteria
    with pytest.raises(ValueError):
        Query(department="Biology")
    with pytest.raises(ValueError):
        Query(min_gpa=3.2)           # not a band edge
    with pytest.raises(ValueError):
        Query(max_age=30)
