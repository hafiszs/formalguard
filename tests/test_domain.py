import pandas as pd
import pytest
import z3

from formalguard import Domain, Feature


def test_feature_validation():
    with pytest.raises(ValueError):
        Feature("a", "real")            # unbounded
    with pytest.raises(ValueError):
        Feature("a", "int", 5, 1)       # low > high
    f = Feature("flag", "bool")
    assert (f.low, f.high) == (0, 1)


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        Domain([Feature("a", "bool"), Feature("a", "bool")])


def test_from_dataframe_infers_kinds_and_bounds():
    df = pd.DataFrame({
        "age": [30, 50, 70],
        "bp": [110.5, 130.0, 180.25],
        "smoker": [True, False, True],
    })
    d = Domain.from_dataframe(df)
    by_name = {f.name: f for f in d.features}
    assert by_name["age"].kind == "int" and (by_name["age"].low, by_name["age"].high) == (30, 70)
    assert by_name["bp"].kind == "real" and (by_name["bp"].low, by_name["bp"].high) == (110.5, 180.25)
    assert by_name["smoker"].kind == "bool"


def test_overrides_widen_bounds():
    df = pd.DataFrame({"age": [30, 50, 70]})
    d = Domain.from_dataframe(df, overrides={"age": {"low": 0, "high": 120}})
    assert (d.features[0].low, d.features[0].high) == (0, 120)


def test_from_dataframe_rejects_text_and_nan():
    with pytest.raises(TypeError):
        Domain.from_dataframe(pd.DataFrame({"c": ["a", "b"]}))
    with pytest.raises(ValueError):
        Domain.from_dataframe(pd.DataFrame({"x": [1.0, float("nan")]}))


def test_constraints_enforce_bounds():
    d = Domain([Feature("age", "int", 0, 120),
                Feature("bp", "real", 50.0, 250.0),
                Feature("flag", "bool")])
    v = d.z3_vars()
    s = z3.Solver()
    s.add(*d.constraints(v))
    assert s.check() == z3.sat

    for bad in (v["age"] == -5, v["age"] == 121, v["flag"] == 2, v["bp"] < 50):
        s.push()
        s.add(bad)
        assert s.check() == z3.unsat
        s.pop()


def test_sample_stays_within_bounds():
    d = Domain([Feature("age", "int", 0, 120), Feature("bp", "real", 50.0, 250.0)])
    df = d.sample(500, seed=3)
    assert df["age"].between(0, 120).all()
    assert df["bp"].between(50.0, 250.0).all()
