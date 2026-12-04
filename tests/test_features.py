from xgxai.config import FREEZE_FEATURES, LEAKY_FEATURES
from xgxai.features import build_features, feature_groups, get_X


def test_build_features_adds_geometry_and_freeze(make_shots):
    df = build_features(make_shots())
    assert {"distance", "angle", *FREEZE_FEATURES} <= set(df.columns)
    assert df.loc[0, "distance"] == 12


def test_get_X_columns_are_deterministic_and_complete(make_shots):
    X = get_X(build_features(make_shots()), "v1")
    assert "body_part=Head" in X.columns and "technique=Overhead Kick" in X.columns
    assert X.dtypes.eq("float64").all()
    assert list(X.columns) == list(get_X(build_features(make_shots().iloc[:1]), "v1").columns)


def test_unseen_category_gives_all_zero_dummies(make_shots):  # Review Focus 3
    s = make_shots()
    s.loc[0, "technique"] = "Scorpion Kick"
    X = get_X(build_features(s), "v1")
    assert X.filter(like="technique=").iloc[0].sum() == 0
    assert not any("Scorpion" in col for col in X.columns)


def test_versions_differ_only_by_leaky_or_freeze(make_shots):
    df = build_features(make_shots())
    v0, v1, v2 = (set(get_X(df, v).columns) for v in ("v0", "v1", "v2"))
    assert v0 - v1 == set(LEAKY_FEATURES) and v2 - v1 == set(FREEZE_FEATURES)


def test_feature_groups():
    assert feature_groups(["body_part=Head", "distance"]) == {
        "body_part=Head": "body_part", "distance": "distance"}


def test_get_X_features_override(make_shots):
    from xgxai.config import FEATURE_SETS
    df = build_features(make_shots())
    assert get_X(df, "v2", features=FEATURE_SETS["v1"]).equals(get_X(df, "v1"))
