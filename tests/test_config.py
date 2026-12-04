from xgxai import config as c


def test_v1_and_v2_have_no_leaky_features():
    for v in ("v1", "v2"):
        assert not set(c.FEATURE_SETS[v]) & set(c.LEAKY_FEATURES)


def test_v0_is_v1_plus_leaky_and_v2_is_v1_plus_freeze():
    assert c.FEATURE_SETS["v0"] == c.FEATURE_SETS["v1"] + c.LEAKY_FEATURES
    assert c.FEATURE_SETS["v2"] == c.FEATURE_SETS["v1"] + c.FREEZE_FEATURES


def test_split_fractions_sum_to_one():
    assert abs(sum(c.SPLIT_FRACTIONS) - 1) < 1e-9
