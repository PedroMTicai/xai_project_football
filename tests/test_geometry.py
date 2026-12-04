import math

from xgxai.config import FREEZE_FEATURES
from xgxai.features import (freeze_frame_features, in_shot_cone, point_line_distance,
                            shot_angle, shot_distance, shot_features_from_location)


def ff(loc, teammate=False, pos="Center Back"):
    return {"location": list(loc), "teammate": teammate, "position": {"name": pos}}


def test_distance_and_angle_penalty_spot_like():
    assert shot_distance(108, 40) == 12
    assert math.isclose(shot_angle(108, 40), 2 * math.atan(4 / 12), rel_tol=1e-9)


def test_angle_degenerate_positions():  # Review Focus 2
    assert shot_angle(120, 30) == 0.0
    assert shot_angle(120, 40) == math.pi
    assert shot_distance(120, 40) == 0.0


def test_cone_membership():
    assert in_shot_cone(115, 40, 108, 40)
    assert not in_shot_cone(115, 30, 108, 40)
    assert in_shot_cone(120, 36, 108, 40)  # vertex is inclusive


def test_point_line_distance():
    assert math.isclose(point_line_distance(110, 42, 100, 40, 120, 40), 2.0)


def test_freeze_frame_features_counts_and_keeper():
    frame = [ff((115, 40)), ff((112, 41)), ff((109, 45)), ff((114, 40), teammate=True),
             ff((119, 40.5), pos="Goalkeeper")]
    f = freeze_frame_features(108, 40, frame)
    assert list(f) == FREEZE_FEATURES
    assert f["n_def_in_cone"] == 2 and f["n_players_in_cone"] == 4
    assert math.isclose(f["dist_nearest_def"], math.hypot(4, 1))
    assert f["n_def_within_2m"] == 0 and f["n_def_within_5m"] == 1
    assert math.isclose(f["gk_dist_to_goal_line"], 1.0)
    assert math.isclose(f["gk_dist_to_shot_line"], 0.5)
    assert f["gk_in_cone"] == 1.0 and f["gk_in_frame"] == 1.0


def test_freeze_frame_without_keeper_or_defenders():  # Review Focus 1
    f = freeze_frame_features(108, 40, [ff((100, 40), teammate=True)])
    assert f["gk_in_frame"] == 0.0 and f["gk_dist_to_goal_line"] == 0.0
    assert f["dist_nearest_def"] == 40.0 and f["n_def_in_cone"] == 0
    assert all(math.isfinite(v) for v in f.values())


def test_shot_features_from_location_keys():
    f = shot_features_from_location(108, 40, [])
    assert {"x", "y", "distance", "angle"} | set(FREEZE_FEATURES) == set(f)
