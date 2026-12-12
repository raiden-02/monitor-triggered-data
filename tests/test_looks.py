"""Look sampling: split ranges, determinism, serialisation and surface bitmaps."""

import json

import numpy as np
import pytest
import yaml

from mtd.looks import (
    FAMILIES,
    PATTERNS,
    SINGLE_FAMILIES,
    SPLITS,
    Look,
    Surface,
    _bands,
    load_look_config,
    sample_look,
    surface_bitmap,
)
from mtd.sensor import SensorParams


def _changed_parts(look: Look) -> set[str]:
    training = Look.training()
    parts = ("lighting", "surfaces", "camera", "sensor")
    return {name for name in parts if getattr(look, name) != getattr(training, name)}


def _inside(value: float, spec: list) -> bool:
    return any(low <= value <= high for low, high in _bands(spec))


def test_training_look_changes_nothing():
    look = Look.training()
    assert look == Look()
    assert look.sensor.is_identity
    assert all(
        getattr(look.surfaces, role).pattern == "original" for role in ("table", "bins", "object")
    )


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("split", SPLITS)
def test_dict_round_trip_survives_json(family, split):
    look = sample_look(family, split, np.random.default_rng(3))
    restored = Look.from_dict(json.loads(json.dumps(look.to_dict())))
    assert restored == look
    assert restored.look_id() == look.look_id()


def test_look_id_is_short_stable_and_distinguishes_looks():
    rng = np.random.default_rng(0)
    ids = {sample_look("mixed", "collect", rng).look_id() for _ in range(50)}
    assert len(ids) == 50
    assert Look.training().look_id() == Look().look_id()
    assert len(Look.training().look_id()) == 12
    # The id depends only on the content, so it is the same in every process.
    assert Look.training().look_id() == Look.from_dict(Look.training().to_dict()).look_id()


def test_same_rng_state_gives_same_look():
    a = sample_look("mixed", "test", np.random.default_rng(9))
    b = sample_look("mixed", "test", np.random.default_rng(9))
    assert a == b


@pytest.mark.parametrize("family", SINGLE_FAMILIES)
def test_single_family_changes_only_that_part(family):
    rng = np.random.default_rng(1)
    for split in SPLITS:
        for _ in range(20):
            assert _changed_parts(sample_look(family, split, rng)) == {family}


def test_mixed_changes_two_or_more_parts():
    rng = np.random.default_rng(2)
    counts = [len(_changed_parts(sample_look("mixed", "collect", rng))) for _ in range(200)]
    assert min(counts) >= 2 and max(counts) == 4


def test_config_splits_never_overlap():
    config = load_look_config()
    for family in SINGLE_FAMILIES:
        collect, test = config[family]["collect"], config[family]["test"]
        for name, spec in collect.items():
            if isinstance(spec[0], str):
                assert not set(spec) & set(test[name])
            else:
                for low, high in _bands(spec):
                    for t_low, t_high in _bands(test[name]):
                        assert high <= t_low or t_high <= low, f"{family}.{name}"


def test_overlapping_config_is_rejected(tmp_path):
    config = load_look_config()
    config["sensor"]["test"]["gain"] = [0.7, 0.9]  # overlaps collect [0.55, 0.75]
    path = tmp_path / "looks.yaml"

    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="sensor.gain"):
        load_look_config(path)


@pytest.mark.parametrize("split", SPLITS)
def test_sampled_values_lie_in_their_split_ranges(split):
    config = load_look_config()
    rng = np.random.default_rng(4)
    for _ in range(100):
        sensor = sample_look("sensor", split, rng).sensor
        for name, spec in config["sensor"][split].items():
            assert _inside(getattr(sensor, name), spec)
        lighting = sample_look("lighting", split, rng).lighting
        ranges = config["lighting"][split]
        assert _inside(lighting.diffuse_scale, ranges["diffuse_scale"])
        assert _inside(lighting.ambient_scale, ranges["ambient_scale"])
        assert _inside(float(np.linalg.norm(lighting.position_offset)), ranges["position_offset_m"])
        camera = sample_look("camera", split, rng).camera
        ranges = config["camera"][split]
        assert _inside(float(np.linalg.norm(camera.position)), ranges["position_offset_m"])
        assert _inside(float(np.linalg.norm(camera.rotation_deg)), ranges["rotation_offset_deg"])
        surfaces = sample_look("surfaces", split, rng).surfaces
        for role in ("table", "bins", "object"):
            assert getattr(surfaces, role).pattern in config["surfaces"][split]["patterns"]


def test_light_tint_keeps_brightness():
    rng = np.random.default_rng(5)
    for _ in range(50):
        tint = np.array(sample_look("lighting", "test", rng).lighting.tint)
        assert tint @ np.array([0.2126, 0.7152, 0.0722]) == pytest.approx(1.0)


def test_unknown_family_or_split_is_rejected():
    with pytest.raises(ValueError):
        sample_look("weather", "collect", np.random.default_rng())
    with pytest.raises(ValueError):
        sample_look("sensor", "train", np.random.default_rng())


@pytest.mark.parametrize("pattern", [p for p in PATTERNS if p != "original"])
def test_surface_bitmap_uses_exactly_its_two_colours(pattern):
    surface = Surface(pattern=pattern, color=(0.9, 0.2, 0.1), color2=(0.1, 0.1, 0.4), seed=7)
    bitmap = surface_bitmap(surface, 60, 90)
    assert bitmap.shape == (60, 90, 3) and bitmap.dtype == np.uint8
    colours = {tuple(c) for c in bitmap.reshape(-1, 3)}
    assert colours == {(230, 51, 26), (26, 26, 102)}
    # Both colours cover a fair share of the surface.
    share = (bitmap[..., 0] == 230).mean()
    assert 0.2 < share < 0.8
    assert np.array_equal(bitmap, surface_bitmap(surface, 60, 90))


def test_original_pattern_has_no_bitmap():
    with pytest.raises(ValueError):
        surface_bitmap(Surface(), 8, 8)


def test_sensor_part_round_trips_as_sensor_params():
    look = sample_look("sensor", "collect", np.random.default_rng(0))
    assert isinstance(Look.from_dict(look.to_dict()).sensor, SensorParams)
