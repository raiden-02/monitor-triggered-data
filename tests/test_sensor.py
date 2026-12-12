"""The camera model: gain, blur, distortion, vignetting, noise and input checks."""

import numpy as np
import pytest

from mtd.sensor import _SRGB_TO_LINEAR, SensorParams, _linear_to_srgb, apply_sensor


def _pictures(seed: int = 0, shape: tuple[int, ...] = (2, 84, 84, 3)) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)


def _flat(value: int, size: int = 32) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_identity_is_bit_exact_and_draws_nothing():
    images = _pictures()
    rng = np.random.default_rng(1)
    state = rng.bit_generator.state
    out = apply_sensor(images, SensorParams(), rng)
    assert out.dtype == np.uint8 and np.array_equal(out, images)
    assert out is not images
    assert rng.bit_generator.state == state


def test_srgb_round_trip_is_exact_for_every_8_bit_value():
    values = np.arange(256, dtype=np.uint8)
    assert np.array_equal(_linear_to_srgb(_SRGB_TO_LINEAR[values]), values)


def test_same_rng_state_gives_same_output():
    images = _pictures()
    params = SensorParams(gain=1.3, shot_noise=0.05, read_noise=0.01, blur_sigma=0.8, k1=0.2)
    a = apply_sensor(images, params, np.random.default_rng(5))
    b = apply_sensor(images, params, np.random.default_rng(5))
    c = apply_sensor(images, params, np.random.default_rng(6))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_shape_and_leading_dimensions_are_kept():
    params = SensorParams(blur_sigma=1.0, k1=0.1, vignette=0.2, read_noise=0.01)
    for shape in [(84, 84, 3), (2, 84, 84, 3), (3, 2, 20, 30, 3)]:
        out = apply_sensor(_pictures(shape=shape), params, np.random.default_rng(0))
        assert out.shape == shape and out.dtype == np.uint8


def test_batched_lens_effects_match_one_picture_at_a_time():
    images = _pictures(shape=(3, 40, 40, 3))
    params = SensorParams(gain=0.8, blur_sigma=1.2, k1=-0.2, vignette=0.3)
    batched = apply_sensor(images, params, np.random.default_rng(0))
    single = np.stack([apply_sensor(im, params, np.random.default_rng(0)) for im in images])
    assert np.array_equal(batched, single)


def test_gain_scales_linear_light():
    # 128 in sRGB is 0.2158 linear; doubling gives 0.4316, which is 176 in sRGB.
    out = apply_sensor(_flat(128), SensorParams(gain=2.0), np.random.default_rng(0))
    assert np.all(out == 176)
    darker = apply_sensor(_flat(128), SensorParams(gain=0.5), np.random.default_rng(0))
    assert np.all(darker < 128)


def test_bright_pixels_clip_to_white():
    out = apply_sensor(_flat(250), SensorParams(gain=3.0), np.random.default_rng(0))
    assert np.all(out == 255)


def test_blur_and_distortion_keep_a_flat_picture_flat():
    params = SensorParams(blur_sigma=2.0, k1=0.3)
    out = apply_sensor(_flat(90), params, np.random.default_rng(0))
    assert np.all(out == 90)


def test_vignetting_darkens_corners_not_centre():
    out = apply_sensor(_flat(200, size=64), SensorParams(vignette=0.4), np.random.default_rng(0))
    assert out[32, 32, 0] >= 199
    assert out[0, 0, 0] < 170
    assert out[0, 0, 0] == out[63, 63, 0] == out[0, 63, 0]


def test_barrel_distortion_pulls_edge_content_inward():
    # A white border one pixel wide: barrel distortion (k1 > 0) samples further out, so the
    # border appears thicker at the picture edge midpoints.
    picture = np.zeros((41, 41, 3), dtype=np.uint8)
    picture[:, -1] = 255
    out = apply_sensor(picture, SensorParams(k1=0.3), np.random.default_rng(0))
    assert out[20, -4:, 0].min() > 0
    assert out[20, :30, 0].max() == 0


def test_shot_noise_grows_with_brightness_in_linear_light():
    params = SensorParams(shot_noise=0.08)
    dark = _SRGB_TO_LINEAR[apply_sensor(_flat(60, 64), params, np.random.default_rng(0))]
    bright = _SRGB_TO_LINEAR[apply_sensor(_flat(200, 64), params, np.random.default_rng(0))]
    assert bright.std() > 1.5 * dark.std() > 0


def test_read_noise_is_present_in_black():
    out = apply_sensor(_flat(0, 64), SensorParams(read_noise=0.02), np.random.default_rng(0))
    assert out.std() > 0


def test_rejects_non_picture_arrays():
    with pytest.raises(ValueError):
        apply_sensor(
            np.zeros((8, 8, 3), dtype=np.float32), SensorParams(gain=2), np.random.default_rng()
        )
    with pytest.raises(ValueError):
        apply_sensor(
            np.zeros((8, 8), dtype=np.uint8), SensorParams(gain=2), np.random.default_rng()
        )
