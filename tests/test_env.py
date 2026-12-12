"""The simulator wrapper: observation contract, looks, determinism and rendering."""

import gc

import numpy as np
import pytest

from mtd.contract import CAMERAS, IMAGE_SIZE
from mtd.env import ArmEnv
from mtd.looks import FAMILIES, SPLITS, Look, sample_look

pytestmark = pytest.mark.slow

# Rendering is deterministic, so the same look gives a difference of exactly 0. A look counts as
# visibly different when the mean absolute difference over both pictures is at least 4 grey
# levels (1.5 percent of the 0-255 range): far above 0, yet below the weakest family measured,
# a camera offset that leaves the hand picture untouched.
VISIBLE_CHANGE = 4.0


def _every_part_changed(split: str, seed: int) -> Look:
    rng = np.random.default_rng(seed)
    return Look(
        lighting=sample_look("lighting", split, rng).lighting,
        surfaces=sample_look("surfaces", split, rng).surfaces,
        camera=sample_look("camera", split, rng).camera,
        sensor=sample_look("sensor", split, rng).sensor,
    )


def _actions(count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.uniform(-1, 1, 7) for _ in range(count)]


def _assert_pictures_not_black(images: np.ndarray) -> None:
    assert images.reshape(len(CAMERAS), -1).max(axis=1).all()


@pytest.fixture(scope="module")
def env():
    env = ArmEnv("PickPlaceCan")
    yield env
    env.close()


def test_reset_step_and_state_have_the_contract_shapes(env):
    obs = env.reset(0)
    assert obs.images.shape == (len(CAMERAS), IMAGE_SIZE, IMAGE_SIZE, 3)
    assert obs.images.dtype == np.uint8
    obs, done = env.step(np.zeros(7))
    assert isinstance(done, bool)
    assert env.privileged_state().object_pos.shape == (3,)
    assert env.look == Look.training()


def test_same_seed_and_look_gives_identical_pictures(env):
    look = _every_part_changed("test", seed=1)
    actions = _actions(5)

    def run() -> list[np.ndarray]:
        pictures = [env.reset(3, look).images]
        pictures += [env.step(action)[0].images for action in actions]
        return pictures

    first = run()
    env.reset(4, _every_part_changed("collect", seed=2))  # a different look in between
    second = run()
    for a, b in zip(first, second, strict=True):
        assert np.array_equal(a, b)


def test_look_never_changes_physics(env):
    actions = _actions(15)
    looks = [None, _every_part_changed("collect", seed=5), _every_part_changed("test", seed=6)]
    runs = []
    for look in looks:
        env.reset(11, look)
        states = [env.privileged_state()]
        for action in actions:
            env.step(action)
            states.append(env.privileged_state())
        runs.append(states)
    for states in runs[1:]:
        for expected, got in zip(runs[0], states, strict=True):
            for field in vars(expected):
                assert np.array_equal(getattr(expected, field), getattr(got, field)), field


@pytest.mark.parametrize("family", FAMILIES)
def test_every_family_visibly_changes_the_picture(env, family):
    training = env.reset(2).images.astype(np.float64)
    rng = np.random.default_rng(7)
    for split in SPLITS:
        for _ in range(3):
            pictures = env.reset(2, sample_look(family, split, rng)).images.astype(np.float64)
            difference = np.abs(pictures - training).mean()
            assert difference > VISIBLE_CHANGE, f"{family} {split}: {difference:.2f}"


def test_camera_offset_moves_only_the_fixed_camera(env):
    training = env.reset(2).images
    moved = env.reset(2, sample_look("camera", "test", np.random.default_rng(0))).images
    fixed, hand = CAMERAS.index("agentview"), CAMERAS.index("robot0_eye_in_hand")
    assert not np.array_equal(moved[fixed], training[fixed])
    assert np.array_equal(moved[hand], training[hand])


def test_looks_are_reapplied_after_every_rebuild(env):
    # robosuite rebuilds the whole model at every reset; the look must show each time and
    # the training look must come back exactly afterwards.
    assert env._env.hard_reset
    look = sample_look("surfaces", "collect", np.random.default_rng(0))
    training = env.reset(5).images
    first_model = env._env.sim.model._model
    painted = env.reset(5, look).images
    assert env._env.sim.model._model is not first_model
    assert not np.array_equal(painted, training)
    assert np.array_equal(env.reset(5, look).images, painted)
    assert np.array_equal(env.reset(5).images, training)


def test_sensor_noise_repeats_from_the_seed(env):
    look = Look(sensor=sample_look("sensor", "test", np.random.default_rng(0)).sensor)
    a = env.reset(8, look).images
    b = env.reset(8, look).images
    c = env.reset(9, look).images
    clean = env.reset(9).images
    assert np.array_equal(a, b)
    # A different seed draws different noise over the same starting state's look.
    assert not np.array_equal(c, env.reset(8, look).images)
    assert not np.array_equal(c, clean)


def test_render_view_leaves_observations_unchanged(env):
    look = _every_part_changed("test", seed=3)
    actions = _actions(4)

    def run(size: int | None) -> list[np.ndarray]:
        pictures = [env.reset(6, look).images]
        for action in actions:
            if size is not None:
                view = env.render_view(size)
                assert view.shape == (size, size, 3) and view.dtype == np.uint8
                assert view.max() > 0
            pictures.append(env.step(action)[0].images)
        return pictures

    plain, viewed = run(None), run(env.largest_view_size())
    for a, b in zip(plain, viewed, strict=True):
        assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="view size"):
        env.render_view(env.largest_view_size() + 1)


def test_pictures_survive_garbage_collection(env):
    # Freeing an old renderer while another context is bound must not delete the live renderer's
    # buffers.
    for seed in range(3):
        _assert_pictures_not_black(env.reset(seed).images)
        gc.collect()
        _assert_pictures_not_black(env.step(np.zeros(7))[0].images)


def test_black_picture_is_rendered_again(env, monkeypatch):
    env.reset(0)
    real = env._env._get_observations
    calls = {"count": 0}

    def black_once(force_update=False):
        raw = real(force_update=force_update)
        calls["count"] += 1
        if calls["count"] == 1:
            raw = dict(raw)
            raw[f"{CAMERAS[0]}_image"] = np.zeros_like(raw[f"{CAMERAS[0]}_image"])
        return raw

    monkeypatch.setattr(env._env, "_get_observations", black_once)
    obs, _ = env.step(np.zeros(7))
    _assert_pictures_not_black(obs.images)
    assert calls["count"] >= 2


def test_two_environments_in_one_process_render_their_own_scene():
    lift = ArmEnv("Lift")
    try:
        first = lift.reset(0).images
        can = ArmEnv("PickPlaceCan")
        try:
            can.reset(0)
            _assert_pictures_not_black(can.step(np.zeros(7))[0].images)
        finally:
            can.close()
        again = lift.reset(0).images
        _assert_pictures_not_black(again)
        assert np.array_equal(first, again)
        look = sample_look("surfaces", "test", np.random.default_rng(0))
        assert np.abs(lift.reset(0, look).images.astype(float) - first).mean() > VISIBLE_CHANGE
    finally:
        lift.close()
