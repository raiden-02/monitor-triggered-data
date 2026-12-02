"""The simulated arm: one task, two cameras, repeatable resets, and a chosen scene look."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import contextmanager

import mujoco
import numpy as np
import robosuite
from scipy.spatial.transform import Rotation

from mtd.contract import ACTION_DIM, CAMERAS, CONTROL_HZ, IMAGE_SIZE, TASKS, Obs, PrivilegedState
from mtd.looks import Look, Surface, surface_bitmap
from mtd.sensor import apply_sensor

# The cube counts as lifted this far above its starting height (robosuite's own success margin).
_LIFT_GOAL_HEIGHT = 0.04

# Keeps sensor noise independent of every other random stream seeded from the same seed.
_SENSOR_NOISE_STREAM = 0x5E7502

# A picture whose every pixel is zero means the renderer failed; no real scene is that dark.
_BLACK_PICTURE_RETRIES = 3

# Materials painted for each surface role, with a brightness factor per material. The two bins
# in PickPlaceCan ship as light and dark wood; the factor keeps one bin darker than the other.
# PickPlaceCan has no table: the floor under the bins plays that part.
_SURFACE_MATERIALS: dict[str, dict[str, dict[str, float]]] = {
    "PickPlaceCan": {
        "table": {"floorplane": 1.0},
        "bins": {"light-wood": 1.0, "dark-wood": 0.55},
        "object": {"Can_coke": 1.0},
    },
    "Lift": {
        "table": {"table_ceramic": 1.0},
        "bins": {},
        "object": {"cube_redwood_mat": 1.0},
    },
}

# The main light is directional. A moved light is re-aimed at the point this far along its
# original direction, roughly the work area, so it lights the same scene from a new angle.
_LIGHT_AIM_DISTANCE = 0.75

_FIXED_CAMERA = "agentview"


class ArmEnv:
    """A Franka Panda arm doing one robosuite task, observed through `CAMERAS`.

    `reset(seed, look)` puts the object in the same place for the same seed whatever the look,
    so two policies can be tested on identical starting conditions in identical scenes.
    """

    def __init__(self, task: str = "PickPlaceCan", horizon: int = 400) -> None:
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
        self.task = task
        self.horizon = horizon
        self._env = robosuite.make(
            task,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=list(CAMERAS),
            camera_heights=IMAGE_SIZE,
            camera_widths=IMAGE_SIZE,
            control_freq=CONTROL_HZ,
            horizon=horizon,
            ignore_done=True,
            reward_shaping=False,
        )
        if self._env.action_dim != ACTION_DIM:
            raise RuntimeError(f"expected {ACTION_DIM} action values, got {self._env.action_dim}")
        self._lift_start_height = 0.0
        self._scene = _SceneEditor(_SURFACE_MATERIALS[task])
        self.look = Look.training()
        self._sensor_rng = np.random.default_rng()

    def reset(self, seed: int, look: Look | None = None) -> Obs:
        """Start a new attempt. `look=None` means the training look."""
        self.look = Look.training() if look is None else look
        # The object placement sampler keeps a reference to this generator, so it is reseeded
        # in place rather than replaced.
        self._env.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        with self._freeing_replaced_renderer():
            self._env.reset()
        # robosuite rebuilds the model on every reset (hard_reset), so the look is written into
        # the new model each time and the first pictures are taken again afterwards.
        self._scene.apply(self._env.sim, self.look)
        self._env.sim.forward()
        raw = self._render_observations()
        self._sensor_rng = np.random.default_rng([seed, _SENSOR_NOISE_STREAM])
        if self.task == "Lift":
            self._lift_start_height = float(self._object_pos()[2])
        return self._to_obs(raw)

    def step(self, action: np.ndarray) -> tuple[Obs, bool]:
        """Apply one hand movement. Returns the new observation and whether the task is done."""
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._make_render_context_current()
        raw, _, _, _ = self._env.step(action)
        return self._to_obs(raw), bool(self._env._check_success())

    def privileged_state(self) -> PrivilegedState:
        """True simulator values for the scripted expert."""
        raw = self._env._get_observations()
        return PrivilegedState(
            object_pos=self._object_pos(),
            object_quat=self._object_quat(),
            hand_pos=np.array(raw["robot0_eef_pos"]),
            hand_quat=np.array(raw["robot0_eef_quat"]),
            finger_qpos=np.array(raw["robot0_gripper_qpos"]),
            goal_pos=self._goal_pos(),
        )

    def largest_view_size(self) -> int:
        """The largest `render_view` size the renderer's off-screen buffer holds as it is."""
        context = self._env.sim._render_context_offscreen.con
        return min(context.offWidth, context.offHeight)

    def render_view(self, size: int) -> np.ndarray:
        """The fixed camera as a `size` x `size` picture, upright, for people to watch.

        It shows the scene in the current look, without the look's sensor effects. Observations
        are unaffected: no random numbers are drawn and the off-screen buffer is never resized,
        so `size` must not exceed `largest_view_size()`.
        """
        if not 0 < size <= self.largest_view_size():
            raise ValueError(f"view size {size} outside 1 to {self.largest_view_size()}")
        self._make_render_context_current()
        picture = self._env.sim.render(size, size, camera_name=_FIXED_CAMERA)
        return np.ascontiguousarray(picture[::-1])  # robosuite returns the bottom row first

    def close(self) -> None:
        with self._freeing_replaced_renderer():
            self._env.close()

    def _object_body_id(self) -> int:
        if self.task == "Lift":
            return self._env.cube_body_id
        return self._env.obj_body_id["Can"]

    def _object_pos(self) -> np.ndarray:
        return np.array(self._env.sim.data.body_xpos[self._object_body_id()])

    def _object_quat(self) -> np.ndarray:
        wxyz = self._env.sim.data.body_xquat[self._object_body_id()]
        return np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])

    def _goal_pos(self) -> np.ndarray:
        if self.task == "Lift":
            goal = self._object_pos()
            goal[2] = self._lift_start_height + _LIFT_GOAL_HEIGHT
            return goal
        return np.array(self._env.target_bin_placements[self._env.object_to_id["can"]])

    @contextmanager
    def _freeing_replaced_renderer(self) -> Iterator[None]:
        """Free the renderer of a simulator that the wrapped call replaces, safely and at once.

        robosuite drops the old simulator and its renderer into reference cycles, so they are
        freed whenever the garbage collector next runs. The renderer then releases its OpenGL
        buffers in whichever context is current, which by then is the new renderer's: the new
        buffers are deleted and every later picture is all black. Each dropped simulator also
        holds about 1.3 GB until it is collected. So collection is paused during the call, then
        run once with the old context current, and the new context is bound again.
        """
        old_renderer = self._env.sim._render_context_offscreen
        old_context = old_renderer.gl_ctx if old_renderer is not None else None
        del old_renderer
        gc.disable()
        try:
            yield
        finally:
            gc.enable()
        if old_context is not None:
            old_context.make_current()
        del old_context
        gc.collect()
        if self._env.sim is not None and self._env.sim._render_context_offscreen is not None:
            self._make_render_context_current()

    def _make_render_context_current(self) -> None:
        # robosuite binds an OpenGL context only when it creates it. Binding it before every
        # render keeps pictures right when several environments share one process.
        self._env.sim._render_context_offscreen.gl_ctx.make_current()

    def _render_observations(self) -> dict:
        self._make_render_context_current()
        return self._env._get_observations(force_update=True)

    def _rendered_pictures(self, raw: dict) -> np.ndarray:
        """Camera pictures upright, rendered again if the renderer returned an all-black one."""
        for _ in range(_BLACK_PICTURE_RETRIES):
            # robosuite returns pictures bottom row first.
            images = np.stack([raw[f"{camera}_image"][::-1] for camera in CAMERAS])
            if images.reshape(len(CAMERAS), -1).max(axis=1).all():
                return images
            raw = self._render_observations()
        raise RuntimeError(f"renderer returned an all-black picture {_BLACK_PICTURE_RETRIES} times")

    def _to_obs(self, raw: dict) -> Obs:
        images = apply_sensor(self._rendered_pictures(raw), self.look.sensor, self._sensor_rng)
        proprio = np.concatenate(
            [raw["robot0_eef_pos"], raw["robot0_eef_quat"], raw["robot0_gripper_qpos"]]
        ).astype(np.float32)
        return Obs(images=np.ascontiguousarray(images), proprio=proprio)


class _SceneEditor:
    """Writes the visual parts of a `Look` (lights, surfaces, fixed camera) into a MuJoCo model.

    Every value is computed from the model's original values, recorded the first time a model
    is seen, so the scene depends only on the last look applied, never on earlier ones. Only
    fields the renderer reads are written; the physics never reads them.
    """

    def __init__(self, materials: dict[str, dict[str, float]]) -> None:
        self._materials = materials
        self._model: mujoco.MjModel | None = None
        self._original: dict[str, np.ndarray] = {}
        self._original_textures: dict[int, np.ndarray] = {}  # only textures painted so far

    def apply(self, sim, look: Look) -> None:
        """Write `look` into `sim.model` and upload changed textures to the renderer."""
        model = sim.model._model
        if model is not self._model:
            self._remember_original(model)
        self._apply_lighting(model, look)
        self._apply_camera(model, look)
        self._apply_surfaces(sim, model, look)

    def _remember_original(self, model: mujoco.MjModel) -> None:
        self._model = model
        self._original_textures = {}
        headlight = model.vis.headlight
        self._original = {
            "light_pos": model.light_pos.copy(),
            "light_dir": model.light_dir.copy(),
            "light_diffuse": model.light_diffuse.copy(),
            "light_ambient": model.light_ambient.copy(),
            "light_specular": model.light_specular.copy(),
            "headlight_diffuse": headlight.diffuse.copy(),
            "headlight_ambient": headlight.ambient.copy(),
            "headlight_specular": headlight.specular.copy(),
            "cam_pos": model.cam_pos.copy(),
            "cam_quat": model.cam_quat.copy(),
        }

    def _apply_lighting(self, model: mujoco.MjModel, look: Look) -> None:
        light, original = look.lighting, self._original
        tint = np.asarray(light.tint)
        direct = light.diffuse_scale * tint
        ambient = light.ambient_scale * tint

        aim = original["light_pos"] + _LIGHT_AIM_DISTANCE * original["light_dir"]
        position = original["light_pos"] + np.asarray(light.position_offset)
        direction = aim - position
        model.light_pos[:] = position
        model.light_dir[:] = direction / np.linalg.norm(direction, axis=1, keepdims=True)
        model.light_diffuse[:] = original["light_diffuse"] * direct
        model.light_specular[:] = original["light_specular"] * direct
        model.light_ambient[:] = original["light_ambient"] * ambient

        headlight = model.vis.headlight
        headlight.diffuse[:] = original["headlight_diffuse"] * direct
        headlight.specular[:] = original["headlight_specular"] * direct
        headlight.ambient[:] = original["headlight_ambient"] * ambient

    def _apply_camera(self, model: mujoco.MjModel, look: Look) -> None:
        cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, _FIXED_CAMERA)
        offset = look.camera
        model.cam_pos[cam] = self._original["cam_pos"][cam] + np.asarray(offset.position)
        w, x, y, z = self._original["cam_quat"][cam]
        # MuJoCo cameras look along their own -z axis with +y up, so the right, up and viewing
        # axes are the camera frame's x, y and z. Upper-case axes rotate about the turned frame.
        turn = Rotation.from_euler("XYZ", offset.rotation_deg, degrees=True)
        qx, qy, qz, qw = (Rotation.from_quat([x, y, z, w]) * turn).as_quat()
        model.cam_quat[cam] = (qw, qx, qy, qz)

    def _apply_surfaces(self, sim, model: mujoco.MjModel, look: Look) -> None:
        for role, materials in self._materials.items():
            surface: Surface = getattr(look.surfaces, role)
            for material, brightness in materials.items():
                mat = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, material)
                if mat < 0:
                    raise RuntimeError(f"material {material!r} not found in the scene")
                tex = int(model.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB])
                self._paint_texture(sim, model, tex, surface, brightness)

    def _paint_texture(
        self, sim, model: mujoco.MjModel, tex: int, surface: Surface, brightness: float
    ) -> None:
        if model.tex_nchannel[tex] != 3:
            raise RuntimeError(f"texture {tex} is not RGB; only RGB textures can be painted")
        start = model.tex_adr[tex]
        height, width = model.tex_height[tex], model.tex_width[tex]
        pixels = model.tex_data[start : start + height * width * 3]
        if surface.pattern == "original":
            if tex not in self._original_textures:
                return  # never painted on this model, so still original
            pixels[:] = self._original_textures.pop(tex)
        else:
            self._original_textures.setdefault(tex, pixels.copy())
            bitmap = surface_bitmap(surface, height, width)
            if brightness != 1.0:
                bitmap = np.rint(bitmap * brightness).astype(np.uint8)
            pixels[:] = bitmap.reshape(-1)
        # Textures live on the graphics card; a changed bitmap must be sent again.
        sim._render_context_offscreen.upload_texture(tex)
