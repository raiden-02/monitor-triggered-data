"""Scene appearances ("looks"): what they contain, how they are stored and how they are drawn.

A `Look` has four independent parts (docs/protocol.md section 4):

- `Lighting`: where the main light shines from, how bright it is and its colour.
- `Surfaces`: the pattern and colours painted on the table, the bins and the object.
- `CameraOffset`: a small shift and turn of the fixed `agentview` camera.
- `SensorParams`: exposure, noise, blur and lens effects applied to the finished picture.

The training look leaves the scene as robosuite builds it. `sample_look` draws unfamiliar looks
from the value ranges in `configs/looks.yaml`, with separate, non-overlapping ranges for the
`collect` and `test` splits. This module only describes looks; `mtd.env` applies them to the
simulator.
"""

from __future__ import annotations

import colorsys
import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.ndimage import zoom

from mtd.sensor import SensorParams

FAMILIES: tuple[str, ...] = ("lighting", "surfaces", "camera", "sensor", "mixed")
SINGLE_FAMILIES: tuple[str, ...] = ("lighting", "surfaces", "camera", "sensor")
SPLITS: tuple[str, ...] = ("collect", "test")
SURFACE_ROLES: tuple[str, ...] = ("table", "bins", "object")
PATTERNS: tuple[str, ...] = ("original", "checker", "stripes", "blotches", "waves")

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "looks.yaml"

Vec3 = tuple[float, float, float]


@dataclass(frozen=True)
class Lighting:
    """Changes to the scene lights. The defaults keep the training lighting."""

    position_offset: Vec3 = (0.0, 0.0, 0.0)  # metres added to the main light's position
    diffuse_scale: float = 1.0  # multiplies direct light (main light and camera headlight)
    ambient_scale: float = 1.0  # multiplies the light that reaches every surface equally
    tint: Vec3 = (1.0, 1.0, 1.0)  # colour multiplier on every light, luminance kept at 1


@dataclass(frozen=True)
class Surface:
    """How one kind of surface is painted. `original` keeps the texture robosuite ships."""

    pattern: str = "original"
    color: Vec3 = (1.0, 1.0, 1.0)  # first pattern colour, RGB in [0, 1]
    color2: Vec3 = (1.0, 1.0, 1.0)  # second pattern colour
    seed: int = 0  # fixes the random shapes of `blotches` and `waves`


@dataclass(frozen=True)
class Surfaces:
    """Paint for the table, the bins and the object to move."""

    table: Surface = field(default_factory=Surface)
    bins: Surface = field(default_factory=Surface)
    object: Surface = field(default_factory=Surface)


@dataclass(frozen=True)
class CameraOffset:
    """A shift and turn of the fixed `agentview` camera. The hand camera never moves."""

    position: Vec3 = (0.0, 0.0, 0.0)  # metres, world axes
    # Degrees about the camera's own right, up and viewing axes, applied in that order.
    rotation_deg: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Look:
    """A full description of how the scene is drawn."""

    lighting: Lighting = field(default_factory=Lighting)
    surfaces: Surfaces = field(default_factory=Surfaces)
    camera: CameraOffset = field(default_factory=CameraOffset)
    sensor: SensorParams = field(default_factory=SensorParams)

    @staticmethod
    def training() -> Look:
        """The look the first policy is trained in: the scene exactly as robosuite draws it."""
        return Look()

    def to_dict(self) -> dict[str, Any]:
        """Plain nested dict of numbers, strings and lists; safe to store as JSON."""
        return json.loads(json.dumps(asdict(self)))

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Look:
        """Inverse of `to_dict`."""
        surfaces = data["surfaces"]
        return Look(
            lighting=Lighting(**_tuples(data["lighting"])),
            surfaces=Surfaces(
                **{role: Surface(**_tuples(surfaces[role])) for role in SURFACE_ROLES}
            ),
            camera=CameraOffset(**_tuples(data["camera"])),
            sensor=SensorParams(**data["sensor"]),
        )

    def look_id(self) -> str:
        """Short stable name: the same look always gives the same 12 hex characters."""
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:12]


def _tuples(fields: dict[str, Any]) -> dict[str, Any]:
    return {
        key: tuple(value) if isinstance(value, list) else value for key, value in fields.items()
    }


# ---------------------------------------------------------------------------------------------
# Sampling


def load_look_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the look ranges and check that collect and test ranges never overlap."""
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for family in SINGLE_FAMILIES:
        collect, test = config[family]["collect"], config[family]["test"]
        if collect.keys() != test.keys():
            raise ValueError(f"{family}: collect and test list different parameters")
        for name in collect:
            if _overlap(collect[name], test[name]):
                raise ValueError(f"{family}.{name}: collect and test ranges overlap")
    return config


@cache
def _default_config() -> dict[str, Any]:
    return load_look_config(DEFAULT_CONFIG)


def _bands(spec: list) -> list[tuple[float, float]]:
    """Normalise [low, high] or [[low, high], ...] to a list of bands."""
    if all(isinstance(value, (int, float)) for value in spec):
        return [(float(spec[0]), float(spec[1]))]
    return [(float(low), float(high)) for low, high in spec]


def _overlap(a: list, b: list) -> bool:
    if all(isinstance(value, str) for value in a + b):
        return bool(set(a) & set(b))
    return any(lo_a < hi_b and lo_b < hi_a for lo_a, hi_a in _bands(a) for lo_b, hi_b in _bands(b))


def _uniform(spec: list, rng: np.random.Generator) -> float:
    """One value drawn uniformly over the union of the bands in `spec`."""
    bands = _bands(spec)
    widths = np.array([high - low for low, high in bands])
    low, high = bands[rng.choice(len(bands), p=widths / widths.sum())]
    return float(rng.uniform(low, high))


def _random_vector(spec: list, rng: np.random.Generator) -> Vec3:
    """A vector in a uniformly random direction whose length is drawn from `spec`."""
    direction = rng.standard_normal(3)
    direction /= np.linalg.norm(direction)
    return tuple(float(v) for v in direction * _uniform(spec, rng))


def _hsv(hue: float, saturation: float, value: float) -> Vec3:
    return tuple(float(c) for c in colorsys.hsv_to_rgb(hue % 1.0, saturation, value))


def _sample_lighting(ranges: dict, rng: np.random.Generator) -> Lighting:
    tint = np.array(_hsv(rng.uniform(), _uniform(ranges["tint_saturation"], rng), 1.0))
    tint /= tint @ np.array([0.2126, 0.7152, 0.0722])  # keep perceived brightness at 1
    return Lighting(
        position_offset=_random_vector(ranges["position_offset_m"], rng),
        diffuse_scale=_uniform(ranges["diffuse_scale"], rng),
        ambient_scale=_uniform(ranges["ambient_scale"], rng),
        tint=tuple(float(c) for c in tint),
    )


def _sample_surface(ranges: dict, shared: dict, rng: np.random.Generator) -> Surface:
    hue = _uniform(ranges["hue"], rng)
    saturation = _uniform(shared["saturation"], rng)
    value = _uniform(shared["value"], rng)
    # The second colour is a darker neighbour hue, so the pattern reads as one painted surface.
    hue2 = hue + rng.uniform(-0.06, 0.06)
    return Surface(
        pattern=str(rng.choice(ranges["patterns"])),
        color=_hsv(hue, saturation, value),
        color2=_hsv(hue2, saturation, value * _uniform(shared["dark_ratio"], rng)),
        seed=int(rng.integers(2**31)),
    )


def _sample_surfaces(config: dict, split: str, rng: np.random.Generator) -> Surfaces:
    ranges, shared = config["surfaces"][split], config["surfaces"]["shared"]
    return Surfaces(**{role: _sample_surface(ranges, shared, rng) for role in SURFACE_ROLES})


def _sample_camera(ranges: dict, rng: np.random.Generator) -> CameraOffset:
    return CameraOffset(
        position=_random_vector(ranges["position_offset_m"], rng),
        rotation_deg=_random_vector(ranges["rotation_offset_deg"], rng),
    )


def _sample_sensor(ranges: dict, rng: np.random.Generator) -> SensorParams:
    return SensorParams(**{name: _uniform(spec, rng) for name, spec in ranges.items()})


def sample_look(
    family: str, split: str, rng: np.random.Generator, config: dict | None = None
) -> Look:
    """Draw one unfamiliar look.

    family: which part changes (`lighting`, `surfaces`, `camera`, `sensor`) or `mixed` for two
        or more parts at once. Parts not changed keep their training values.
    split: `collect` or `test`; the two draw from non-overlapping ranges.
    config: ranges from `load_look_config`; defaults to `configs/looks.yaml`.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown look family {family!r}, expected one of {FAMILIES}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    config = _default_config() if config is None else config

    if family == "mixed":
        low, high = config["mixed"]["families"]
        count = int(rng.integers(low, high + 1))
        changed = set(rng.choice(SINGLE_FAMILIES, size=count, replace=False).tolist())
    else:
        changed = {family}

    parts: dict[str, Any] = {}
    if "lighting" in changed:
        parts["lighting"] = _sample_lighting(config["lighting"][split], rng)
    if "surfaces" in changed:
        parts["surfaces"] = _sample_surfaces(config, split, rng)
    if "camera" in changed:
        parts["camera"] = _sample_camera(config["camera"][split], rng)
    if "sensor" in changed:
        parts["sensor"] = _sample_sensor(config["sensor"][split], rng)
    return Look(**parts)


# ---------------------------------------------------------------------------------------------
# Surface patterns


def surface_bitmap(surface: Surface, height: int, width: int) -> np.ndarray:
    """The texture picture for a painted surface, shaped (height, width, 3) uint8.

    Pattern sizes are fractions of the texture, so they look alike on textures of any size.
    `original` has no bitmap of its own and is rejected here.
    """
    if surface.pattern not in PATTERNS or surface.pattern == "original":
        raise ValueError(f"no bitmap for pattern {surface.pattern!r}")
    y = (np.arange(height) + 0.5)[:, None] / height
    x = (np.arange(width) + 0.5)[None, :] / width
    if surface.pattern == "checker":
        mask = (np.floor(y * 6) + np.floor(x * 6)) % 2 == 0
    elif surface.pattern == "stripes":
        mask = np.broadcast_to(np.floor(x * 8) % 2 == 0, (height, width))
    else:
        rng = np.random.default_rng(surface.seed)
        if surface.pattern == "blotches":
            mask = _smooth_noise(rng, height, width, cells=6) > 0.0
        else:  # waves: wavy bands like wood grain or marble veins
            bend = _smooth_noise(rng, height, width, cells=3)
            mask = np.sin(2 * np.pi * (5 * y + 0.8 * bend)) > 0.0
    colors = np.rint(np.array([surface.color2, surface.color]) * 255).astype(np.uint8)
    return colors[mask.astype(np.intp)]


def _smooth_noise(rng: np.random.Generator, height: int, width: int, cells: int) -> np.ndarray:
    """Zero-mean random field with about `cells` blobs across, upsampled smoothly."""
    coarse = rng.standard_normal((cells + 1, cells + 1))
    field_ = zoom(coarse, (height / (cells + 1), width / (cells + 1)), order=3, mode="grid-wrap")
    return field_[:height, :width] - np.median(field_)
