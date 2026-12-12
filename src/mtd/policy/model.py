"""The Diffusion Policy network (Chi et al., 2023, convolutional variant).

Two parts:
  - `ObservationEncoder` turns the last `n_obs_steps` observations (two pictures and the hand
    state each) into one conditioning vector.
  - `ConditionalUnet1D` takes a noisy 16-step action sequence, the diffusion step and the
    conditioning vector, and predicts the noise that was added to the sequence.

Sizes chosen for 84 x 84 pictures: the paper's ResNet-18 encoder is kept (it is cheap at 76 x 76
crops; 22.4 M parameters for both cameras), and the U-Net widths are halved from the reference
implementation's default (256, 512, 1024) to (128, 256, 512). A 16 x 7 action sequence carries
little information, so the wider U-Net mostly adds parameters and time: 18.3 M parameters here
against 69.1 M at the default widths.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import torch
import torchvision
from torch import nn

from mtd.contract import ACTION_DIM, CAMERAS, PROPRIO_DIM
from mtd.dataset import NormStats

# A dimension whose half range (max - min) / 2 is below this is treated as constant.
CONSTANT_HALF_RANGE = 1e-6


@dataclass(frozen=True)
class PolicyConfig:
    """Shape of the policy network. Stored in every checkpoint."""

    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8
    crop_size: int = 76
    keypoints: int = 32  # spatial-softmax keypoints per camera, as in the paper
    camera_feature_dim: int = 64
    down_dims: tuple[int, ...] = (128, 256, 512)
    kernel_size: int = 5
    n_groups: int = 8
    step_embed_dim: int = 128
    num_train_steps: int = 100
    num_inference_steps: int = 10

    @property
    def obs_feature_dim(self) -> int:
        """Features per observation step: every camera's features plus the hand state."""
        return len(CAMERAS) * self.camera_feature_dim + PROPRIO_DIM

    @property
    def cond_dim(self) -> int:
        """Length of the conditioning vector, which is also what `PolicyRunner.embed` returns."""
        return self.n_obs_steps * self.obs_feature_dim


class Normalizer(nn.Module):
    """Scales actions and proprio to [-1, 1] per dimension from stored min and max.

    A dimension that (nearly) never changed in the data, with a half range below
    `CONSTANT_HALF_RANGE`, is not divided by that range: it is treated as the constant `min`,
    normalises to its offset from it (about 0 on the data) and always unnormalises to it, because
    the data gives no reason to ever output anything else.
    """

    def __init__(self, stats: NormStats):
        super().__init__()
        for name in ("action", "proprio"):
            low = torch.as_tensor(getattr(stats, f"{name}_min"), dtype=torch.float32)
            high = torch.as_tensor(getattr(stats, f"{name}_max"), dtype=torch.float32)
            half_range = (high - low) / 2
            constant = half_range < CONSTANT_HALF_RANGE
            self.register_buffer(f"{name}_center", torch.where(constant, low, low + half_range))
            self.register_buffer(f"{name}_half_range", torch.where(constant, 0.0, half_range))
            self.register_buffer(
                f"{name}_inv_half_range", torch.where(constant, 1.0, 1 / half_range)
            )

    def normalize(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Map raw values of `name` ("action" or "proprio") to the network's [-1, 1] range."""
        return (x - getattr(self, f"{name}_center")) * getattr(self, f"{name}_inv_half_range")

    def unnormalize(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """Inverse of `normalize` (constant dimensions return their constant)."""
        return x * getattr(self, f"{name}_half_range") + getattr(self, f"{name}_center")


class SpatialSoftmax(nn.Module):
    """Keypoint pooling (Levine et al., 2016), used by Diffusion Policy instead of average pooling.

    Each keypoint is a softmax over the feature map's positions; its output is the expected
    (x, y) position under that softmax. This keeps "where" information that averaging discards.
    """

    def __init__(self, in_channels: int, keypoints: int):
        super().__init__()
        self.to_keypoints = nn.Conv2d(in_channels, keypoints, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        b, _, h, w = features.shape
        logits = self.to_keypoints(features).flatten(2)  # (B, K, H*W)
        ys, xs = torch.meshgrid(
            torch.linspace(-1, 1, h, device=features.device),
            torch.linspace(-1, 1, w, device=features.device),
            indexing="ij",
        )
        grid = torch.stack([xs.flatten(), ys.flatten()], dim=1).to(logits.dtype)  # (H*W, 2)
        expected = logits.softmax(dim=-1) @ grid  # (B, K, 2)
        return expected.reshape(b, -1)


def _resnet18_groupnorm() -> nn.Sequential:
    """ResNet-18 trunk, randomly initialised, with BatchNorm replaced by GroupNorm.

    GroupNorm because the policy is used through an exponential moving average of its weights,
    which does not track BatchNorm's running statistics (the paper's reason). The average pool
    and the classifier are removed.
    """
    net = torchvision.models.resnet18(weights=None)

    def replace(module: nn.Module) -> None:
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                channels = child.num_features
                # 16 channels per group, as in Diffusion Policy's reference implementation.
                setattr(module, name, nn.GroupNorm(channels // 16, channels))
            else:
                replace(child)

    replace(net)
    return nn.Sequential(*list(net.children())[:-2])


class CameraEncoder(nn.Module):
    """One camera's picture to `feature_dim` numbers: ResNet-18 -> spatial softmax -> linear."""

    def __init__(self, keypoints: int, feature_dim: int):
        super().__init__()
        self.trunk = _resnet18_groupnorm()
        self.pool = SpatialSoftmax(512, keypoints)
        self.out = nn.Linear(2 * keypoints, feature_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.out(self.pool(self.trunk(images)))


def crop(images: torch.Tensor, size: int, random: bool) -> torch.Tensor:
    """Square crops of (N, C, H, W) pictures: a random position per picture, or the centre."""
    n, _, h, w = images.shape
    if not random:
        top, left = (h - size) // 2, (w - size) // 2
        return images[:, :, top : top + size, left : left + size]
    top = torch.randint(0, h - size + 1, (n, 1, 1), device=images.device)
    left = torch.randint(0, w - size + 1, (n, 1, 1), device=images.device)
    offsets = torch.arange(size, device=images.device)
    rows = (top + offsets.view(1, -1, 1)).expand(n, size, size)
    cols = (left + offsets.view(1, 1, -1)).expand(n, size, size)
    batch = torch.arange(n, device=images.device).view(n, 1, 1)
    # Indexing (batch, row, col) of channels-last pictures gives (N, size, size, C).
    return images.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)


class ObservationEncoder(nn.Module):
    """Observation history to the conditioning vector.

    Per observation step: each camera's picture through its own encoder, concatenated with the
    normalised hand state. The steps are then concatenated in time order, oldest first.
    """

    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config
        self.cameras = nn.ModuleList(
            CameraEncoder(config.keypoints, config.camera_feature_dim) for _ in CAMERAS
        )

    def forward(self, images: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """images (B, T, cameras, H, W, 3) uint8 and normalised proprio (B, T, P) -> (B, cond)."""
        b, t = images.shape[:2]
        pictures = images.flatten(0, 1).permute(0, 1, 4, 2, 3).float() / 255  # (B*T, cam, 3, H, W)
        features = []
        for index, encoder in enumerate(self.cameras):
            view = crop(pictures[:, index], self.config.crop_size, random=self.training)
            features.append(encoder(view))
        features.append(proprio.flatten(0, 1).to(features[0].dtype))
        return torch.cat(features, dim=-1).reshape(b, t * self.config.obs_feature_dim)


class SinusoidalEmbedding(nn.Module):
    """Diffusion step number to a vector of sines and cosines (Vaswani et al., 2017)."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        angles = t.float()[:, None] * freqs[None]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class Conv1dBlock(nn.Sequential):
    """Conv1d -> GroupNorm -> Mish, the U-Net's basic unit."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, n_groups: int):
        super().__init__(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )


class ConditionalResidualBlock1D(nn.Module):
    """Two conv blocks with FiLM conditioning in between (Perez et al., 2018).

    The conditioning vector sets a per-channel scale and shift of the first block's output, so the
    observation and the diffusion step steer every level of the U-Net.
    """

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, kernel_size: int, n_groups: int):
        super().__init__()
        self.block1 = Conv1dBlock(in_ch, out_ch, kernel_size, n_groups)
        self.block2 = Conv1dBlock(out_ch, out_ch, kernel_size, n_groups)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * out_ch))
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = self.block1(x) * scale + shift
        return self.block2(h) + self.skip(x)


class ConditionalUnet1D(nn.Module):
    """1-D U-Net over the action sequence's time axis, conditioned by FiLM (Chi et al., 2023).

    Each level going down halves the sequence length (16 -> 8 -> 4) and widens the channels; the
    way up mirrors it and is joined to the way down by skip connections.
    """

    def __init__(self, config: PolicyConfig):
        super().__init__()
        dsed = config.step_embed_dim
        self.step_encoder = nn.Sequential(
            SinusoidalEmbedding(dsed),
            nn.Linear(dsed, 4 * dsed),
            nn.Mish(),
            nn.Linear(4 * dsed, dsed),
        )
        cond_dim = dsed + config.cond_dim
        k, g = config.kernel_size, config.n_groups
        dims = [ACTION_DIM, *config.down_dims]
        levels = list(itertools.pairwise(dims))

        def res(i: int, o: int) -> ConditionalResidualBlock1D:
            return ConditionalResidualBlock1D(i, o, cond_dim, k, g)

        self.down = nn.ModuleList()
        for index, (dim_in, dim_out) in enumerate(levels):
            last = index == len(levels) - 1
            downsample = nn.Identity() if last else nn.Conv1d(dim_out, dim_out, 3, 2, 1)
            self.down.append(
                nn.ModuleList([res(dim_in, dim_out), res(dim_out, dim_out), downsample])
            )
        widest = config.down_dims[-1]
        self.mid = nn.ModuleList([res(widest, widest), res(widest, widest)])
        self.up = nn.ModuleList()
        for dim_in, dim_out in reversed(levels[1:]):
            upsample = nn.ConvTranspose1d(dim_in, dim_in, 4, 2, 1)
            self.up.append(nn.ModuleList([res(2 * dim_out, dim_in), res(dim_in, dim_in), upsample]))
        start = config.down_dims[0]
        self.final = nn.Sequential(Conv1dBlock(start, start, k, g), nn.Conv1d(start, ACTION_DIM, 1))

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Noisy actions (B, horizon, ACTION_DIM), steps (B,), cond (B, cond_dim) -> noise."""
        cond = torch.cat([self.step_encoder(t), cond], dim=-1)
        h = x.transpose(1, 2)
        skips = []
        for block1, block2, downsample in self.down:
            h = block2(block1(h, cond), cond)
            skips.append(h)
            h = downsample(h)
        for block in self.mid:
            h = block(h, cond)
        for block1, block2, upsample in self.up:
            h = torch.cat([h, skips.pop()], dim=1)
            h = upsample(block2(block1(h, cond), cond))
        return self.final(h).transpose(1, 2)


class DiffusionPolicy(nn.Module):
    """Normaliser, observation encoder and noise-predicting U-Net in one module."""

    def __init__(self, config: PolicyConfig, stats: NormStats):
        super().__init__()
        self.config = config
        self.normalizer = Normalizer(stats)
        self.encoder = ObservationEncoder(config)
        self.unet = ConditionalUnet1D(config)

    def condition(self, images: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Conditioning vector from raw observations: images uint8, proprio not normalised."""
        return self.encoder(images, self.normalizer.normalize("proprio", proprio))

    def predict_noise(
        self, noisy: torch.Tensor, t: torch.Tensor, cond: torch.Tensor
    ) -> torch.Tensor:
        """The U-Net's noise estimate for normalised noisy actions."""
        return self.unet(noisy, t, cond)
