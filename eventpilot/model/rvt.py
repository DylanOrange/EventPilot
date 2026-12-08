"""RVT-B event encoder, a re-implementation of https://github.com/uzh-rpg/RVT (MIT) that loads its weights."""

from __future__ import annotations

import torch
from torch import Tensor, nn

EMBED_DIM = 64
DIM_MULTIPLIER = (1, 2, 4, 8)
INPUT_CHANNELS = 20
DIM_HEAD = 32
MLP_RATIO = 4
LAYER_SCALE_INIT = 1e-5
NORM_EPS = 1e-5

LstmState = tuple[Tensor, Tensor]


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float = LAYER_SCALE_INIT) -> None:
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class Downsample(nn.Module):
    """Overlapping strided convolution, NCHW in, normalised NHWC out."""

    def __init__(self, dim_in: int, dim_out: int, factor: int) -> None:
        super().__init__()
        kernel = 2 * (factor - 1) + 1
        self.conv = nn.Conv2d(dim_in, dim_out, kernel, stride=factor, padding=kernel // 2, bias=False)
        self.norm = nn.LayerNorm(dim_out, eps=NORM_EPS)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(self.conv(x).permute(0, 2, 3, 1))


class SelfAttention(nn.Module):
    """Multi-head self-attention over the tokens of each partition, channels last."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.heads = dim // DIM_HEAD
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        b, shape = x.shape[0], x.shape[:-1]
        q, k, v = self.qkv(x).view(b, -1, self.heads, 3 * DIM_HEAD).transpose(1, 2).chunk(3, dim=3)
        attn = (q @ k.transpose(-2, -1) * DIM_HEAD ** -0.5).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(shape + (-1,)))


class Mlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        hidden = dim * MLP_RATIO
        self.net = nn.Sequential(nn.Sequential(nn.Linear(dim, hidden), nn.GELU()), nn.Dropout(0.0),
                                 nn.Linear(hidden, dim))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _window_partition(x: Tensor, size: tuple[int, int]) -> Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // size[0], size[0], w // size[1], size[1], c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, size[0], size[1], c)


def _window_reverse(x: Tensor, size: tuple[int, int], hw: tuple[int, int]) -> Tensor:
    h, w = hw
    x = x.view(-1, h // size[0], w // size[1], size[0], size[1], x.shape[-1])
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, h, w, x.shape[-1])


def _grid_partition(x: Tensor, size: tuple[int, int]) -> Tensor:
    b, h, w, c = x.shape
    x = x.view(b, size[0], h // size[0], size[1], w // size[1], c)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(-1, size[0], size[1], c)


def _grid_reverse(x: Tensor, size: tuple[int, int], hw: tuple[int, int]) -> Tensor:
    h, w = hw
    x = x.view(-1, h // size[0], w // size[1], size[0], size[1], x.shape[-1])
    return x.permute(0, 3, 1, 4, 2, 5).reshape(-1, h, w, x.shape[-1])


class PartitionAttention(nn.Module):
    """Attention within local windows or across a sparse grid, then an MLP."""

    def __init__(self, dim: int, partition: tuple[int, int], grid: bool, skip_first_norm: bool) -> None:
        super().__init__()
        self.partition, self.grid = partition, grid
        self.norm1 = nn.Identity() if skip_first_norm else nn.LayerNorm(dim, eps=NORM_EPS)
        self.self_attn = SelfAttention(dim)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=NORM_EPS)
        self.mlp = Mlp(dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: Tensor) -> Tensor:
        hw = (x.shape[1], x.shape[2])
        split, merge = (_grid_partition, _grid_reverse) if self.grid else (_window_partition, _window_reverse)
        x = x + self.ls1(merge(self.self_attn(split(self.norm1(x), self.partition)), self.partition, hw))
        return x + self.ls2(self.mlp(self.norm2(x)))


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, partition: tuple[int, int], skip_first_norm: bool) -> None:
        super().__init__()
        self.att_window = PartitionAttention(dim, partition, grid=False, skip_first_norm=skip_first_norm)
        self.att_grid = PartitionAttention(dim, partition, grid=True, skip_first_norm=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.att_grid(self.att_window(x))


class ConvLSTM(nn.Module):
    """LSTM cell with 1 x 1 convolutions, NCHW."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.conv1x1 = nn.Conv2d(2 * dim, 4 * dim, kernel_size=1)

    def forward(self, x: Tensor, state: LstmState | None) -> LstmState:
        h, c = (torch.zeros_like(x), torch.zeros_like(x)) if state is None else state
        gates, cell_input = torch.tensor_split(self.conv1x1(torch.cat((x, h), dim=1)), [3 * self.dim], dim=1)
        forget, update, output = torch.tensor_split(torch.sigmoid(gates), 3, dim=1)
        c = forget * c + update * torch.tanh(cell_input)
        return output * torch.tanh(c), c


class Stage(nn.Module):
    def __init__(self, dim_in: int, dim: int, factor: int, partition: tuple[int, int]) -> None:
        super().__init__()
        self.downsample_cf2cl = Downsample(dim_in, dim, factor)
        self.att_blocks = nn.ModuleList([AttentionBlock(dim, partition, skip_first_norm=True)])
        self.lstm = ConvLSTM(dim)

    def forward(self, x: Tensor, state: LstmState | None) -> LstmState:
        x = self.downsample_cf2cl(x)
        for block in self.att_blocks:
            x = block(x)
        return self.lstm(x.permute(0, 3, 1, 2), state)


class RVT(nn.Module):
    """RVT-B backbone. ``forward`` runs the steps of a window recurrently."""

    def __init__(self, input_hw: tuple[int, int]) -> None:
        super().__init__()
        # MaxViT partitions: the stage-4 map (stride 32) holds 2 x 2 partitions; every stage uses the same size.
        partition = (input_hw[0] // 64, input_hw[1] // 64)
        dims = [EMBED_DIM * m for m in DIM_MULTIPLIER]
        self.stages = nn.ModuleList(
            Stage(INPUT_CHANNELS if i == 0 else dims[i - 1], dims[i], 4 if i == 0 else 2, partition) for i in range(4))

    def step(self, x: Tensor, states: list[LstmState] | None) -> tuple[dict[int, Tensor], list[LstmState]]:
        """One step ``[B, 20, H, W]`` -> ({stage: features}, new states)."""
        states = states or [None] * len(self.stages)
        features, new_states = {}, []
        for i, stage in enumerate(self.stages):
            x, c = stage(x, states[i])
            features[i + 1] = x
            new_states.append((x, c))
        return features, new_states

    def forward(self, histograms: Tensor) -> list[dict[int, Tensor]]:
        """``[B, steps, 20, H, W]`` -> per step ``{stage: [B, C, H / stride, W / stride]}``."""
        states, outputs = None, []
        for s in range(histograms.shape[1]):
            features, states = self.step(histograms[:, s], states)
            outputs.append(features)
        return outputs

    def load_detection_checkpoint(self, path: str) -> None:
        """Load the backbone of an official RVT detection checkpoint (``mdl.backbone.*``)."""
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        prefix = "mdl.backbone."
        self.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
