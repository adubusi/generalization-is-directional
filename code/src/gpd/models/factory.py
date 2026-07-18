"""Small, auditable neural-operator reference implementations.

F-FNO follows the factorized, axis-wise spectral layer and residual backcast
design of Tran et al. (ICLR 2023).  MgNO follows the learnable multigrid
V-cycle in He et al. (ICLR 2024).  These are compact, dependency-free versions
so every baseline shares the same training and evaluation harness.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


def _conv(dimension: int):
    return nn.Conv1d if dimension == 1 else nn.Conv2d


def _pool(dimension: int):
    return nn.AvgPool1d if dimension == 1 else nn.AvgPool2d


def _interpolate(x, size, dimension: int):
    return F.interpolate(x, size=size, mode="linear" if dimension == 1 else "bilinear",
                         align_corners=False)


class ConvBlock(nn.Module):
    def __init__(self, dimension: int, in_channels: int, out_channels: int):
        super().__init__()
        Conv = _conv(dimension)
        self.net = nn.Sequential(
            Conv(in_channels, out_channels, 3, padding=1), nn.GELU(),
            Conv(out_channels, out_channels, 3, padding=1), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNetND(nn.Module):
    def __init__(self, dimension: int, in_channels: int, width: int = 24,
                 out_channels: int = 1):
        super().__init__()
        self.dimension = dimension
        self.enc1 = ConvBlock(dimension, in_channels, width)
        self.enc2 = ConvBlock(dimension, width, 2 * width)
        self.bottleneck = ConvBlock(dimension, 2 * width, 4 * width)
        self.dec2 = ConvBlock(dimension, 6 * width, 2 * width)
        self.dec1 = ConvBlock(dimension, 3 * width, width)
        self.pool = _pool(dimension)(2)
        self.out = _conv(dimension)(width, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        d2 = self.dec2(torch.cat([_interpolate(b, e2.shape[2:], self.dimension), e2], dim=1))
        d1 = self.dec1(torch.cat([_interpolate(d2, e1.shape[2:], self.dimension), e1], dim=1))
        return self.out(d1)


class SpectralConv1d(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(torch.randn(width, width, modes, dtype=torch.cfloat) / width)

    def forward(self, x):
        x_ft = torch.fft.rfft(x)
        modes = min(self.modes, x_ft.shape[-1])
        out_ft = torch.zeros(x.shape[0], x.shape[1], x_ft.shape[-1],
                             device=x.device, dtype=torch.cfloat)
        out_ft[..., :modes] = torch.einsum(
            "bim,iom->bom", x_ft[..., :modes], self.weight[..., :modes]
        )
        return torch.fft.irfft(out_ft, n=x.shape[-1])


class SpectralConv2d(nn.Module):
    def __init__(self, width: int, modes: int):
        super().__init__()
        shape = (width, width, modes, modes)
        self.modes = modes
        self.weight_pos = nn.Parameter(torch.randn(*shape, dtype=torch.cfloat) / width)
        self.weight_neg = nn.Parameter(torch.randn(*shape, dtype=torch.cfloat) / width)

    def forward(self, x):
        x_ft = torch.fft.rfft2(x)
        mx = min(self.modes, x_ft.shape[-2] // 2)
        my = min(self.modes, x_ft.shape[-1])
        out_ft = torch.zeros_like(x_ft)
        out_ft[:, :, :mx, :my] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :mx, :my], self.weight_pos[:, :, :mx, :my]
        )
        out_ft[:, :, -mx:, :my] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, -mx:, :my], self.weight_neg[:, :, :mx, :my]
        )
        return torch.fft.irfft2(out_ft, s=x.shape[-2:])


class FNOBlock(nn.Module):
    def __init__(self, dimension: int, width: int, modes: int):
        super().__init__()
        self.spectral = SpectralConv1d(width, modes) if dimension == 1 else SpectralConv2d(width, modes)
        self.local = _conv(dimension)(width, width, 1)

    def forward(self, x):
        return F.gelu(self.spectral(x) + self.local(x))


class FNO(nn.Module):
    def __init__(self, dimension: int, in_channels: int, width: int = 24,
                 modes: int = 10, depth: int = 4, out_channels: int = 1):
        super().__init__()
        Conv = _conv(dimension)
        self.lift = Conv(in_channels + dimension, width, 1)
        self.blocks = nn.Sequential(*[FNOBlock(dimension, width, modes) for _ in range(depth)])
        self.project = nn.Sequential(
            Conv(width, 2 * width, 1), nn.GELU(), Conv(2 * width, out_channels, 1)
        )
        self.dimension = dimension

    def _coordinates(self, x):
        if self.dimension == 1:
            grid = torch.linspace(0, 1, x.shape[-1], device=x.device, dtype=x.dtype)
            return grid.view(1, 1, -1).expand(x.shape[0], -1, -1)
        gx = torch.linspace(0, 1, x.shape[-2], device=x.device, dtype=x.dtype)
        gy = torch.linspace(0, 1, x.shape[-1], device=x.device, dtype=x.dtype)
        xx, yy = torch.meshgrid(gx, gy, indexing="ij")
        return torch.stack([xx, yy], dim=0).unsqueeze(0).expand(x.shape[0], -1, -1, -1)

    def forward(self, x):
        x = self.lift(torch.cat([x, self._coordinates(x)], dim=1))
        return self.project(self.blocks(x))


class DeepONet(nn.Module):
    def __init__(self, dimension: int, input_shape: tuple[int, ...], width: int = 64,
                 latent: int = 64, out_channels: int = 1):
        super().__init__()
        self.dimension = dimension
        self.input_shape = input_shape
        self.out_channels = out_channels
        self.branch = nn.Sequential(
            nn.Linear(math.prod(input_shape), width), nn.GELU(),
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, latent * out_channels)
        )
        self.trunk = nn.Sequential(nn.Linear(dimension, width), nn.GELU(),
                                   nn.Linear(width, width), nn.GELU(), nn.Linear(width, latent))
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def _coords(self, spatial_shape, device, dtype):
        axes = [torch.linspace(0, 1, n, device=device, dtype=dtype) for n in spatial_shape]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, self.dimension)

    def forward(self, x, output_shape=None):
        desired_output = tuple(output_shape or x.shape[2:])
        if tuple(x.shape[1:]) != tuple(self.input_shape):
            x = _interpolate(x, self.input_shape[1:], self.dimension)
        branch = self.branch(x.flatten(1)).reshape(x.shape[0], self.out_channels, -1)
        trunk = self.trunk(self._coords(desired_output, x.device, x.dtype))
        y = torch.einsum("bcl,pl->bcp", branch, trunk) + self.bias.view(1, -1, 1)
        return y.reshape(x.shape[0], self.out_channels, *desired_output)


class FactorizedSpectralConv(nn.Module):
    """Axis-wise separable Fourier convolution used by F-FNO."""

    def __init__(self, dimension: int, width: int, modes: int):
        super().__init__()
        self.dimension = dimension
        self.modes = modes
        self.weights = nn.ParameterList([
            nn.Parameter(torch.empty(width, width, modes, dtype=torch.cfloat))
            for _ in range(dimension)
        ])
        for weight in self.weights:
            nn.init.xavier_normal_(torch.view_as_real(weight))

    def _axis_transform(self, x, axis: int, weight):
        spatial_dim = 2 + axis
        n = x.shape[spatial_dim]
        x_ft = torch.fft.rfft(x, dim=spatial_dim, norm="ortho")
        modes = min(self.modes, x_ft.shape[spatial_dim])
        out_ft = torch.zeros(
            x_ft.shape[0], weight.shape[1], *x_ft.shape[2:],
            device=x.device, dtype=x_ft.dtype,
        )
        source = x_ft.narrow(spatial_dim, 0, modes)
        target = torch.einsum("bi...m,iom->bo...m", source.movedim(spatial_dim, -1),
                              weight[..., :modes])
        out_ft.narrow(spatial_dim, 0, modes).copy_(target.movedim(-1, spatial_dim))
        return torch.fft.irfft(out_ft, n=n, dim=spatial_dim, norm="ortho")

    def forward(self, x):
        return sum(self._axis_transform(x, axis, weight)
                   for axis, weight in enumerate(self.weights))


class PointwiseFeedForward(nn.Module):
    def __init__(self, dimension: int, width: int, factor: int = 2):
        super().__init__()
        Conv = _conv(dimension)
        self.net = nn.Sequential(
            Conv(width, factor * width, 1), nn.GELU(), Conv(factor * width, width, 1)
        )

    def forward(self, x):
        return self.net(x)


class FFNOBlock(nn.Module):
    def __init__(self, dimension: int, width: int, modes: int):
        super().__init__()
        self.spectral = FactorizedSpectralConv(dimension, width, modes)
        self.backcast = PointwiseFeedForward(dimension, width)

    def forward(self, x):
        return x + self.backcast(self.spectral(x))


class FFNO(nn.Module):
    def __init__(self, dimension: int, in_channels: int, width: int = 24,
                 modes: int = 10, depth: int = 4, out_channels: int = 1):
        super().__init__()
        Conv = _conv(dimension)
        self.dimension = dimension
        self.lift = Conv(in_channels + dimension, width, 1)
        self.blocks = nn.Sequential(*[
            FFNOBlock(dimension, width, modes) for _ in range(depth)
        ])
        self.project = nn.Sequential(
            Conv(width, 2 * width, 1), nn.GELU(), Conv(2 * width, out_channels, 1)
        )

    def _coordinates(self, x):
        axes = [torch.linspace(0, 1, n, device=x.device, dtype=x.dtype)
                for n in x.shape[2:]]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)
        return grid.unsqueeze(0).expand(x.shape[0], -1, *([-1] * self.dimension))

    def forward(self, x):
        lifted = self.lift(torch.cat([x, self._coordinates(x)], dim=1))
        return self.project(self.blocks(lifted))


class MgIteration(nn.Module):
    """One learnable smoothing step: u <- u + S(f - A(u))."""

    def __init__(self, f_channels: int, u_channels: int, initialize: bool = False):
        super().__init__()
        self.initialize = initialize
        self.smoother = nn.Conv2d(f_channels, u_channels, 3, padding=1, bias=False)
        self.operator = None if initialize else nn.Conv2d(
            u_channels, f_channels, 3, padding=1, bias=False
        )

    def forward(self, value):
        if self.initialize:
            f = value
            return self.smoother(f), f
        u, f = value
        return u + self.smoother(f - self.operator(u)), f


class MgRestriction(nn.Module):
    def __init__(self, f_channels: int, u_channels: int):
        super().__init__()
        self.restrict_f = nn.Conv2d(f_channels, f_channels, 3, stride=2,
                                    padding=1, bias=False)
        self.restrict_u = nn.Conv2d(u_channels, u_channels, 3, stride=2,
                                    padding=1, bias=False)

    def forward(self, value):
        u, f = value
        return self.restrict_u(u), self.restrict_f(f)


class MgConv2d(nn.Module):
    """Compact learnable multigrid V-cycle with zero-boundary convolutions."""

    def __init__(self, f_channels: int, u_channels: int, levels: int = 3,
                 pre_smooth: int = 1, post_smooth: int = 1):
        super().__init__()
        self.levels = levels
        self.pre = nn.ModuleList()
        self.post = nn.ModuleList()
        self.restrict = nn.ModuleList()
        self.prolong = nn.ModuleList()
        for level in range(levels):
            steps = []
            for iteration in range(pre_smooth):
                steps.append(MgIteration(
                    f_channels, u_channels, initialize=(level == 0 and iteration == 0)
                ))
            self.pre.append(nn.Sequential(*steps))
            self.post.append(nn.Sequential(*[
                MgIteration(f_channels, u_channels) for _ in range(post_smooth)
            ]))
            if level < levels - 1:
                self.restrict.append(MgRestriction(f_channels, u_channels))
                self.prolong.append(nn.ConvTranspose2d(
                    u_channels, u_channels, 4, stride=2, padding=1, bias=False
                ))

    def forward(self, f):
        hierarchy = []
        value = f
        for level in range(self.levels):
            value = self.pre[level](value)
            hierarchy.append(value)
            if level < self.levels - 1:
                value = self.restrict[level](value)
        for level in range(self.levels - 2, -1, -1):
            u, rhs = hierarchy[level]
            coarse_u = hierarchy[level + 1][0]
            value = (u + self.prolong[level](coarse_u), rhs)
            value = self.post[level](value)
            hierarchy[level] = value
        return hierarchy[0][0]


class MgNO2d(nn.Module):
    """MgNO-DC: parallel V-cycle and pointwise branches at each layer."""

    def __init__(self, in_channels: int, width: int = 24, depth: int = 4,
                 levels: int = 3, out_channels: int = 1):
        super().__init__()
        channel_pairs = [(in_channels, width)] + [(width, width)] * (depth - 1)
        self.mg_layers = nn.ModuleList([
            MgConv2d(f_channels, u_channels, levels=levels)
            for f_channels, u_channels in channel_pairs
        ])
        self.local_layers = nn.ModuleList([
            nn.Conv2d(f_channels, u_channels, 1)
            for f_channels, u_channels in channel_pairs
        ])
        self.project = nn.Conv2d(width, out_channels, 1, bias=False)

    def forward(self, x):
        for multigrid, local in zip(self.mg_layers, self.local_layers):
            x = F.gelu(multigrid(x) + local(x))
        return self.project(x)


def build_model(name: str, input_shape: tuple[int, ...], width: int = 24,
                modes: int = 10, out_channels: int = 1):
    dimension = len(input_shape) - 1
    if dimension not in {1, 2}:
        raise ValueError("only 1D and 2D fields are supported")
    if name == "unet":
        return UNetND(dimension, input_shape[0], width, out_channels)
    if name == "fno":
        return FNO(dimension, input_shape[0], width, modes, out_channels=out_channels)
    if name == "deeponet":
        return DeepONet(dimension, input_shape, width=max(32, 2 * width),
                        latent=max(32, 2 * width), out_channels=out_channels)
    if name == "ffno":
        return FFNO(dimension, input_shape[0], width, modes, out_channels=out_channels)
    if name == "mgno":
        if dimension != 2:
            raise ValueError("MgNO baseline supports 2D fields only")
        return MgNO2d(input_shape[0], width, out_channels=out_channels)
    raise ValueError(f"unknown model: {name}")
