"""
Pixel-Level Neural FACS Action Unit Detector (OpenGraphAU / ME-GraphAU, 41 AUs)
& CVPR 2024 3D Facial Expression Encoder (SMIRK, 50-dim FLAME expression space).

Both architectures are 100% pure PyTorch and run natively on:
  - NVIDIA CUDA (Google Colab A100 / H100 / L4) -> OpenGraphAU Swin-Base + SMIRK 3D
  - Apple Silicon MPS (Mac M1/M2/M3/M4) -> OpenGraphAU Swin-Tiny Stage 2 (41-AU) + optional SMIRK
  - CPU fallback

References:
  - OpenGraphAU / ME-GraphAU (IJCAI 2022, hybrid 2M-image FACS dataset incl. BP4D, DISFA,
    RAF-AU, Aff-Wild2, CK+, CASME II): 27 main AUs + 14 asymmetric Left/Right AUs.
  - SMIRK (CVPR 2024): 3D Facial Expressions through Analysis-by-Neural-Synthesis
    (identity- & pose-disentangled 50-dim FLAME expression + eyelid + jaw encoder).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.core.model_manager import download_gdrive_model, get_model_path

logger = logging.getLogger("affectlens.neural_au")

# Exact 41-AU output order of lingjivoo/OpenGraphAU hybrid checkpoints:
# 27 main Action Units + 14 asymmetric Left/Right Action Units.
OPENGRAPHAU_41_NAMES: tuple[str, ...] = (
    "AU1", "AU2", "AU4", "AU5", "AU6", "AU7", "AU9", "AU10", "AU11",
    "AU12", "AU13", "AU14", "AU15", "AU16", "AU17", "AU18", "AU19", "AU20",
    "AU22", "AU23", "AU24", "AU25", "AU26", "AU27", "AU32", "AU38", "AU39",
    "AUL1", "AUR1", "AUL2", "AUR2", "AUL4", "AUR4", "AUL6", "AUR6",
    "AUL10", "AUR10", "AUL12", "AUR12", "AUL14", "AUR14",
)

OPENGRAPHAU_ARCH_FILES: dict[str, str] = {
    "swin_tiny_stage2": "opengraphau_swin_tiny_stage2.pth",
    "resnet50_stage2": "opengraphau_resnet50_stage2.pth",
    "swin_base_stage1": "opengraphau_swin_base_stage1.pth",
}


def pick_torch_device(prefer_mps: bool = True) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# OpenGraphAU Backbones & Graph Heads (exact parameter names matching checkpoints)
# ---------------------------------------------------------------------------

def _to_2tuple(x):
    return (x, x) if isinstance(x, int) else tuple(x)


def _trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 0.02) -> torch.Tensor:
    with torch.no_grad():
        return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=-2.0, b=2.0)


class _DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * rand.floor()


class _SwinMlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)


def _window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class _WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: tuple[int, int], num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )
        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))
        coords_flat = torch.flatten(coords, 1)
        rel = (coords_flat[:, :, None] - coords_flat[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += window_size[0] - 1
        rel[:, :, 1] += window_size[1] - 1
        rel[:, :, 0] *= 2 * window_size[1] - 1
        self.register_buffer("relative_position_index", rel.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)
        _trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)

        rel_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        ).permute(2, 0, 1).contiguous()
        attn = attn + rel_bias.unsqueeze(0)

        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = self.softmax(attn.view(-1, self.num_heads, n, n))
        else:
            attn = self.softmax(attn)

        x = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(b_, n, c)
        return self.proj_drop(self.proj(x))


class _SwinBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        input_resolution: tuple[int, int],
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        self.norm1 = nn.LayerNorm(dim)
        self.attn = _WindowAttention(dim, _to_2tuple(self.window_size), num_heads=num_heads)
        self.drop_path = _DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _SwinMlp(dim, int(dim * 4.0), dim)

        if self.shift_size > 0:
            h, w = self.input_resolution
            img_mask = torch.zeros((1, h, w, 1))
            h_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for hs in h_slices:
                for ws in w_slices:
                    img_mask[:, hs, ws, :] = cnt
                    cnt += 1
            mw = _window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
            attn_mask = (mw.unsqueeze(1) - mw.unsqueeze(2))
            attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)
        else:
            attn_mask = None
        self.register_buffer("attn_mask", attn_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = self.input_resolution
        b, l, c = x.shape
        shortcut = x
        x = self.norm1(x).view(b, h, w, c)
        shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)) if self.shift_size > 0 else x
        xw = _window_partition(shifted, self.window_size).view(-1, self.window_size * self.window_size, c)
        aw = self.attn(xw, mask=self.attn_mask).view(-1, self.window_size, self.window_size, c)
        shifted = _window_reverse(aw, self.window_size, h, w)
        x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2)) if self.shift_size > 0 else shifted
        x = shortcut + self.drop_path(x.view(b, h * w, c))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class _PatchMerging(nn.Module):
    def __init__(self, input_resolution: tuple[int, int], dim: int) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = self.input_resolution
        b, _, c = x.shape
        x = x.view(b, h, w, c)
        x = torch.cat([x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]], -1)
        return self.reduction(self.norm(x.view(b, -1, 4 * c)))


class _BasicLayer(nn.Module):
    def __init__(self, dim: int, input_resolution: tuple[int, int], depth: int, num_heads: int, downsample: bool) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            _SwinBlock(dim, input_resolution, num_heads, window_size=7, shift_size=0 if i % 2 == 0 else 3)
            for i in range(depth)
        ])
        self.downsample = _PatchMerging(input_resolution, dim) if downsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class _PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 224, patch_size: int = 4, embed_dim: int = 96) -> None:
        super().__init__()
        self.patches_resolution = (img_size // patch_size, img_size // patch_size)
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class _SwinBackbone(nn.Module):
    def __init__(self, embed_dim: int, depths: list[int], num_heads: list[int]) -> None:
        super().__init__()
        self.num_layers = len(depths)
        self.num_features = int(embed_dim * (2 ** (self.num_layers - 1)))
        self.patch_embed = _PatchEmbed(224, 4, embed_dim)
        pr = self.patch_embed.patches_resolution
        self.pos_drop = nn.Dropout(0.0)
        self.layers = nn.ModuleList([
            _BasicLayer(
                dim=int(embed_dim * (2 ** i)),
                input_resolution=(pr[0] // (2 ** i), pr[1] // (2 ** i)),
                depth=depths[i],
                num_heads=num_heads[i],
                downsample=(i < self.num_layers - 1),
            )
            for i in range(self.num_layers)
        ])
        self.norm = nn.LayerNorm(self.num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_drop(self.patch_embed(x))
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + residual)


class _ResNet50Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.num_features = 2048

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * 4:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * 4, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * 4),
            )
        layers = [_Bottleneck(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * 4
        for _ in range(1, blocks):
            layers.append(_Bottleneck(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        b, c, _, _ = x.shape
        return x.view(b, c, -1).permute(0, 2, 1)


class _LinearBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(self.drop(x)).permute(0, 2, 1)
        return self.relu(self.bn(x)).permute(0, 2, 1)


# --- Stage 1 (ANFL) Graph Head ---

def _normalize_digraph(adj: torch.Tensor) -> torch.Tensor:
    b, n, _ = adj.shape
    deg = adj.detach().sum(dim=-1).clamp(min=1e-6)
    inv_sqrt = deg.pow(-0.5)
    eye = torch.eye(n, device=adj.device, dtype=adj.dtype).view(1, n, n) * inv_sqrt.view(b, n, 1)
    return torch.bmm(torch.bmm(eye, adj), eye)


class _Stage1GNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, neighbor_num: int = 4) -> None:
        super().__init__()
        self.neighbor_num = neighbor_num
        self.relu = nn.ReLU()
        self.U = nn.Linear(in_channels, in_channels)
        self.V = nn.Linear(in_channels, in_channels)
        self.bnv = nn.BatchNorm1d(num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        si = x.detach()
        sim = torch.einsum("bij,bjk->bik", si, si.transpose(1, 2))
        thresh = sim.topk(k=self.neighbor_num, dim=-1, largest=True)[0][:, :, -1].view(b, n, 1)
        adj = (sim >= thresh).to(x.dtype)
        a_norm = _normalize_digraph(adj)
        agg = torch.einsum("bij,bjk->bik", a_norm, self.V(x))
        return self.relu(x + self.bnv(agg + self.U(x)))


class _Stage1Head(nn.Module):
    def __init__(self, in_channels: int, num_main: int = 27, num_sub: int = 14) -> None:
        super().__init__()
        self.main_class_linears = nn.ModuleList([_LinearBlock(in_channels, in_channels) for _ in range(num_main)])
        self.gnn = _Stage1GNN(in_channels, num_main, neighbor_num=4)
        self.main_sc = nn.Parameter(torch.zeros(num_main, in_channels))
        self.sub_sc = nn.Parameter(torch.zeros(num_sub, in_channels))
        self.sub_list = [0, 1, 2, 4, 7, 8, 11]
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_u = torch.cat([layer(x).unsqueeze(1) for layer in self.main_class_linears], dim=1)
        f_v = self.gnn(f_u.mean(dim=-2))
        b, n, c = f_v.shape
        main_sc = F.normalize(self.relu(self.main_sc), p=2, dim=-1)
        main_cl = (F.normalize(f_v, p=2, dim=-1) * main_sc.view(1, n, c)).sum(dim=-1)
        sub_cl = []
        for i, idx in enumerate(self.sub_list):
            main_au = F.normalize(f_v[:, idx], p=2, dim=-1)
            sc_l = F.normalize(self.relu(self.sub_sc[2 * i]), p=2, dim=-1)
            sc_r = F.normalize(self.relu(self.sub_sc[2 * i + 1]), p=2, dim=-1)
            sub_cl.append((main_au * sc_l.view(1, c)).sum(dim=-1, keepdim=True))
            sub_cl.append((main_au * sc_r.view(1, c)).sum(dim=-1, keepdim=True))
        return torch.cat([main_cl, torch.cat(sub_cl, dim=-1)], dim=-1)


# --- Stage 2 (MEFL) Gated Graph Edge Head ---

class _CrossAttn(nn.Module):
    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.linear_q = nn.Linear(in_channels, in_channels // 2)
        self.linear_k = nn.Linear(in_channels, in_channels // 2)
        self.linear_v = nn.Linear(in_channels, in_channels)
        self.scale = (in_channels // 2) ** -0.5
        self.attend = nn.Softmax(dim=-1)

    def forward(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        q = self.linear_q(y)
        k = self.linear_k(x)
        v = self.linear_v(x)
        return torch.matmul(self.attend(torch.matmul(q, k.transpose(-2, -1)) * self.scale), v)


class _GEM(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.FAM = _CrossAttn(in_channels)
        self.ARM = _CrossAttn(in_channels)
        self.edge_proj = nn.Linear(in_channels, in_channels)
        self.bn = nn.BatchNorm2d(num_classes * num_classes)

    def forward(self, class_feature: torch.Tensor, global_feature: torch.Tensor) -> torch.Tensor:
        b, n, d, c = class_feature.shape
        gf = global_feature.repeat(1, n, 1).view(b, n, d, c)
        feat = self.FAM(class_feature, gf)
        feat_end = feat.repeat(1, 1, n, 1).view(b, -1, d, c)
        feat_start = feat.repeat(1, n, 1, 1).view(b, -1, d, c)
        return self.bn(self.edge_proj(self.ARM(feat_start, feat_end)))


class _Stage2GNNLayer(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.U = nn.Linear(in_channels, in_channels, bias=False)
        self.V = nn.Linear(in_channels, in_channels, bias=False)
        self.A = nn.Linear(in_channels, in_channels, bias=False)
        self.B = nn.Linear(in_channels, in_channels, bias=False)
        self.E = nn.Linear(in_channels, in_channels, bias=False)
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(2)
        self.bnv = nn.BatchNorm1d(num_classes)
        self.bne = nn.BatchNorm1d(num_classes * num_classes)
        self.act = nn.ReLU()

    def forward(
        self,
        x: torch.Tensor,
        edge: torch.Tensor,
        start: torch.Tensor,
        end: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res = x
        vix = self.A(x)
        vjx = self.B(x)
        edge = edge + self.act(
            self.bne(torch.einsum("ev,bvc->bec", end, vix) + torch.einsum("ev,bvc->bec", start, vjx) + self.E(edge))
        )
        e = self.sigmoid(edge)
        b, _, c = e.shape
        e = self.softmax(e.view(b, self.num_classes, self.num_classes, c)).view(b, -1, c)
        ujx = torch.einsum("ev,bvc->bec", start, self.V(x))
        x = self.U(x) + torch.einsum("ve,bec->bvc", end.t(), e * ujx) / self.num_classes
        return res + self.act(self.bnv(x)), edge


class _Stage2GNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, layer_num: int = 2) -> None:
        super().__init__()
        end = torch.zeros((num_classes * num_classes, num_classes))
        for i in range(num_classes):
            end[i * num_classes : (i + 1) * num_classes, i] = 1.0
        start = torch.eye(num_classes).repeat(num_classes, 1)
        self.register_buffer("start", start, persistent=False)
        self.register_buffer("end", end, persistent=False)
        self.graph_layers = nn.ModuleList([_Stage2GNNLayer(in_channels, num_classes) for _ in range(layer_num)])

    def forward(self, x: torch.Tensor, edge: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.start.to(device=x.device, dtype=x.dtype)
        end = self.end.to(device=x.device, dtype=x.dtype)
        for layer in self.graph_layers:
            x, edge = layer(x, edge, start, end)
        return x, edge


class _Stage2Head(nn.Module):
    def __init__(self, in_channels: int, num_main: int = 27, num_sub: int = 14) -> None:
        super().__init__()
        self.main_class_linears = nn.ModuleList([_LinearBlock(in_channels, in_channels) for _ in range(num_main)])
        self.edge_extractor = _GEM(in_channels, num_main)
        self.gnn = _Stage2GNN(in_channels, num_main, layer_num=2)
        self.main_sc = nn.Parameter(torch.zeros(num_main, in_channels))
        self.sub_sc = nn.Parameter(torch.zeros(num_sub, in_channels))
        self.sub_list = [0, 1, 2, 4, 7, 8, 11]
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_u = torch.cat([layer(x).unsqueeze(1) for layer in self.main_class_linears], dim=1)
        f_v = f_u.mean(dim=-2)
        f_e = self.edge_extractor(f_u, x).mean(dim=-2)
        f_v, _ = self.gnn(f_v, f_e)
        b, n, c = f_v.shape
        main_sc = F.normalize(self.relu(self.main_sc), p=2, dim=-1)
        main_cl = (F.normalize(f_v, p=2, dim=-1) * main_sc.view(1, n, c)).sum(dim=-1)
        sub_cl = []
        for i, idx in enumerate(self.sub_list):
            main_au = F.normalize(f_v[:, idx], p=2, dim=-1)
            sc_l = F.normalize(self.relu(self.sub_sc[2 * i]), p=2, dim=-1)
            sc_r = F.normalize(self.relu(self.sub_sc[2 * i + 1]), p=2, dim=-1)
            sub_cl.append((main_au * sc_l.view(1, c)).sum(dim=-1, keepdim=True))
            sub_cl.append((main_au * sc_r.view(1, c)).sum(dim=-1, keepdim=True))
        return torch.cat([main_cl, torch.cat(sub_cl, dim=-1)], dim=-1)


class _OpenGraphAUNet(nn.Module):
    def __init__(self, arch: str) -> None:
        super().__init__()
        if arch == "swin_tiny_stage2":
            self.backbone = _SwinBackbone(embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24])
            in_ch, out_ch = self.backbone.num_features, self.backbone.num_features // 2
            self.global_linear = _LinearBlock(in_ch, out_ch)
            self.head = _Stage2Head(out_ch, 27, 14)
        elif arch == "resnet50_stage2":
            self.backbone = _ResNet50Backbone()
            in_ch, out_ch = 2048, 512
            self.global_linear = _LinearBlock(in_ch, out_ch)
            self.head = _Stage2Head(out_ch, 27, 14)
        elif arch == "swin_base_stage1":
            self.backbone = _SwinBackbone(embed_dim=128, depths=[2, 2, 18, 2], num_heads=[4, 8, 16, 32])
            in_ch, out_ch = self.backbone.num_features, self.backbone.num_features // 2
            self.global_linear = _LinearBlock(in_ch, out_ch)
            self.head = _Stage1Head(out_ch, 27, 14)
        else:
            raise ValueError(f"Unsupported OpenGraphAU arch: {arch}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.global_linear(self.backbone(x)))


class OpenGraphAUDetector:
    """
    Production wrapper around OpenGraphAU (41 FACS AUs: 27 main + 14 Left/Right asymmetric).
    Supports batched GPU/MPS/CPU inference on BGR face crops.
    """

    _IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    _IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    def __init__(
        self,
        arch: str = "swin_tiny_stage2",
        device: Optional[torch.device] = None,
        auto_download: bool = True,
        checkpoint_path: Optional[Path] = None,
    ) -> None:
        self.arch = arch
        self.device = device or pick_torch_device(prefer_mps=True)
        fname = OPENGRAPHAU_ARCH_FILES.get(arch)
        if not fname:
            raise ValueError(f"Unknown OpenGraphAU arch: {arch}")

        ckpt_path = checkpoint_path or get_model_path(fname)
        if not ckpt_path.exists() or ckpt_path.stat().st_size < 500_000:
            if not auto_download:
                raise FileNotFoundError(f"OpenGraphAU checkpoint not found: {ckpt_path}")
            ckpt_path = download_gdrive_model(fname)

        self.model = _OpenGraphAUNet(arch)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        raw_sd = ckpt.get("state_dict") if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        # Only ignore backbone's unused ImageNet classification head (backbone.head / backbone.fc)
        cleaned_sd = {}
        for k, v in raw_sd.items():
            nk = k[7:] if k.startswith("module.") else k
            if nk in ("backbone.head.weight", "backbone.head.bias", "backbone.fc.weight", "backbone.fc.bias"):
                continue
            cleaned_sd[nk] = v
        missing, unexpected = self.model.load_state_dict(cleaned_sd, strict=False)
        # Filter expected non-persistent buffers if any
        real_missing = [m for m in missing if not m.endswith(".start") and not m.endswith(".end")]
        if real_missing:
            logger.warning("OpenGraphAU (%s) missing keys: %s", arch, real_missing[:8])
        if unexpected:
            logger.debug("OpenGraphAU (%s) ignored unexpected keys: %s", arch, unexpected[:8])

        self.model.eval().to(self.device)
        logger.info("Loaded OpenGraphAU (%s, 41 FACS AUs) on %s", arch, self.device)

    @classmethod
    def _preprocess_bgr(cls, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        # Match OpenGraphAU image_eval: Resize(256) -> CenterCrop(224)
        h, w = rgb.shape[:2]
        if h <= 0 or w <= 0:
            return np.zeros((3, 224, 224), dtype=np.float32)
        if h < w:
            new_h, new_w = 256, max(256, int(round(w * 256.0 / h)))
        else:
            new_w, new_h = 256, max(256, int(round(h * 256.0 / w)))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        y0 = max(0, (new_h - 224) // 2)
        x0 = max(0, (new_w - 224) // 2)
        patch = resized[y0 : y0 + 224, x0 : x0 + 224]
        if patch.shape[0] != 224 or patch.shape[1] != 224:
            patch = cv2.resize(patch, (224, 224), interpolation=cv2.INTER_LINEAR)
        arr = patch.astype(np.float32).transpose(2, 0, 1) / 255.0
        return (arr - cls._IMAGENET_MEAN) / cls._IMAGENET_STD

    def predict_batch(self, crops_bgr: list[np.ndarray], batch_size: int = 16) -> list[dict[str, float]]:
        if not crops_bgr:
            return []
        results: list[dict[str, float]] = []
        with torch.inference_mode():
            for i in range(0, len(crops_bgr), batch_size):
                chunk = crops_bgr[i : i + batch_size]
                batch_np = np.stack([self._preprocess_bgr(c) for c in chunk], axis=0)
                tensor = torch.from_numpy(batch_np).to(self.device)
                probs = self.model(tensor).detach().float().cpu().numpy()
                probs = np.clip(probs, 0.0, 1.0)
                for row in probs:
                    results.append({
                        name: round(float(row[idx]), 4)
                        for idx, name in enumerate(OPENGRAPHAU_41_NAMES)
                    })
        return results

    def predict_crop(self, crop_bgr: np.ndarray) -> dict[str, float]:
        out = self.predict_batch([crop_bgr], batch_size=1)
        return out[0] if out else {}


# ---------------------------------------------------------------------------
# SMIRK (CVPR 2024) 3D Facial Expression Encoder (50-dim FLAME expression + eyelid + jaw)
# ---------------------------------------------------------------------------

class _SmirkPoseEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model("tf_mobilenetv3_small_minimal_100", pretrained=False, features_only=True)
        dim = self.encoder.feature_info[-1]["num_chs"]
        self.pose_cam_layers = nn.Sequential(nn.Linear(dim, 6))

    def forward(self, img: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = F.adaptive_avg_pool2d(self.encoder(img)[-1], (1, 1)).flatten(1)
        pc = self.pose_cam_layers(feat)
        return {"pose_params": pc[..., :3], "cam": pc[..., 3:]}


class _SmirkShapeEncoder(nn.Module):
    def __init__(self, n_shape: int = 300) -> None:
        super().__init__()
        import timm

        self.encoder = timm.create_model("tf_mobilenetv3_large_minimal_100", pretrained=False, features_only=True)
        dim = self.encoder.feature_info[-1]["num_chs"]
        self.shape_layers = nn.Sequential(nn.Linear(dim, n_shape))

    def forward(self, img: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = F.adaptive_avg_pool2d(self.encoder(img)[-1], (1, 1)).flatten(1)
        return {"shape_params": self.shape_layers(feat)}


class _SmirkExpressionEncoder(nn.Module):
    def __init__(self, n_exp: int = 50) -> None:
        super().__init__()
        import timm

        self.n_exp = n_exp
        self.encoder = timm.create_model("tf_mobilenetv3_large_minimal_100", pretrained=False, features_only=True)
        dim = self.encoder.feature_info[-1]["num_chs"]
        self.expression_layers = nn.Sequential(nn.Linear(dim, n_exp + 2 + 3))

    def forward(self, img: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = F.adaptive_avg_pool2d(self.encoder(img)[-1], (1, 1)).flatten(1)
        params = self.expression_layers(feat)
        return {
            "expression_params": params[..., : self.n_exp],
            "eyelid_params": torch.clamp(params[..., self.n_exp : self.n_exp + 2], 0.0, 1.0),
            "jaw_params": torch.cat(
                [
                    F.relu(params[..., self.n_exp + 2].unsqueeze(-1)),
                    torch.clamp(params[..., self.n_exp + 3 : self.n_exp + 5], -0.2, 0.2),
                ],
                dim=-1,
            ),
        }


class _SmirkEncoderNet(nn.Module):
    def __init__(self, n_exp: int = 50, n_shape: int = 300) -> None:
        super().__init__()
        self.pose_encoder = _SmirkPoseEncoder()
        self.shape_encoder = _SmirkShapeEncoder(n_shape=n_shape)
        self.expression_encoder = _SmirkExpressionEncoder(n_exp=n_exp)

    def forward_expression(self, img: torch.Tensor) -> dict[str, torch.Tensor]:
        # Only pose + expression encoders are needed for expression telemetry (skips 300-dim shape overhead!)
        out = {}
        out.update(self.expression_encoder(img))
        return out


@dataclass
class Smirk3DPrediction:
    expression_50d: list[float]  # 50-dim identity-disentangled FLAME 3D expression vector
    exp_intensity: float         # L2 norm of 50-dim expression vector (normalized 0..1)
    eyelid_left: float
    eyelid_right: float
    eyelid_asymmetry: float
    jaw_open: float
    jaw_lateral: float


class Smirk3DExpressionDetector:
    """
    CVPR 2024 SMIRK 3D Facial Expression Encoder wrapper.
    Extracts identity- & pose-disentangled 50-dim FLAME expression parameters, eyelid tension,
    and 3D jaw kinematics directly from BGR face crops without requiring gated FLAME mesh files.
    """

    def __init__(
        self,
        device: Optional[torch.device] = None,
        auto_download: bool = True,
        checkpoint_path: Optional[Path] = None,
    ) -> None:
        self.device = device or pick_torch_device(prefer_mps=True)
        ckpt_path = checkpoint_path or get_model_path("smirk_em1.pt")
        if not ckpt_path.exists() or ckpt_path.stat().st_size < 500_000:
            if not auto_download:
                raise FileNotFoundError(f"SMIRK checkpoint not found: {ckpt_path}")
            ckpt_path = download_gdrive_model("smirk_em1.pt")

        self.model = _SmirkEncoderNet()
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        enc_sd = {
            k.replace("smirk_encoder.", "", 1): v
            for k, v in ckpt.items()
            if k.startswith("smirk_encoder.")
        }
        if not enc_sd:
            enc_sd = ckpt
        missing, unexpected = self.model.load_state_dict(enc_sd, strict=False)
        if missing:
            logger.warning("SMIRK encoder missing keys: %s", missing[:6])
        if unexpected:
            logger.debug("SMIRK encoder ignored keys: %s", unexpected[:6])

        self.model.eval().to(self.device)
        logger.info("Loaded SMIRK CVPR 2024 3D Expression Encoder on %s", self.device)

    @staticmethod
    def _preprocess_bgr(crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        return resized.astype(np.float32).transpose(2, 0, 1) / 255.0

    def predict_batch(self, crops_bgr: list[np.ndarray], batch_size: int = 24) -> list[Smirk3DPrediction]:
        if not crops_bgr:
            return []
        out_list: list[Smirk3DPrediction] = []
        with torch.inference_mode():
            for i in range(0, len(crops_bgr), batch_size):
                chunk = crops_bgr[i : i + batch_size]
                batch_np = np.stack([self._preprocess_bgr(c) for c in chunk], axis=0)
                tensor = torch.from_numpy(batch_np).to(self.device)
                preds = self.model.forward_expression(tensor)
                exp_np = preds["expression_params"].detach().float().cpu().numpy()
                eye_np = preds["eyelid_params"].detach().float().cpu().numpy()
                jaw_np = preds["jaw_params"].detach().float().cpu().numpy()
                for e_vec, ey, jw in zip(exp_np, eye_np, jaw_np):
                    norm = float(np.linalg.norm(e_vec))
                    # Smoothly map 50-dim FLAME expression L2 norm into [0, 1) without hard saturation
                    exp_int = float(math.tanh(norm / 18.0))
                    el, er = float(ey[0]), float(ey[1])
                    out_list.append(
                        Smirk3DPrediction(
                            expression_50d=[round(float(v), 4) for v in e_vec],
                            exp_intensity=round(exp_int, 4),
                            eyelid_left=round(el, 4),
                            eyelid_right=round(er, 4),
                            eyelid_asymmetry=round(abs(el - er), 4),
                            jaw_open=round(float(jw[0]), 4),
                            jaw_lateral=round(float(math.hypot(float(jw[1]), float(jw[2]))), 4),
                        )
                    )
        return out_list

    def predict_crop(self, crop_bgr: np.ndarray) -> Optional[Smirk3DPrediction]:
        res = self.predict_batch([crop_bgr], batch_size=1)
        return res[0] if res else None


# ---------------------------------------------------------------------------
# Calibration: Fuse Pixel-Level 41-AU Neural Predictions into Canonical AUs
# ---------------------------------------------------------------------------

# Weight given to pixel-level OpenGraphAU over MediaPipe geometric blendshape proxy
# (Higher weights for skin-texture / subtle tension muscles: AU6, AU4, AU9, AU14, AU23_24!)
_NEURAL_AU_WEIGHTS: dict[str, float] = {
    "AU1": 0.65,
    "AU2": 0.65,
    "AU4": 0.78,
    "AU5": 0.55,
    "AU6": 0.85,  # Cheek raiser / Duchenne crow's feet: pixel texture >> geometry!
    "AU7": 0.72,
    "AU9": 0.82,  # Nose wrinkler (micro-disgust)
    "AU10": 0.75,
    "AU12": 0.72,
    "AU14": 0.80,  # Dimpler / unilateral contempt
    "AU15": 0.75,
    "AU17": 0.75,
    "AU20": 0.72,
    "AU23_24": 0.82,  # Lip tightener / pressor (suppression!)
}


def calibrate_aus_with_neural(
    mp_aus: dict[str, float],
    neural_aus: dict[str, float],
    mp_asymmetry: float,
) -> tuple[dict[str, float], float, dict[str, float]]:
    """
    Fuse pixel-level OpenGraphAU 41-AU probabilities with MediaPipe geometric AUs.
    Returns (calibrated_canonical_aus, calibrated_asymmetry, rich_extra_aus).
    """
    if not neural_aus:
        return dict(mp_aus), mp_asymmetry, {}

    calibrated = dict(mp_aus)
    for au_key, w in _NEURAL_AU_WEIGHTS.items():
        mp_val = float(mp_aus.get(au_key, 0.0))
        if au_key == "AU23_24":
            n_val = max(float(neural_aus.get("AU23", 0.0)), float(neural_aus.get("AU24", 0.0)))
        else:
            n_val = float(neural_aus.get(au_key, mp_val))
        calibrated[au_key] = round(float(np.clip(w * n_val + (1.0 - w) * mp_val, 0.0, 1.0)), 4)

    # Pixel-level Left/Right muscle asymmetry (huge signal for contempt/smirk/repression!)
    asym_pairs = [
        ("AUL14", "AUR14", 1.15),
        ("AUL12", "AUR12", 1.05),
        ("AUL6", "AUR6", 0.90),
        ("AUL10", "AUR10", 0.95),
        ("AUL4", "AUR4", 0.80),
    ]
    neural_asym = 0.0
    for lk, rk, mult in asym_pairs:
        if lk in neural_aus and rk in neural_aus:
            neural_asym = max(neural_asym, abs(neural_aus[lk] - neural_aus[rk]) * mult)
    calibrated_asym = round(float(np.clip(max(mp_asymmetry * 0.65, neural_asym), 0.0, 1.0)), 4)

    extra = {
        k: neural_aus[k]
        for k in (
            "AU11", "AU16", "AU18", "AU22", "AU23", "AU24", "AU25", "AU26", "AU32", "AU38", "AU39",
            "AUL4", "AUR4", "AUL6", "AUR6", "AUL10", "AUR10", "AUL12", "AUR12", "AUL14", "AUR14",
        )
        if k in neural_aus
    }
    return calibrated, calibrated_asym, extra
