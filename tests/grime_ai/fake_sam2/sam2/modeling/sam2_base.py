#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""A very small stand-in for the SAM 2 model, used only by the GRIME AI tests.

It has the parts GRIME AI's SAM2 trainer calls, with the same inputs and outputs: an image encoder (16 x 16 grid of
embeddings plus two high-resolution feature maps), a prompt encoder for points (label -1 = padding), and a mask
decoder that returns low-resolution mask logits and a quality score. Everything is a real torch module, so training
steps, gradients, checkpoints and reloading all run for real on the CPU, in well under a second.
"""
import torch
from torch import nn
import torch.nn.functional as F

GRID = 16          # low-resolution mask size
INPUT = 64         # images are resized to INPUT x INPUT before encoding


class ImageEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(3, dim, 3, padding=1)
        self.hi0 = nn.Conv2d(3, 2, 1)
        self.hi1 = nn.Conv2d(3, 2, 1)

    def forward(self, x):
        f = torch.relu(self.conv(x))
        return F.adaptive_avg_pool2d(f, GRID), [self.hi0(x), F.avg_pool2d(self.hi1(x), 2)]


class PromptEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.point = nn.Linear(2, dim)
        self.label = nn.Embedding(2, dim)
        self.not_a_point = nn.Parameter(torch.zeros(dim))
        self.no_mask = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.register_buffer("pe", torch.linspace(-1, 1, GRID * GRID).view(1, 1, GRID, GRID))

    def forward(self, points, boxes=None, masks=None):
        coords, labels = points
        emb = self.point(coords / 1024.0) + self.label(labels.clamp(min=0))
        emb = torch.where((labels == -1).unsqueeze(-1), self.not_a_point.expand_as(emb), emb)
        dense = self.no_mask.expand(coords.shape[0], -1, GRID, GRID)
        return emb, dense

    def get_dense_pe(self):
        return self.pe


class MaskDecoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mix = nn.Conv2d(dim, 1, 1)
        self.token = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1)

    def forward(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings,
                multimask_output=False, repeat_image=False, high_res_features=None):
        token = self.token(sparse_prompt_embeddings.mean(dim=1))[..., None, None]
        x = image_embeddings + dense_prompt_embeddings + image_pe + token
        low_res = self.mix(x)
        if high_res_features is not None:
            low_res = low_res + F.adaptive_avg_pool2d(high_res_features[0][:, :1], GRID) * 0.0
        score = torch.sigmoid(self.score(x.mean(dim=(2, 3))))
        return low_res, score, None, None


class SAM2Base(nn.Module):
    def __init__(self, embed_dim=8, **unexpected):
        super().__init__()
        if unexpected:
            raise TypeError(f"unexpected model settings: {sorted(unexpected)}")
        self.image_encoder = ImageEncoder(embed_dim)
        self.sam_prompt_encoder = PromptEncoder(embed_dim)
        self.sam_mask_decoder = MaskDecoder(embed_dim)
