#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Author: John E. Stranzl Jr., PhD
# Affiliation(s): University of Nebraska-Lincoln, Blade Vision Systems, LLC
# Contact: jstranzl2@unl.edu, johnstranzl@gmail.com
# Created: Dec 5, 2026
# License: Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0

"""Stand-in for sam2.sam2_image_predictor.SAM2ImagePredictor, used only by the GRIME AI tests.

Keeps the attributes GRIME AI reads (_features, _orig_hw, _is_image_set, _is_batch, _transforms) and encodes images
under no_grad, as the real predictor does, so the image encoder never receives gradients. predict() returns what the
real one returns: masks at the image's size, scores, and low-resolution logits.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .modeling.sam2_base import INPUT


class _Transforms:
    def transform_coords(self, coords, normalize=False, orig_hw=None):
        coords = coords.clone().float()
        if normalize:
            h, w = orig_hw
            coords[..., 0] = coords[..., 0] / w
            coords[..., 1] = coords[..., 1] / h
        return coords * 1024.0


class SAM2ImagePredictor:
    def __init__(self, sam_model):
        self.model = sam_model
        self._transforms = _Transforms()
        self.reset_predictor()
        self.encoded = 0           # images encoded, for the tests

    def reset_predictor(self):
        self._features = None
        self._orig_hw = None
        self._is_image_set = False
        self._is_batch = False

    def _to_tensor(self, image):
        t = torch.as_tensor(np.asarray(image), dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
        device = next(self.model.parameters()).device
        return F.interpolate(t, size=(INPUT, INPUT), mode="bilinear", align_corners=False).to(device)

    @torch.no_grad()
    def set_image(self, image):
        self.reset_predictor()
        embed, high = self.model.image_encoder(self._to_tensor(image))
        self._features = {"image_embed": embed, "high_res_feats": high}
        self._orig_hw = [tuple(np.asarray(image).shape[:2])]
        self._is_image_set = True
        self.encoded += 1

    @torch.no_grad()
    def set_image_batch(self, images):
        self.reset_predictor()
        x = torch.cat([self._to_tensor(im) for im in images])
        embed, high = self.model.image_encoder(x)
        self._features = {"image_embed": embed, "high_res_feats": high}
        self._orig_hw = [tuple(np.asarray(im).shape[:2]) for im in images]
        self._is_image_set = True
        self._is_batch = True
        self.encoded += len(images)

    @torch.no_grad()
    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None, multimask_output=True,
                return_logits=False, normalize_coords=True):
        if not self._is_image_set:
            raise RuntimeError("An image must be set with .set_image(...) before mask prediction.")
        h, w = self._orig_hw[-1]
        device = next(self.model.parameters()).device
        if point_coords is None:
            coords = torch.zeros(1, 1, 2, device=device)
            labels = torch.full((1, 1), -1, dtype=torch.int64, device=device)
        else:
            coords = self._transforms.transform_coords(torch.as_tensor(point_coords, dtype=torch.float32),
                                                       normalize=normalize_coords, orig_hw=(h, w))[None].to(device)
            labels = torch.as_tensor(point_labels, dtype=torch.int64, device=device)[None]
        sparse, dense = self.model.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)
        low, score, _, _ = self.model.sam_mask_decoder(
            image_embeddings=self._features["image_embed"][-1:], image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, multimask_output=multimask_output,
            repeat_image=False, high_res_features=[f[-1:] for f in self._features["high_res_feats"]])
        full = F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False)
        masks = full if return_logits else full > 0
        return masks[0].cpu().numpy(), score[0].cpu().numpy(), low[0].cpu().numpy()
