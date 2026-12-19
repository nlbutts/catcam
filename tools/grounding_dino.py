"""Torchvision-free Grounding DINO preprocessing/postprocessing.

Transformers' GroundingDinoProcessor imports ``torchvision`` (transforms v2),
which doesn't have a working wheel for every torch build (e.g. ROCm/nightly).
The model itself is pure torch, so this module rebuilds the exact Input/
output handling with PIL + torch:

* resize shortest edge to 800, longest edge capped at 1333 (bilinear,
  antialiased — same math as ``torchvision.transforms.v2.functional.resize``)
* rescale to [0,1], normalize with ImageNet mean/std
* pixel_mask = all ones
* tokenize text with the model's tokenizer (e.g. ``"cat."``)
* post-process: sigmoid logits, box cxcywh->xyxy, scale to original pixels,
  decode the matched phrase tokens
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def target_size(w: int, h: int, shortest_edge: int = 800, longest_edge: int = 1333) -> tuple[int, int]:
    """torchvision ``get_resize_output_image_size`` semantics for shortest/longest edge."""
    if w <= 0 or h <= 0:
        raise ValueError("invalid image size")
    short, long = (w, h) if w < h else (h, w)
    scale = shortest_edge / short
    new_long = int(round(long * scale))
    if new_long > longest_edge:
        scale = longest_edge / long
        new_short = int(round(short * scale))
        new_long = longest_edge
    else:
        new_short = shortest_edge
    return (new_short, new_long) if w < h else (new_long, new_short)


def prepare_pixel_values(image: Image.Image, device: torch.device):
    """Return (pixel_values, pixel_mask, (tw, th)) for a PIL RGB image."""
    image = image.convert("RGB")
    w, h = image.size
    tw, th = target_size(w, h)
    arr = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).reshape(h, w, 3)
    x = arr.permute(2, 0, 1).float().div(255.0).unsqueeze(0)  # 1,3,H,W in [0,1]
    x = F.interpolate(x, size=(th, tw), mode="bilinear", align_corners=False, antialias=True)
    mean = torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - mean) / std
    mask = torch.ones((1, th, tw), dtype=torch.long)
    return x.to(device), mask.to(device), (tw, th)


def tokenize(tokenizer, text: str, device: torch.device) -> dict[str, torch.Tensor]:
    enc = tokenizer(text, return_tensors="pt", padding=True, return_token_type_ids=True)
    return {k: v.to(device) for k, v in enc.items()}


def _center_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    """cxcywh -> xyxy (same as transformers.image_transforms.center_to_corners_format)."""
    out = boxes.clone()
    cx, cy, w, h = boxes.unbind(-1)
    out[..., 0] = cx - w / 2
    out[..., 1] = cy - h / 2
    out[..., 2] = cx + w / 2
    out[..., 3] = cy + h / 2
    return out


def _phrases_from_posmap(posmaps: torch.Tensor, input_ids: torch.Tensor) -> list[list[int]]:
    posmaps = posmaps.clone()
    posmaps[:, 0:1] = False
    posmaps[:, posmaps.shape[-1] - 1 :] = False
    token_ids = []
    for posmap in posmaps:
        nz = posmap.nonzero(as_tuple=True)[0].tolist()
        token_ids.append([int(input_ids[i]) for i in nz])
    return token_ids


def postprocess(
    outputs,
    input_ids: torch.Tensor,
    tokenizer,
    threshold: float,
    text_threshold: float,
    target_sizes: list[tuple[int, int]],
):
    """Return list of dicts with scores, boxes (original pixel xyxy), labels, text_labels."""
    logits = outputs.logits.float()
    boxes = outputs.pred_boxes.float()
    probs = torch.sigmoid(logits)
    scores = probs.max(dim=-1).values
    boxes = _center_to_corners(boxes)
    if target_sizes is not None:
        img_h = torch.tensor([t[0] for t in target_sizes], dtype=boxes.dtype)
        img_w = torch.tensor([t[1] for t in target_sizes], dtype=boxes.dtype)
        scale = torch.stack([img_w, img_h, img_w, img_h], dim=1).to(boxes.device)
        boxes = boxes * scale[:, None, :]
    results = []
    for idx, (s, b, p) in enumerate(zip(scores, boxes, probs)):
        keep = s > threshold
        s = s[keep]
        b = b[keep]
        p = p[keep]
        label_ids = _phrases_from_posmap(p > text_threshold, input_ids[idx].cpu())
        texts = tokenizer.batch_decode(label_ids)
        results.append({
            "scores": s.cpu(),
            "boxes": b.cpu(),
            "labels": texts,
            "text_labels": texts,
        })
    return results
