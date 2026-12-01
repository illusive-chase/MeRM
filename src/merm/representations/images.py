from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torch import Tensor
from torchmetrics.functional.image import structural_similarity_index_measure

from merm.utils import console
from merm.utils.decorator import cache
from merm.utils.tensor_dataclass import Float, Size, TensorDataclass
from merm.utils.video import open_video_renderer

from merm.representations.metrics import BaseMetrics
from merm.representations.functional import resample


@cache(maxsize=None)
def _get_lpips_model(device, *, net_type="vgg"):
    from lpips import LPIPS

    from merm.utils.distributed import iter_ranks
    for _ in iter_ranks(0):
        model = LPIPS(net=net_type)
    return model.to(device)

@dataclass
class NVSMetrics(BaseMetrics):
    psnr: Optional[Tensor] = Float[...]
    ssim: Optional[Tensor] = Float[...]
    lpips: Optional[Tensor] = Float[...]

@dataclass
class RGBImages(TensorDataclass):
    width: int = Size.Dynamic
    height: int = Size.Dynamic
    pixels: Tensor = Float[..., 3, height, width]

    def highlight(
        self,
        x: int,
        y: int,
        *,
        border_width: int = 2,
        box_size: int = 8,
        border_channel: int = 0,
    ) -> RGBImages:
        pixels = self.pixels.clone()
        h_start = max(0, y - box_size // 2)
        h_end = min(self.height, y + box_size // 2 + 1)
        w_start = max(0, x - box_size // 2)
        w_end = min(self.width, x + box_size // 2 + 1)
        for c, v in [(slice(None), 0.0), (border_channel, 1.0)]:
            pixels[..., c, h_start:h_end, w_start:w_start+border_width] = v
            pixels[..., c, h_start:h_end, w_end-border_width:w_end] = v
            pixels[..., c, h_start:h_start+border_width, w_start:w_end] = v
            pixels[..., c, h_end-border_width:h_end, w_start:w_end] = v
        return RGBImages(pixels=pixels)

    @classmethod
    def from_file(cls, filename: Path, *, background: Optional[float] = None) -> RGBImages:
        pil_image = Image.open(filename)
        if background is not None:
            assert pil_image.mode == 'RGBA'
            bg = int(background * 255)
            new_image = Image.new("RGB", (pil_image.width, pil_image.height), (bg, bg, bg))
            new_image.paste(pil_image, (0, 0), pil_image)
            pil_image = new_image

        image = np.array(pil_image, dtype=np.uint8).astype(np.float32) / 255
        return RGBImages(pixels=torch.from_numpy(image).permute(2, 0, 1).contiguous())

    def to_file(self, filename: Path) -> None:
        pil_image = Image.fromarray(self.as_numpy(), 'RGB')
        pil_image.save(filename)

    def as_numpy(self) -> np.ndarray:
        assert self.numel() == 1
        pixels = self.flatten().pixels.squeeze(0)
        return pixels.permute(1, 2, 0).detach().mul(255).byte().cpu().numpy().astype(np.uint8)

    def get_stacked(self) -> RGBImages:
        if self.ndim == 0:
            return self.clone()
        if self.ndim == 1:
            return RGBImages(pixels=rearrange(self.pixels, 'b c h w -> c h (b w)'))
        if self.ndim == 2:
            return RGBImages(pixels=rearrange(self.pixels, 'b v c h w -> c (b h) (v w)'))
        raise ValueError("Not allowed: ndim >= 3.")

    def resize(self, *, width: int, height: int) -> RGBImages:
        return RGBImages(
            pixels=resample(self.pixels, '... c h w -> ... c hh ww', hh=height, ww=width),
        )

    def downsample(self, *, max_size: int, align: Optional[int] = None) -> RGBImages:
        if max(self.width, self.height) <= max_size:
            return self.clone()
        scale = max_size / max(self.width, self.height)
        width = int(self.width * scale)
        height = int(self.height * scale)
        if align is not None:
            width = round(width / align) * align
            height = round(height / align) * align
        return self.resize(width=width, height=height)

    def concat(self, target: RGBImages, *, dim: int = 0) -> RGBImages:
        return RGBImages.cat((self, target), dim=dim)

    def hstack(self, target: RGBImages) -> RGBImages:
        assert self.shape == target.shape
        assert self.height == target.height
        return RGBImages(pixels=torch.cat((self.pixels, target.pixels), dim=-1))

    def vstack(self, target: RGBImages) -> RGBImages:
        assert self.shape == target.shape
        assert self.width == target.width
        return RGBImages(pixels=torch.cat((self.pixels, target.pixels), dim=-2))

    @torch.no_grad()
    def diff_with(self, target: RGBImages) -> RGBImages:
        assert self.shape == target.shape
        l1_diff = (self.pixels - target.pixels).abs() # [..., 3, H, W]
        l1_diff = (l1_diff - l1_diff.min()) / (l1_diff.max() - l1_diff.min()).clamp_min(1e-10) # [..., 3, H, W]
        return RGBImages(pixels=l1_diff)

    @torch.no_grad()
    def eval_with(self, target: RGBImages, *, psnr: bool = True, ssim: bool = True, lpips: bool = True) -> NVSMetrics:
        assert self.pixels.shape == target.pixels.shape
        H, W = self.height, self.width
        a = self.pixels.reshape(-1, 3, H, W)
        b = target.pixels.reshape(-1, 3, H, W)

        psnr_value = None
        if psnr:
            psnr_value = (a - b).square().mean([-3, -2, -1]).log10() * -10

        lpips_value = None
        if lpips:
            _lpips_fn = _get_lpips_model(self.device)
            batch_size = 10  # Process in batches to save memory
            lpips_value = torch.cat([
                _lpips_fn(
                    a[i : i + batch_size],
                    b[i : i + batch_size],
                    normalize=True,
                )
                for i in range(0, a.shape[0], batch_size)
            ], dim=0).squeeze()

        ssim_value = None
        if ssim:
            ssim_value = torch.stack([
                structural_similarity_index_measure(a[i:i+1], b[i:i+1])
                for i in range(a.shape[0])
            ])

        return NVSMetrics(
            psnr=psnr_value,
            ssim=ssim_value,
            lpips=lpips_value,
        )

    def export(self, path: Union[str, Path]) -> None:
        if self.shape != ():
            assert self.numel() == 1
            image = self.pixels.reshape(3, self.height, self.width).clamp(0, 1).permute(1, 2, 0)
        else:
            image = self.pixels.clamp(0, 1).permute(1, 2, 0)
        pil_image = Image.fromarray(image.detach().mul(255).byte().cpu().numpy().astype(np.uint8), 'RGB')
        pil_image.save(path)

    def export_video(
        self,
        path: Union[str, Path],
        *,
        duration: float = 10.0,
        target_mb: float = 8.0,
        progress: Optional[str] = None,
    ) -> None:
        assert self.ndim == 1 and self.shape[0] > 1
        fps = self.shape[0] / duration
        progress_context = console.progress(progress, transient=True, enabled=progress is not None)
        pixels = self.pixels.detach().float().clamp(0, 1).permute(0, 2, 3, 1)
        if isinstance(path, str):
            path = Path(path)
        with open_video_renderer(path, fps=fps, target_mb=target_mb) as writer, progress_context as ptrack:
            for i in ptrack(range(self.shape[0])):
                writer.write(pixels[i])
