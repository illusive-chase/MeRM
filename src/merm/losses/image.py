from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import scipy.io
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchmetrics.functional.image import structural_similarity_index_measure
from torchvision.models import vgg19

from merm.representations import RGBImages
from merm.representations.images import _get_lpips_model
from merm.utils.distributed import iter_ranks
from merm.utils.decorator import cache
from merm.utils.download import download_model_weights


# the perception loss code is modified from https://github.com/zhengqili/Crowdsampling-the-Plenoptic-Function/blob/f5216f312cf82d77f8d20454b5eeb3930324630a/models/networks.py#L1478
# and some parts are based on https://github.com/arthurhero/Long-LRM/blob/main/model/loss.py
class _PerceptualLoss(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        self.vgg = self._build_vgg()
        self._load_weights()
        self._setup_feature_blocks()

    def _build_vgg(self):
        """Create VGG model with average pooling instead of max pooling."""
        model = vgg19()
        # Replace max pooling with average pooling
        for i, layer in enumerate(model.features):
            if isinstance(layer, nn.MaxPool2d):
                model.features[i] = nn.AvgPool2d(kernel_size=2, stride=2)

        return model.to(self.device).eval()

    def _load_weights(self):
        """Load pre-trained VGG weights. """

        url = 'https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat'
        for _ in iter_ranks(force_first=0):
            weight_file = str(download_model_weights(url))

        # Load MatConvNet weights
        vgg_data = scipy.io.loadmat(weight_file)
        vgg_layers = vgg_data["layers"][0]

        # Layer indices and filter sizes
        layer_indices = [0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34]
        filter_sizes = [64, 64, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512, 512, 512, 512, 512]

        # Transfer weights to PyTorch model
        with torch.no_grad():
            for i, layer_idx in enumerate(layer_indices):
                # Set weights
                weights = torch.from_numpy(vgg_layers[layer_idx][0][0][2][0][0]).permute(3, 2, 0, 1)
                self.vgg.features[layer_idx].weight = nn.Parameter(weights, requires_grad=False)

                # Set biases
                biases = torch.from_numpy(vgg_layers[layer_idx][0][0][2][0][1]).view(filter_sizes[i])
                self.vgg.features[layer_idx].bias = nn.Parameter(biases, requires_grad=False)

    def _setup_feature_blocks(self):
        """Create feature extraction blocks at different network depths."""
        output_indices = [0, 4, 9, 14, 23, 32]
        self.blocks = nn.ModuleList()

        # Create sequential blocks
        for i in range(len(output_indices) - 1):
            block = nn.Sequential(*list(self.vgg.features[output_indices[i]:output_indices[i+1]]))
            self.blocks.append(block.to(self.device).eval())

        # Freeze all parameters
        for param in self.vgg.parameters():
            param.requires_grad = False

    def _extract_features(self, x):
        """Extract features from each block."""
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        return features

    def _preprocess_images(self, images):
        """Convert images to VGG input format."""
        # VGG mean values for ImageNet
        mean = torch.tensor([123.6800, 116.7790, 103.9390]).reshape(1, 3, 1, 1).to(images.device)
        return images * 255.0 - mean

    @staticmethod
    def _compute_error(real, fake):
        return torch.mean(torch.abs(real - fake))

    def forward(self, pred_img, target_img):
        """Compute perceptual loss between prediction and target."""
        # Preprocess images
        target_img_p = self._preprocess_images(target_img)
        pred_img_p = self._preprocess_images(pred_img)

        # Extract features
        target_features = self._extract_features(target_img_p)
        pred_features = self._extract_features(pred_img_p)

        # Pixel-level error
        e0 = self._compute_error(target_img_p, pred_img_p)

        # Feature-level errors with scaling factors
        e1 = self._compute_error(target_features[0], pred_features[0]) / 2.6
        e2 = self._compute_error(target_features[1], pred_features[1]) / 4.8
        e3 = self._compute_error(target_features[2], pred_features[2]) / 3.7
        e4 = self._compute_error(target_features[3], pred_features[3]) / 5.6
        e5 = self._compute_error(target_features[4], pred_features[4]) * 10 / 1.5

        # Combine all errors and normalize
        total_loss = (e0 + e1 + e2 + e3 + e4 + e5) / 255.0

        return total_loss

@cache(maxsize=8)
def _get_frozen_vgg19(device: torch.device) -> _PerceptualLoss:
    module = _PerceptualLoss(device)
    module.eval()
    for param in module.parameters():
        param.requires_grad = False
    return module

@cache(maxsize=8)
def _get_frozen_vgg_lpips(device: torch.device) -> _PerceptualLoss:
    module = _get_lpips_model(device)
    module.eval()
    for param in module.parameters():
        param.requires_grad = False
    return module

@dataclass
class ImageLoss:

    l1: Optional[float] = None
    ssim: Optional[float] = None
    mse: Optional[float] = None
    lpips: Optional[float] = None
    perceptual: Optional[float] = None

    def init(self, device: torch.device) -> None:
        if self.perceptual is not None:
            _get_frozen_vgg19(device)
        if self.lpips is not None:
            _get_frozen_vgg_lpips(device)
        self._device = device

    def compute_l1(self, pred: RGBImages, *, gt: RGBImages) -> Tensor:
        assert pred.pixels.shape == gt.pixels.shape, (pred.pixels.shape, gt.pixels.shape)
        return F.l1_loss(pred.pixels, gt.pixels)

    def compute_mse(self, pred: RGBImages, *, gt: RGBImages) -> Tensor:
        return F.mse_loss(pred.pixels, gt.pixels)

    def compute_ssim(self, pred: RGBImages, *, gt: RGBImages) -> Tensor:
        return structural_similarity_index_measure(pred.pixels, gt.pixels)

    def compute_perceptual(self, pred: RGBImages, *, gt: RGBImages) -> Tensor:
        return _get_frozen_vgg19(self._device)(pred.pixels, gt.pixels)

    def compute_lpips(self, pred: RGBImages, *, gt: RGBImages) -> Tensor:
        return _get_frozen_vgg_lpips(self._device)(
            pred.pixels * 2 - 1,
            gt.pixels * 2 - 1,
        ).mean()

    def __call__(self, pred: RGBImages, *, gt: RGBImages) -> Tensor:
        assert pred.pixels.shape == gt.pixels.shape, (pred.pixels.shape, gt.pixels.shape)
        loss = pred.pixels.new_zeros(1)
        if self.l1 is not None:
            loss = loss + self.l1 * self.compute_l1(pred, gt=gt)
        if self.mse is not None:
            loss = loss + self.mse * self.compute_mse(pred, gt=gt)
        if self.perceptual is not None:
            loss = loss + self.perceptual * self.compute_perceptual(pred.flatten(), gt=gt.flatten())
        if self.lpips is not None:
            loss = loss + self.lpips * self.compute_lpips(pred.flatten(), gt=gt.flatten())
        if self.ssim is not None:
            loss = loss + self.ssim * self.compute_ssim(pred.flatten(), gt=gt.flatten())
        return loss
