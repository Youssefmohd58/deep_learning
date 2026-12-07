"""U-Net colouriser on a Milestone 1 visual encoder. Owner: Member 2."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD


def normalized_input_to_luminance(x: torch.Tensor) -> torch.Tensor:
    """Recover Lab L in [0, 100] from ImageNet-normalized inputs [B, 3, H, W]."""
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f'Expected input [B, 3, H, W], got {tuple(x.shape)}')
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x * std + mean).mean(dim=1, keepdim=True) * 100).clamp(0, 100)


class ConvBlock(nn.Module):
    """Two-convolution U-Net block with a modest channel count for 8 GB GPUs."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        groups = 8 if out_channels >= 8 else 1
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ColorizationUNet(nn.Module):
    """Predict normalized Lab a/b channels from an ImageNet-normalized L input.

    ``encoder`` may be ``efficientnet_b0``, ``resnet18`` or ``scratch_cnn``. The
    classification checkpoint can be loaded with ``encoder_checkpoint``. Skip maps
    are taken from each encoder resolution, and the final output is resized to the
    input dimensions so arbitrary image sizes work.
    """

    _CHANNELS = {
        'efficientnet_b0': (16, 24, 40, 112, 1280),
        'resnet18': (64, 64, 128, 256, 512),
        'scratch_cnn': (64, 128, 256, 512, 512),
    }

    def __init__(self, encoder: str = 'efficientnet_b0', pretrained: bool = True,
                 freeze_encoder: bool = True, encoder_checkpoint: str | Path | None = None):
        super().__init__()
        from src.models.registry import build_model

        if encoder not in self._CHANNELS:
            raise ValueError(f'Unsupported encoder {encoder!r}; choose from {tuple(self._CHANNELS)}')
        self.encoder_name = encoder
        self.freeze_encoder = bool(freeze_encoder)
        self.classifier = build_model(
            encoder, pretrained=(pretrained and encoder_checkpoint is None and encoder != 'scratch_cnn')
        )
        if encoder_checkpoint is not None:
            path = Path(encoder_checkpoint)
            if not path.is_file():
                raise FileNotFoundError(f'Encoder checkpoint not found: {path}')
            payload = torch.load(path, map_location='cpu', weights_only=True)
            if not isinstance(payload, dict) or 'model_state_dict' not in payload:
                raise ValueError(f'{path} is not a project model checkpoint')
            found = payload.get('architecture', encoder)
            if found != encoder:
                raise ValueError(f'Checkpoint encoder is {found!r}, requested {encoder!r}')
            self.classifier.load_state_dict(payload['model_state_dict'], strict=True)

        decoder_channels = (256, 128, 64, 32)
        skip_channels = tuple(reversed(self._CHANNELS[encoder][:-1]))
        blocks = []
        in_channels = self._CHANNELS[encoder][-1]
        for skip, out_channels in zip(skip_channels, decoder_channels):
            blocks.append(ConvBlock(in_channels + skip, out_channels))
            in_channels = out_channels
        self.decoder = nn.ModuleList(blocks)
        self.head = nn.Sequential(
            ConvBlock(in_channels, 32), nn.Conv2d(32, 2, kernel_size=1), nn.Tanh()
        )
        self.set_encoder_trainable(not self.freeze_encoder)

    def encoder_modules(self) -> tuple[nn.Module, ...]:
        if self.encoder_name == 'efficientnet_b0':
            return (self.classifier.features,)
        if self.encoder_name == 'resnet18':
            m = self.classifier
            return (m.conv1, m.bn1, m.layer1, m.layer2, m.layer3, m.layer4)
        return (self.classifier.encoder,)

    def encoder_parameters(self):
        return (p for module in self.encoder_modules() for p in module.parameters())

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Toggle only the visual backbone; the unused classification head stays frozen."""
        self.freeze_encoder = not bool(trainable)
        for parameter in self.classifier.parameters():
            parameter.requires_grad_(False)
        for parameter in self.encoder_parameters():
            parameter.requires_grad_(bool(trainable))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:
            for module in self.encoder_modules():
                module.eval()
        return self

    def _feature_pyramid(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.encoder_name == 'efficientnet_b0':
            stages = []
            for layer in self.classifier.features:
                x = layer(x)
                if not stages or stages[-1].shape[-2:] != x.shape[-2:]:
                    stages.append(x)
                else:
                    stages[-1] = x
            if len(stages) != 5:
                raise RuntimeError(f'Expected five EfficientNet resolutions, got {len(stages)}')
            return stages
        if self.encoder_name == 'resnet18':
            m = self.classifier
            x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
            stages = [x]
            for layer in (m.layer1, m.layer2, m.layer3, m.layer4):
                x = layer(x)
                stages.append(x)
            return stages
        stages = []
        for block in self.classifier.encoder:
            x = block(x)
            stages.append(x)
        return stages

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f'Expected input [B, 3, H, W], got {tuple(x.shape)}')
        input_size = x.shape[-2:]
        features = self._feature_pyramid(x)
        y = features[-1]
        for block, skip in zip(self.decoder, reversed(features[:-1])):
            y = F.interpolate(y, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            y = block(torch.cat((y, skip), dim=1))
        y = F.interpolate(y, size=input_size, mode='bilinear', align_corners=False)
        return self.head(y)


def colorize(model: nn.Module, image, image_size: int = 224, device='cpu'):
    """Colourise an image while preserving its aspect ratio and original luminance detail."""
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from src.colorization.data import rgb_to_lab, to_model_input, to_rgb

    device = torch.device(device)
    if image_size <= 0:
        raise ValueError('image_size must be positive')

    original_width, original_height = image.size
    gray = image.convert('RGB').convert('L')
    original_lab = rgb_to_lab(to_tensor(gray.convert('RGB')).to(device))

    scale = image_size / max(original_width, original_height)
    resized_width = max(1, round(original_width * scale))
    resized_height = max(1, round(original_height * scale))
    resized = gray.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    canvas = Image.new('L', (image_size, image_size), color=128)
    left = (image_size - resized_width) // 2
    top = (image_size - resized_height) // 2
    canvas.paste(resized, (left, top))

    model_lab = rgb_to_lab(to_tensor(canvas.convert('RGB')).to(device))
    model_input = to_model_input(model_lab[:1]).unsqueeze(0).to(device)
    model = model.to(device).eval()
    with torch.inference_mode():
        ab = model(model_input)[0]
    ab = ab[:, top:top + resized_height, left:left + resized_width]
    ab = F.interpolate(
        ab.unsqueeze(0), size=(original_height, original_width),
        mode='bilinear', align_corners=False,
    )[0]
    output = to_rgb(original_lab[:1], ab).clamp(0, 1).cpu()
    array = (output.permute(1, 2, 0).numpy() * 255).round().astype('uint8')
    return Image.fromarray(array, 'RGB')


def load_colorizer(path, device='cpu') -> tuple[nn.Module, int]:
    """Load a trained colorization checkpoint for the CLI and end-to-end demo."""
    from src.utils.config import project_path

    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Colorization checkpoint not found: {path}')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or payload.get('format') != 'cub200-colorization-v1':
        raise ValueError(f'{path} is not a supported colorization checkpoint')
    encoder = payload.get('encoder')
    if encoder not in ColorizationUNet._CHANNELS:
        raise ValueError(f'Unsupported encoder in {path}: {encoder!r}')
    image_size = payload.get('image_size')
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 32:
        raise ValueError(f'Invalid image_size in {path}: {image_size!r}')
    state = payload.get('model_state_dict')
    if not isinstance(state, dict):
        raise ValueError(f'Missing model_state_dict in {path}')

    model = ColorizationUNet(encoder=encoder, pretrained=False, freeze_encoder=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), image_size
