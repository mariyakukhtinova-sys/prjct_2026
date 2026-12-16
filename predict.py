import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


DEFAULT_WEIGHTS = Path(__file__).resolve().parent / 'models/unet_baseline/baseline_weighted_ce.pt'
# Порядок меток в README датасета. Фон, помещение, стена, дверь, окно.
PALETTE = np.array([[0, 0, 0], [0, 255, 255], [255, 255, 0], [128, 0, 128], [0, 255, 0]], dtype=np.uint8)


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout, separable=False):
        layers = []
        for width in (cin, cout):
            if separable:
                layers.append(nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False))
                layers.append(nn.Conv2d(width, cout, 1, bias=False))
            else:
                layers.append(nn.Conv2d(width, cout, 3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class FloorUNet(nn.Module):
    def __init__(self, kind='dense'):
        super().__init__()
        if kind not in ('dense', 'separable'):
            raise ValueError(f'Неизвестный вариант U-Net: {kind}')
        channels = (16, 24, 32, 48, 64)
        self.stem = nn.Conv2d(3, channels[0], 4, stride=4)

        down_blocks = []
        input_channels = channels[0]
        for level, output_channels in enumerate(channels):
            separable = kind == 'separable' and level < 2
            down_blocks.append(ConvBlock(input_channels, output_channels, separable))
            input_channels = output_channels
        self.down = nn.ModuleList(down_blocks)

        up_blocks = []
        for level in reversed(range(len(channels) - 1)):
            skip_channels = channels[level]
            input_channels = channels[level + 1] + skip_channels
            separable = kind == 'separable' and level < 2
            up_blocks.append(ConvBlock(input_channels, skip_channels, separable))
        self.up = nn.ModuleList(up_blocks)
        self.head = nn.Sequential(nn.Conv2d(channels[0], 16 * len(PALETTE), 1), nn.PixelShuffle(4))

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for block in self.down[:-1]:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.down[-1](x)
        for block, skip in zip(self.up, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode='nearest')
            x = block(torch.cat((x, skip), dim=1))
        # PixelShuffle в формате channels_last требует FBGEMM на x86 даже при эмуляции без AVX.
        logits = self.head[0](x)
        return self.head[1](logits.contiguous())


def read_rgb(path):
    with Image.open(path) as image:
        if 'A' in image.getbands() or 'transparency' in image.info:
            rgba = image.convert('RGBA')
            white = Image.new('RGBA', rgba.size, 'white')
            return Image.alpha_composite(white, rgba).convert('RGB')
        return image.convert('RGB')


def load_model(weights=DEFAULT_WEIGHTS):
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    architecture = checkpoint.get('config', {}).get('architecture')
    if architecture in ('pidnet', 'segformer'):
        from experiments.run_architectures import new_pidnet, new_segformer

        model = new_pidnet() if architecture == 'pidnet' else new_segformer(checkpoint['model_config'])
        model.to(memory_format=torch.channels_last)
        model.load_state_dict(checkpoint['state_dict'])
        if architecture == 'pidnet':
            model.augment = False
        return ImageNetSegmenter(model, architecture).eval(), checkpoint['config']['side']
    model = FloorUNet(checkpoint['kind']).to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), checkpoint['side']


class ImageNetSegmenter(nn.Module):
    def __init__(self, model, architecture):
        super().__init__()
        from experiments.run_architectures import IMAGENET_MEAN, IMAGENET_STD

        self.model = model
        self.architecture = architecture
        self.register_buffer('mean', IMAGENET_MEAN)
        self.register_buffer('std', IMAGENET_STD)

    def forward(self, batch):
        from experiments.run_architectures import main_logits, upsample

        rgb = 1 - batch
        output = self.model((rgb - self.mean) / self.std)
        return upsample(main_logits(self.architecture, output), batch.shape[-2:])


def prepare_input(image, side):
    width, height = image.size
    long_side = max(width, height)
    new_width = max(1, round(width * side / long_side))
    new_height = max(1, round(height * side / long_side))
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    canvas[:new_height, :new_width] = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    rgb = torch.from_numpy(canvas).movedim(-1, 0).float()
    batch = (1 - rgb / 255).unsqueeze(0).contiguous(memory_format=torch.channels_last)
    return batch, (new_width, new_height)


@torch.inference_mode()
def grid_logits(model, batch, horizontal_flip=False):
    if horizontal_flip:
        pair = torch.cat((batch, torch.flip(batch, dims=(-1,))), dim=0)
        logits = model(pair)
        return (logits[0] + torch.flip(logits[1], dims=(-1,))) / 2
    return model(batch)[0]


def restore_scores(grid, resized_size, original_size):
    # Возвращаем карты оценок в исходную сетку до выбора класса.
    width, height = resized_size
    logits = grid[:, :height, :width].permute(1, 2, 0).contiguous().numpy()
    return cv2.resize(logits, original_size, interpolation=cv2.INTER_LINEAR)


def restore_ids(grid, resized_size, original_size):
    return restore_scores(grid, resized_size, original_size).argmax(axis=2).astype(np.uint8)


def predict_ids(model, image, side):
    batch, resized = prepare_input(image, side)
    return restore_ids(grid_logits(model, batch), resized, image.size)


def main():
    parser = argparse.ArgumentParser(description='Построить цветную PNG-маску по одному плану')
    parser.add_argument('image', type=Path, help='Входной PNG или JPEG')
    parser.add_argument('--output', type=Path, help='Путь к цветной PNG-маске')
    parser.add_argument('--geometry', type=Path, help='Путь к JSON с восстановленной геометрией')
    parser.add_argument('--prune-detached-walls', action='store_true',
                        help='Пробная очистка коротких отдельных участков стен в JSON')
    parser.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS, help='Файл весов сегментации')
    args = parser.parse_args()

    output = args.output or args.image.with_name(f'{args.image.stem}_mask.png')
    if args.prune_detached_walls and not args.geometry:
        parser.error('--prune-detached-walls требует --geometry')
    paths = [args.image.resolve(), args.weights.resolve(), output.resolve()]
    if args.geometry:
        paths.append(args.geometry.resolve())
    if len(set(paths)) != len(paths):
        parser.error('Пути входного изображения, весов, маски и геометрии должны различаться')

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cv2.setNumThreads(1)
    model, side = load_model(args.weights)
    ids = predict_ids(model, read_rgb(args.image), side)
    if args.geometry:
        from floorplan_geometry import reconstruct_geometry

        geometry, _ = reconstruct_geometry(ids, args.image.stem)
        if args.prune_detached_walls:
            from wall_cleanup import prune_detached_walls

            geometry = prune_detached_walls(geometry)
        args.geometry.write_text(json.dumps(geometry, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                                 encoding='utf-8')
    Image.fromarray(PALETTE[ids]).save(output, format='PNG')
    print(output)
    if args.geometry:
        print(args.geometry)


if __name__ == '__main__':
    main()
