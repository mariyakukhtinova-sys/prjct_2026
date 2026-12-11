import argparse
import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


REVISION = 'd938188027cd4f2bed9f95c883e5cc6d80b507f5'
CHECKSUM = 'f7c0ef9379aa8cf11349da8b2179214e0d495af758383984a2361a1309aab3b7'
EXPERIMENT_VENDOR = Path('/tmp') / f'Raster2Seq-{REVISION}'


def sha256_file(path):
    checksum = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def inference_state(state):
    # Счётчики профилировщика и кеш авторегрессии не входят в параметры инференса.
    transient = ('total_params', 'total_ops', '.kv_cache.k_cache', '.kv_cache.v_cache', '.cross_attn.cache.v_cache')
    return {name.removeprefix('module.'): value for name, value in state.items() if not name.endswith(transient)}


def patch(path, before, after):
    source = path.read_text(encoding='utf-8')
    if after in source:
        return
    if before not in source:
        raise ValueError(f'Ожидался исходный код Raster2Seq {REVISION}: {path}')
    path.write_text(source.replace(before, after, 1), encoding='utf-8')


def portable_checkout(vendor):
    # Зависимости обучения загружаются только на пути обучения.
    patch(vendor / 'models/__init__.py', 'from .roomformer import build\n',
          '# RoomFormer импортируется только при выборе его архитектуры.\n')
    patch(vendor / 'models/__init__.py', 'if not args.poly2seq:\n',
          'if not args.poly2seq:\n        from .roomformer import build\n')
    patch(vendor / 'datasets/__init__.py', 'from .poly_data import build as build_poly\n',
          '# Импорт датасета отложен до его построения.\n')
    patch(vendor / 'datasets/__init__.py', 'def build_dataset(image_set, args):\n',
          'def build_dataset(image_set, args):\n    from .poly_data import build as build_poly\n')
    token_file = vendor / 'datasets/inference_tokens.py'
    tokens = ast.parse((vendor / 'datasets/poly_data.py').read_text(encoding='utf-8'))
    token_class = next(node for node in tokens.body if isinstance(node, ast.ClassDef) and node.name == 'TokenType')
    token_source = 'from enum import Enum\n\n' + ast.unparse(token_class) + '\n'
    if not token_file.exists() or token_file.read_text(encoding='utf-8') != token_source:
        token_file.write_text(token_source, encoding='utf-8')
    decoder = vendor / 'models/raster2seq.py'
    patch(decoder, 'from datasets.poly_data import TokenType', 'from datasets.inference_tokens import TokenType')
    patch(decoder, 'from .losses import MaskRasterizationLoss\n', '# Импорт функции потерь отложен до обучения.\n')
    patch(decoder, 'if "loss_raster" in self.weight_dict:\n',
          'if "loss_raster" in self.weight_dict:\n            from .losses import MaskRasterizationLoss\n')
    patch(vendor / 'models/backbone.py', 'pretrained=True, norm_layer=norm_layer',
          'weights=None, norm_layer=norm_layer')
    operation = vendor / 'models/ops/functions/ms_deform_attn_func.py'
    patch(operation, 'import MultiScaleDeformableAttention as MSDA',
          'try:\n    import MultiScaleDeformableAttention as MSDA\nexcept ImportError:\n    MSDA = None')
    patch(operation, '        ctx.im2col_step = im2col_step\n',
          '        if MSDA is None or not value.is_cuda:\n'
          '            return ms_deform_attn_core_pytorch(value, value_spatial_shapes.tolist(),\n'
          '                                             sampling_locations, attention_weights)\n'
          '        ctx.im2col_step = im2col_step\n')


def upstream_arguments(vendor):
    # Используем настройки исходного скрипта CubiCasa5K без импорта кода визуализации и обучения.
    tree = ast.parse((vendor / 'predict.py').read_text(encoding='utf-8'))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'get_args_parser')
    namespace = {'argparse': argparse, 'np': np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(vendor / 'predict.py'), 'exec'), namespace)
    return namespace['get_args_parser']().parse_args([
        '--dataset_name', 'cubicasa', '--semantic_classes', '12', '--input_channels', '3',
        '--poly2seq', '--seq_len', '512', '--num_bins', '32', '--disable_poly_refine',
        '--dec_attn_concat_src', '--per_token_sem_loss', '--use_anchor', '--ema4eval'])


def load_network(vendor, dependencies, weights, device, weights_sha256=CHECKSUM):
    if sha256_file(weights) != weights_sha256:
        raise ValueError('Контрольная сумма весов Raster2Seq не совпала')
    portable_checkout(vendor)
    sys.path.insert(0, str(vendor))
    if dependencies is not None:
        sys.path.insert(1, str(dependencies))
    from datasets.discrete_tokenizer import DiscreteTokenizer
    from models import build_model

    settings = upstream_arguments(vendor)
    settings.device = str(device)
    if settings.disable_poly_refine:
        settings.with_poly_refine = False
    tokenizer = DiscreteTokenizer(settings.num_bins, settings.seq_len, add_cls=settings.add_cls_token)
    settings.vocab_size = tokenizer.vocab_size
    model = build_model(settings, train=False, tokenizer=tokenizer)
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(inference_state(checkpoint['ema']))
    return model.eval().to(device), settings.image_size


def inference_input(image, side, device):
    width, height = image.size
    scale = side / max(width, height)
    new_width, new_height = max(1, int(width * scale)), max(1, int(height * scale))
    left, top = (side - new_width) // 2, (side - new_height) // 2
    canvas = Image.new('RGB', (side, side), 'white')
    canvas.paste(image.resize((new_width, new_height), Image.Resampling.BICUBIC), (left, top))
    tensor = torch.from_numpy(np.array(canvas)).permute(2, 0, 1)[None].to(device).float() / 255
    return tensor, (left, top, new_width, new_height)


def decode_rooms(output, image_size, side, placement):
    sequence = output['gen_out'][0]
    labels = output['pred_room_logits'][0, :, :-1].argmax(dim=-1).cpu().numpy()
    left, top, width, height = placement
    scale = np.array(image_size) / (width, height)
    polygons = []
    points = []
    first = 0
    for index, token in enumerate([*sequence, -1]):
        if not isinstance(token, (int, np.integer)):
            points.append(token)
            continue
        if points and token in (1, 2, 3, -1):
            corners = np.rint(np.asarray(points, np.float32) * (side - 1))
            if len(corners) >= 3 and cv2.contourArea(corners) >= 100:
                votes = labels[first:index]
                room_type = int(np.bincount(votes).argmax()) if len(votes) else None
                if room_type not in (9, 10):
                    polygon = (corners - (left, top)) * scale
                    polygons.append({'polygon': polygon.tolist(), 'class_id': room_type})
            points = []
            first = index + 1
        if token in (-1, 2):
            break
    return polygons


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, side = load_network(args.vendor, args.dependencies, args.weights, device, args.weights_sha256)
    paths = [args.image] if args.image else [Path(line) for line in args.manifest.read_text().splitlines() if line]
    args.out.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(paths, 1):
        destination = args.out / f'{path.stem}.json'
        if destination.exists():
            continue
        with Image.open(path) as source:
            image = source.convert('RGB')
        start = time.perf_counter()
        with torch.inference_mode():
            tensor, placement = inference_input(image, side, device)
            prediction = model.forward_inference(tensor, use_cache=True)
            polygons = decode_rooms(prediction, image.size, side, placement)
        seconds = time.perf_counter() - start
        result = {'plan_id': path.stem, 'size': image.size, 'rooms': polygons, 'seconds': seconds,
                  'device': args.device, 'threads': args.threads, 'revision': REVISION, 'weights_sha256': args.weights_sha256}
        temporary = destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        temporary.replace(destination)
        print(f'{index}/{len(paths)} {path.stem}: {len(polygons)} помещений, {seconds:.2f} с', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Инференс Raster2Seq с переносимым оператором внимания')
    parser.add_argument('--vendor', type=Path, default=EXPERIMENT_VENDOR)
    parser.add_argument('--weights', type=Path, default=Path('/tmp/floorplan_raster2seq_cubicasa5k.pth'))
    parser.add_argument('--weights-sha256', default=CHECKSUM)
    parser.add_argument('--dependencies', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--image', type=Path)
    sources.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if args.dependencies is None and args.vendor == EXPERIMENT_VENDOR:
        args.dependencies = Path('/tmp/floorplan_raster2seq_dependencies')
    run(args)
