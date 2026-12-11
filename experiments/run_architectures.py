import argparse
import ast
import hashlib
import json
import random
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'notebooks/02_Baseline.ipynb'
BASELINE_WEIGHTS = ROOT / 'models/unet_baseline/baseline_weighted_ce.pt'
SEED = 42
IGNORE = 255
CLASS_NAMES = ('background', 'room', 'wall', 'door', 'window')
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
KERNEL = np.ones((3, 3), np.uint8)
OFFSET = np.arange(-2, 3)
DISK = (OFFSET[:, None] ** 2 + OFFSET ** 2 <= 4).astype(np.uint8)


def baseline_definitions():
    # Берём архитектуру и список исключений прямо из зафиксированного бейзлайна.
    notebook = json.loads(BASELINE.read_text(encoding='utf-8'))
    wanted = {'ConvBlock', 'FloorUNet', 'EXCLUDED_TRAIN'}
    definitions = []
    for cell in notebook['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] != 'code' or not any(name in source for name in wanted):
            continue
        for statement in ast.parse(source).body:
            if isinstance(statement, ast.ClassDef) and statement.name in wanted:
                definitions.append(statement)
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'EXCLUDED_TRAIN'
                for target in statement.targets
            ):
                definitions.append(statement)
    namespace = {'nn': nn, 'F': F, 'torch': torch, 'NAMES': CLASS_NAMES}
    exec(compile(ast.Module(definitions, type_ignores=[]), str(BASELINE), 'exec'), namespace)
    return namespace['FloorUNet'], namespace['EXCLUDED_TRAIN']


def read_rgb(path):
    with Image.open(path) as source:
        if 'A' in source.getbands() or 'transparency' in source.info:
            background = Image.new('RGBA', source.size, 'white')
            return Image.alpha_composite(background, source.convert('RGBA')).convert('RGB')
        return source.convert('RGB')


def read_mask(path):
    with Image.open(path) as source:
        if source.mode != 'L':
            raise ValueError(f'Ожидалась индексная маска L: {path}')
        labels = np.array(source)
    if not np.all((labels < len(CLASS_NAMES)) | (labels == IGNORE)):
        raise ValueError(f'Неизвестный ID класса: {path}')
    return labels


def prepare(image, side):
    scale = side / max(image.size)
    width, height = (max(1, round(length * scale)) for length in image.size)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    canvas[:height, :width] = image.resize((width, height), Image.Resampling.BILINEAR)
    return canvas, (width, height)


def normalize(images, architecture):
    inputs = torch.from_numpy(np.ascontiguousarray(images)).movedim(-1, 1).float() / 255
    if architecture == 'unet':
        return 1 - inputs
    return (inputs - IMAGENET_MEAN) / IMAGENET_STD


class TrainingPlans(Dataset):
    def __init__(self, paths, side, *, compress_cache=False):
        self.paths = paths
        self.side = side
        self.compress_cache = compress_cache
        self.cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if index not in self.cache:
            path = self.paths[index]
            image = read_rgb(path)
            truth = read_mask(path.parents[1] / 'masks' / path.name)
            if truth.shape != image.size[::-1]:
                raise ValueError(f'Размер плана отличается от маски: {path}')
            inputs, (width, height) = prepare(image, self.side)
            labels = np.full((self.side, self.side), IGNORE, dtype=np.uint8)
            labels[:height, :width] = Image.fromarray(truth).resize((width, height), Image.Resampling.NEAREST)
            if self.compress_cache:
                # На полном train несжатый кэш занял бы более 4 ГиБ.
                self.cache[index] = zlib.compress(np.dstack((inputs, labels)), 1)
            else:
                self.cache[index] = inputs, labels
            return inputs, labels
        cached = self.cache[index]
        if self.compress_cache:
            packed = np.frombuffer(zlib.decompress(cached), dtype=np.uint8).reshape(self.side, self.side, 4)
            return packed[..., :3], packed[..., 3]
        return cached


def pair_batch(samples):
    images, labels = zip(*samples)
    return np.stack(images), np.stack(labels)


def sampled_paths(root, train_size, val_size, excluded, val_offset):
    train_files = sorted(path for path in (root / 'train/images').glob('*.png') if path.name not in excluded)
    val_files = sorted((root / 'val/images').glob('*.png'))
    rng = np.random.default_rng(SEED)
    # Префикс train даёт вложенные выборки, а соседние отрезки val не пересекаются.
    train = [train_files[i] for i in sorted(rng.permutation(len(train_files))[:train_size])]
    val = [val_files[i] for i in sorted(rng.permutation(len(val_files))[val_offset:val_offset + val_size])]
    if (len(train), len(val)) != (train_size, val_size):
        raise ValueError('В папках train и val недостаточно планов')
    return train, val


def pidnet_pretrained(model, path):
    # Имена блоков в контрольной точке MMSegmentation и реализации авторов различаются.
    source = torch.load(path, map_location='cpu', weights_only=True)
    target = model.state_dict()
    state = {}
    prefixes = {
        'stem.2.': 'layer1.', 'stem.4.': 'layer2.',
        'i_branch_layers.0.': 'layer3.', 'i_branch_layers.1.': 'layer4.', 'i_branch_layers.2.': 'layer5.',
        'p_branch_layers.0.': 'layer3_.', 'p_branch_layers.1.': 'layer4_.', 'p_branch_layers.2.': 'layer5_.',
    }
    units = {
        'stem.0.': ('conv1', 0), 'stem.1.': ('conv1', 3),
        'compression_1.': ('compression3', 0), 'compression_2.': ('compression4', 0),
        'pag_1.f_p.': ('pag3.f_x', 0), 'pag_1.f_i.': ('pag3.f_y', 0),
        'pag_2.f_p.': ('pag4.f_x', 0), 'pag_2.f_i.': ('pag4.f_y', 0),
    }
    for old, new in prefixes.items():
        for name, value in source.items():
            if name.startswith(old):
                suffix = name[len(old):]
                for i in (1, 2, 3):
                    suffix = suffix.replace(f'.conv{i}.conv.', f'.conv{i}.').replace(f'.conv{i}.bn.', f'.bn{i}.')
                suffix = suffix.replace('.downsample.conv.', '.downsample.0.').replace('.downsample.bn.', '.downsample.1.')
                state[new + suffix] = value
    for old, (module, conv_index) in units.items():
        for name, value in source.items():
            if name.startswith(old):
                operation, suffix = name[len(old):].split('.', 1)
                index = conv_index + 1 if operation == 'bn' else conv_index
                state[f'{module}.{index}.{suffix}'] = value
    incompatible = [name for name, value in state.items() if name not in target or target[name].shape != value.shape]
    required = {name for name in target if name.startswith((*prefixes.values(), 'conv1.', 'compression', 'pag'))}
    if incompatible or required - state.keys():
        raise ValueError(f'Несовместимые веса PIDNet: {incompatible}; отсутствуют {sorted(required - state.keys())}')
    model.load_state_dict(state, strict=False)
    return set(state)


def create_model(architecture, pretrained, floor_unet):
    if architecture == 'unet':
        return floor_unet('dense'), set()
    if architecture == 'pidnet':
        model = new_pidnet()
        return model, pidnet_pretrained(model, pretrained / 'pidnet_openmmlab.pth')

    settings = json.loads((pretrained / 'mit_b0_config.json').read_text(encoding='utf-8'))
    model = new_segformer(settings)
    source = torch.load(pretrained / 'mit_b0.bin', map_location='cpu', weights_only=True)
    prefix = 'segformer.'
    encoder = {name[len(prefix):]: value for name, value in source.items() if name.startswith(prefix)}
    model.segformer.load_state_dict(encoder)
    return model, {prefix + name for name in encoder}


def new_pidnet():
    if __package__:
        from .vendor_pidnet.pidnet import PIDNet
    else:
        from vendor_pidnet.pidnet import PIDNet

    return PIDNet(planes=32, ppm_planes=96, head_planes=128, num_classes=len(CLASS_NAMES))


def new_segformer(settings):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    config = SegformerConfig.from_dict(settings)
    config.num_labels = len(CLASS_NAMES)
    return SegformerForSemanticSegmentation(config)


def upsample(logits, shape):
    if logits.shape[-2:] == shape:
        return logits
    return F.interpolate(logits, size=shape, mode='bilinear', align_corners=False)


def edge_loss(edge_logits, labels):
    labels = labels[:, None].float()
    known = F.max_pool2d((labels == IGNORE).float(), 3, stride=1, padding=1) == 0
    maximum = F.max_pool2d(labels, 3, stride=1, padding=1)
    minimum = -F.max_pool2d(-labels, 3, stride=1, padding=1)
    boundary = (maximum != minimum)[known].float()
    logits = upsample(edge_logits, labels.shape[-2:])[known]
    if not boundary.numel():
        return edge_logits.sum() * 0
    positive_weight = ((1 - boundary.mean()) / boundary.mean().clamp_min(1e-6)).clamp(1, 10)
    return F.binary_cross_entropy_with_logits(logits, boundary, pos_weight=positive_weight)


def main_logits(architecture, output):
    if architecture == 'segformer':
        return output.logits
    return output[1] if isinstance(output, list) else output


def training_loss(architecture, output, labels, class_weights):
    def cross_entropy(logits):
        return F.cross_entropy(upsample(logits, labels.shape[-2:]), labels, class_weights, ignore_index=IGNORE)

    loss = cross_entropy(main_logits(architecture, output))
    if architecture == 'pidnet':
        loss = loss + 0.4 * cross_entropy(output[0]) + 0.5 * edge_loss(output[2], labels)
    return loss


@torch.inference_mode()
def predict(model, architecture, image, side):
    image_input, (width, height) = prepare(image, side)
    device = next(model.parameters()).device
    memory_format = torch.contiguous_format if device.type == 'mps' else torch.channels_last
    batch = normalize(image_input[None], architecture).to(device, memory_format=memory_format)
    logits = upsample(main_logits(architecture, model(batch)), (side, side))[0, :, :height, :width]
    class_scores = logits.permute(1, 2, 0).contiguous().cpu().numpy()
    restored = cv2.resize(class_scores, image.size, interpolation=cv2.INTER_LINEAR)
    return restored.argmax(axis=-1).astype(np.uint8)


def boundary_counts(truth, prediction, label, valid):
    borders = []
    for values in (truth, prediction):
        binary = (values == label).astype(np.uint8)
        borders.append((binary - cv2.erode(binary, KERNEL)) * valid)
    target, predicted = borders
    return np.array([np.count_nonzero(predicted & cv2.dilate(target, DISK)), predicted.sum(),
                     np.count_nonzero(target & cv2.dilate(predicted, DISK)), target.sum()], dtype=np.int64)


def boundary_f1(totals):
    matched_pred, size_pred, matched_true, size_true = totals
    denominator = matched_pred * size_true + matched_true * size_pred
    return float(2 * matched_pred * matched_true / denominator) if denominator else 0.0


def evaluate(model, architecture, paths, side):
    model.eval()
    # У PIDNet вспомогательные головы нужны для обучения. Основной выход совпадает.
    if architecture == 'pidnet':
        model.augment = False
    matrix = np.zeros((5, 5), np.int64)
    boundaries = np.zeros((2, 4), np.int64)
    timings = []
    for index, path in enumerate(paths):
        started = time.perf_counter()
        prediction = predict(model, architecture, read_rgb(path), side)
        if index >= min(5, len(paths) // 2):
            timings.append(1000 * (time.perf_counter() - started))
        truth = read_mask(path.parents[1] / 'masks' / path.name)
        valid = truth != IGNORE
        pairs = truth[valid] * 5 + prediction[valid]
        matrix += np.bincount(pairs, minlength=25).reshape(5, 5)
        valid_border = cv2.erode(valid.astype(np.uint8), KERNEL)
        for i, label in enumerate((1, 2)):
            boundaries[i] += boundary_counts(truth, prediction, label, valid_border)
    if architecture == 'pidnet':
        model.augment = True
    correct = matrix.diagonal()
    support = matrix.sum(axis=0) + matrix.sum(axis=1)
    iou = correct / (support - correct).clip(1)
    f1 = 2 * correct / support.clip(1)
    bf1_room, bf1_wall = map(boundary_f1, boundaries)
    miou, openings_f1, bf1 = iou[1:].mean(), f1[3:].mean(), (bf1_room + bf1_wall) / 2
    return {
        'miou': float(miou), 'openings_f1': float(openings_f1), 'bf1': bf1,
        'mask_score': float(50 * miou + 20 * openings_f1 + 20 * bf1),
        'iou_per_class': dict(zip(CLASS_NAMES, iou.tolist())),
        'f1_per_class': dict(zip(CLASS_NAMES, f1.tolist())),
        'bf1_room': bf1_room, 'bf1_wall': bf1_wall,
        'p50_ms': float(np.median(timings)), 'p95_ms': float(np.percentile(timings, 95)),
    }


def run(args):
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    random.seed(SEED)
    torch.manual_seed(SEED)
    floor_unet, excluded = baseline_definitions()
    train, val = sampled_paths(args.data, args.train_size, args.val_size, excluded, args.val_offset)
    args.out.mkdir(parents=True, exist_ok=True)
    model, transferred = create_model(args.architecture, args.pretrained, floor_unet)
    initial = None
    if args.init_weights:
        initial = torch.load(args.init_weights, map_location='cpu', weights_only=True)
        initial_config = initial['config']
        if (initial_config['architecture'] != args.architecture or initial_config['side'] != args.side
                or initial_config['train_sha256'] != split_hash(train)):
            raise ValueError('Начальные веса должны соответствовать архитектуре, размеру входа и train')
        model.load_state_dict(initial['state_dict'])
    device = torch.device(args.device)
    memory_format = torch.contiguous_format if device.type == 'mps' else torch.channels_last
    model.to(device, memory_format=memory_format)
    if device.type == 'mps' and args.architecture == 'segformer':
        # PyTorch 2.8 на MPS требует непрерывные тензоры на обратном проходе BatchNorm.
        model.decode_head.batch_norm.register_forward_pre_hook(lambda module, inputs: (inputs[0].contiguous(),))

        def contiguous_gradient(module, inputs, output):
            if output.requires_grad:
                output.register_hook(torch.Tensor.contiguous)

        model.decode_head.batch_norm.register_forward_hook(contiguous_gradient)
    if args.evaluate:
        checkpoint = torch.load(args.evaluate, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        result = {'checkpoint': args.evaluate.name, 'val_count': len(val), 'val_offset': args.val_offset,
                  'val_sha256': split_hash(val), 'side': args.side,
                  **evaluate(model, args.architecture, val, args.side)}
        report = args.out / f'{args.evaluate.stem}_evaluation.json'
        report.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        return

    compress_cache = len(train) * args.side ** 2 * 4 > 2**30
    loader = DataLoader(TrainingPlans(train, args.side, compress_cache=compress_cache),
                        batch_size=args.batch, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), collate_fn=pair_batch, drop_last=True)
    model_inputs = dict(model.named_parameters())
    existing = [value for name, value in model_inputs.items() if name in transferred]
    new = [value for name, value in model_inputs.items() if name not in transferred]
    new_lr = (0.003 if args.architecture == 'unet' else 0.001) * args.lr_scale
    pretrained_lr = 0.0003 * args.lr_scale if existing else None
    groups = [{'params': new, 'lr': new_lr}]
    if existing:
        groups.append({'params': existing, 'lr': pretrained_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    class_weights = torch.tensor(torch.load(BASELINE_WEIGHTS, map_location='cpu', weights_only=True)
                                 ['config']['class_weights'], dtype=torch.float32, device=device)
    config = {'architecture': args.architecture, 'side': args.side, 'batch': args.batch, 'epochs': args.epochs,
              'device': args.device, 'threads': args.threads, 'seed': SEED,
              'train_count': len(train), 'val_count': len(val),
              'val_offset': args.val_offset,
              'train_sha256': split_hash(train), 'val_sha256': split_hash(val),
              'class_weights': class_weights.tolist(), 'new_lr': new_lr,
              'pretrained_lr': pretrained_lr,
              'parameters': sum(p.numel() for p in model.parameters()),
              'transferred_parameters': sum(p.numel() for p in existing), 'torch': str(torch.__version__)}
    if initial is not None:
        config.update(initial_weights=str(args.init_weights), initial_epoch=initial['epoch'],
                      initial_weights_sha256=hashlib.sha256(args.init_weights.read_bytes()).hexdigest())
    if args.selection != 'mask_score':
        config['selection'] = args.selection
    history = []
    best_score = -1.0
    best_epoch = 0
    print(json.dumps(config), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.perf_counter()
        losses = []
        for step, (images, labels) in enumerate(loader, 1):
            turns = random.randrange(4)
            images = np.rot90(images, turns, axes=(1, 2))
            labels = np.rot90(labels, turns, axes=(1, 2))
            if random.getrandbits(1):
                images, labels = np.flip(images, axis=2), np.flip(labels, axis=2)
            inputs = normalize(images, args.architecture).to(device, memory_format=memory_format)
            target = torch.from_numpy(np.ascontiguousarray(labels)).to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(args.architecture, model(inputs), target, class_weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Нечисловая потеря, эпоха {epoch}, батч {step}')
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step % args.log_every == 0 or step == len(loader):
                print(f'{args.architecture} · эпоха {epoch}/{args.epochs} · батч {step}/{len(loader)} · '
                      f'потеря {np.mean(losses):.4f} · {time.perf_counter() - started:.1f} с', flush=True)
        train_s = time.perf_counter() - started
        metrics = evaluate(model, args.architecture, val, args.side)
        row = dict(epoch=epoch, train_loss=float(np.mean(losses)), train_s=train_s, **metrics)
        if args.selection == 'door_wall_score':
            row['door_wall_score'] = (row['f1_per_class']['door'] + row['bf1_wall']) / 2
        history.append(row)
        if row[args.selection] > best_score:
            best_score, best_epoch = row[args.selection], epoch
            temporary = args.out / f'{args.architecture}.pt.tmp'
            checkpoint = {'state_dict': model.state_dict(), 'config': config, 'epoch': epoch}
            if args.architecture == 'segformer':
                checkpoint['model_config'] = model.config.to_dict()
            torch.save(checkpoint, temporary)
            temporary.replace(args.out / f'{args.architecture}.pt')
        destination = args.out / f'{args.architecture}.json'
        temporary = destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(dict(config=config, best_epoch=best_epoch, history=history), indent=2) + '\n')
        temporary.replace(destination)
        print(json.dumps(row), flush=True)


def split_hash(paths):
    return hashlib.sha256('\n'.join(path.name for path in paths).encode()).hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Сравнение архитектур на планах этажей')
    parser.add_argument('architecture', choices=('unet', 'pidnet', 'segformer'))
    parser.add_argument('--data', type=Path, default=ROOT / 'src/plans_dataset')
    parser.add_argument('--pretrained', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'archive/models/architecture_trials/screen_512')
    parser.add_argument('--evaluate', type=Path, help='Оценить сохранённые веса на validation')
    parser.add_argument('--init-weights', type=Path, help='Продолжить обучение с сохранённых весов')
    parser.add_argument('--lr-scale', type=float, default=1.0, help='Множитель шага обучения для обеих групп')
    parser.add_argument('--selection', choices=('mask_score', 'door_wall_score'), default='mask_score')
    parser.add_argument('--side', type=int, default=512)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--train-size', type=int, default=128)
    parser.add_argument('--val-size', type=int, default=64)
    parser.add_argument('--val-offset', type=int, default=0, help='Сдвиг подвыборки validation в случайной перестановке')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--log-every', type=int, default=8, help='Число батчей между сообщениями')
    args = parser.parse_args()
    if (args.side < 64 or args.side % 64 or args.batch < 2 or args.train_size < args.batch
            or args.train_size % args.batch or min(args.val_size, args.epochs, args.threads, args.log_every) < 1
            or args.val_offset < 0 or not np.isfinite(args.lr_scale) or args.lr_scale <= 0):
        parser.error('Размер должен быть кратен 64, train должен делиться на размер батча, батч от 2')
    if args.evaluate and args.init_weights:
        parser.error('--evaluate и --init-weights нельзя указать вместе')
    if args.architecture != 'unet' and args.pretrained is None:
        parser.error('Для этой архитектуры укажите каталог начальных весов --pretrained')
    run(args)
