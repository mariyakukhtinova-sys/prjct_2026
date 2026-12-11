import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from experiments.run_architectures import (
    KERNEL, TrainingPlans, baseline_definitions, boundary_counts, boundary_f1, normalize, pair_batch, split_hash,
)
from experiments.run_geometry import quality, select_plans, summarize, write_json
from floorplan_geometry import IGNORE, WALL, reconstruct_geometry
from predict import DEFAULT_WEIGHTS, load_model, predict_ids, read_rgb


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261210
SIDE = 512
BATCH = 4
LEARNING_RATE = 0.0003
DOOR = 3
DOOR_WEIGHT = 0.25
THIN_WALL_WEIGHT = 0.20
EDGE_KERNEL = np.ones((3, 3), np.uint8)
REGIMES = {'ce': (False, False), 'door': (True, False), 'thin_wall': (False, True), 'joint': (True, True)}


def thin_axes(labels, radius):
    walls = (labels == WALL).astype(np.uint8)
    distance = cv2.distanceTransform(np.pad(walls, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ridge = distance >= cv2.dilate(distance, EDGE_KERNEL)
    return ridge & (distance > 0) & (distance <= radius)


def thin_training_pixels(labels):
    axis = thin_axes(labels, radius=2 * max(labels.shape) / SIDE).astype(np.uint8)
    return cv2.dilate(axis, EDGE_KERNEL).astype(bool) & (labels == WALL)


def loss_terms(logits, labels, weights, door_term, wall_pixels):
    log_probs = F.log_softmax(logits, dim=1)
    ce = F.nll_loss(log_probs, labels, weight=weights, ignore_index=IGNORE)
    door_loss = logits.new_zeros(())
    wall_loss = logits.new_zeros(())
    if door_term:
        known = labels != IGNORE
        target = labels == DOOR
        predicted = log_probs[:, DOOR].exp()
        true_positive = (predicted * target).sum()
        false_positive = (predicted * (known & ~target)).sum()
        false_negative = ((1 - predicted) * target).sum()
        door_loss = 1 - (true_positive + 1) / (true_positive + 0.65 * false_positive + 0.35 * false_negative + 1)
    if wall_pixels is not None:
        wall_loss = -(log_probs[:, WALL] * wall_pixels).sum() / wall_pixels.sum().clamp_min(1)
    return ce, door_loss, wall_loss


def train_model(regime, dataset, weights, epochs, destination, device='cpu'):
    model, _ = load_model()
    side = dataset.side
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(device)
    layout = torch.contiguous_format if device.type == 'mps' else torch.channels_last
    model.to(device, memory_format=layout)
    weights = weights.to(device)
    if device.type == 'mps':
        # Обратный проход BatchNorm в PyTorch 2.8 на MPS требует непрерывные тензоры.
        def contiguous_gradient(module, inputs, output):
            if output.requires_grad:
                output.register_hook(torch.Tensor.contiguous)

        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.register_forward_pre_hook(lambda module, inputs: (inputs[0].contiguous(),))
                module.register_forward_hook(contiguous_gradient)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=True, collate_fn=pair_batch,
                        generator=torch.Generator().manual_seed(SEED))
    use_door, use_thin = REGIMES[regime]
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        totals = np.zeros(4)
        for step, (images, labels) in enumerate(loader, 1):
            turns = random.randrange(4)
            images = np.rot90(images, turns, axes=(1, 2))
            labels = np.rot90(labels, turns, axes=(1, 2))
            if random.getrandbits(1):
                images, labels = np.flip(images, axis=2), np.flip(labels, axis=2)
            wall_pixels = (torch.from_numpy(np.stack([thin_training_pixels(ids) for ids in labels])).to(device)
                           if use_thin else None)
            inputs = normalize(images, 'unet').to(device, memory_format=layout)
            truth = torch.from_numpy(np.ascontiguousarray(labels)).to(device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            ce, door, wall = loss_terms(model(inputs), truth, weights, use_door, wall_pixels)
            loss = ce + DOOR_WEIGHT * door + THIN_WALL_WEIGHT * wall
            if not torch.isfinite(loss):
                raise RuntimeError(f'Нечисловая потеря, режим {regime}, шаг {step}')
            loss.backward()
            optimizer.step()
            totals += [loss.item(), ce.item(), door.item(), wall.item()]
            if step % 32 == 0 or step == len(loader):
                print(f'{regime} · эпоха {epoch}/{epochs} · шаг {step}/{len(loader)} · '
                      f'CE {totals[1] / step:.4f}', flush=True)
        loss, ce_mean, door_mean, wall_mean = (totals / len(loader)).tolist()
        history.append({'epoch': epoch, 'loss': loss, 'ce': ce_mean, 'door_loss': door_mean,
                        'thin_wall_loss': wall_mean, 'seconds': time.perf_counter() - started})
        temporary = destination.with_suffix('.pt.tmp')
        torch.save({'kind': 'dense', 'side': side, 'state_dict': model.state_dict(), 'regime': regime,
                    'history': history}, temporary)
        temporary.replace(destination)
    return model.to('cpu', memory_format=torch.channels_last).eval(), history


def evaluate_model(model, sample, data, side, *, mask_metrics=False):
    rows = []
    confusion = np.zeros((5, 5), np.int64)
    boundaries = np.zeros((2, 4), np.int64)
    for family, size_group, path in sample:
        image = read_rgb(path)
        with Image.open(data / 'val/masks' / path.name) as source:
            truth = np.array(source)
        if truth.shape != image.size[::-1]:
            raise ValueError(f'Размеры изображения и эталонной маски различаются: {path.name}')
        started = time.perf_counter()
        predicted = predict_ids(model, image, side)
        inference_ms = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        geometry, diagnostics = reconstruct_geometry(predicted, path.stem)
        geometry_ms = (time.perf_counter() - started) * 1000
        metrics = quality(geometry, predicted, truth)
        ridge = thin_axes(truth, radius=2 * max(truth.shape) / side)
        valid = truth != IGNORE
        predicted_door = (predicted == DOOR) & valid
        true_door = truth == DOOR
        if mask_metrics:
            pairs = 5 * truth[valid] + predicted[valid]
            confusion += np.bincount(pairs, minlength=25).reshape(5, 5)
            valid_border = cv2.erode(valid.astype(np.uint8), KERNEL)
            for index, label in enumerate((1, WALL)):
                boundaries[index] += boundary_counts(truth, predicted, label, valid_border)
        metrics.update(thin_pixels=int(ridge.sum()), thin_pixels_correct=int((ridge & (predicted == WALL)).sum()),
                       door_pixels_pred=int(predicted_door.sum()), door_pixels_true=int(true_door.sum()),
                       door_pixels_correct=int((true_door & predicted_door).sum()))
        rows.append({'plan_id': path.stem, 'family': family, 'size_group': size_group, 'metrics': metrics,
                     'diagnostics': diagnostics, 'inference_ms': inference_ms, 'geometry_ms': geometry_ms})
    summary = summarize(rows)
    counts = summary['counts']
    summary.update(thin_wall_recall=counts['thin_pixels_correct'] / max(1, counts['thin_pixels']),
                   door_pixel_precision=counts['door_pixels_correct'] / max(1, counts['door_pixels_pred']),
                   door_pixel_recall=counts['door_pixels_correct'] / max(1, counts['door_pixels_true']),
                   end_to_end_compute_p50_ms=float(np.median([row['inference_ms'] + row['geometry_ms'] for row in rows])))
    if mask_metrics:
        correct = confusion.diagonal()
        support = confusion.sum(axis=0) + confusion.sum(axis=1)
        iou = correct / (support - correct).clip(1)
        f1 = 2 * correct / support.clip(1)
        summary['mask_metrics'] = {'miou4': float(iou[1:].mean()), 'openings_f1': float(f1[3:].mean()),
                                   'room_boundary_f1': boundary_f1(boundaries[0]),
                                   'wall_boundary_f1': boundary_f1(boundaries[1])}
    return summary, rows


def paired_intervals(reference, candidate):
    # Перевыбираем целые планы внутри каждой группы, чтобы сохранить состав выборки.
    rng = np.random.default_rng(SEED)
    families = sorted({row['family'] for row in reference})
    resamples = []
    for family in families:
        indices = [i for i, row in enumerate(reference) if row['family'] == family]
        resamples.append(rng.choice(indices, (2000, len(indices)), replace=True))
    resamples = np.concatenate(resamples, axis=1)
    intervals = {}
    for name, numerator, denominator in (
        ('room_recall', 'room_matched', 'room_reference'),
        ('linked_door_recall', 'door_matched_linked', 'door_reference'),
        ('thin_wall_recall', 'thin_pixels_correct', 'thin_pixels'),
    ):
        delta = np.array([after['metrics'][numerator] - before['metrics'][numerator]
                          for before, after in zip(reference, candidate)])
        support = np.array([row['metrics'][denominator] for row in reference])
        ratios = delta[resamples].sum(axis=1) / support[resamples].sum(axis=1).clip(1)
        intervals[name] = {'delta': float(delta.sum() / max(1, support.sum())),
                           'ci95': np.percentile(ratios, [2.5, 97.5]).tolist()}
    return intervals


def run(args):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    _, excluded_train = baseline_definitions()
    train = sorted(path for path in (args.data / 'train/images').glob('*.png') if path.name not in excluded_train)
    if args.train_size is not None:
        if args.train_size > len(train):
            raise ValueError('Недостаточно изображений train')
        rng = np.random.default_rng(SEED)
        train = [train[i] for i in sorted(rng.choice(len(train), args.train_size, replace=False))]
    if not train or len(train) % BATCH:
        raise ValueError(f'Число планов train должно быть положительным и делиться на {BATCH}')
    first_geometry_sample = {path.name for _, _, path in select_plans(args.data)}
    sample = select_plans(args.data, per_group=args.val_per_group, seed=SEED + 1, exclude=first_geometry_sample)
    validation_paths = [path for _, _, path in sample]
    initial, initial_side = load_model()
    side = args.side
    initial_checkpoint = torch.load(DEFAULT_WEIGHTS, map_location='cpu', weights_only=True)
    weights = torch.tensor(initial_checkpoint['config']['class_weights'], dtype=torch.float32)
    del initial_checkpoint
    compress_cache = len(train) * side * side * 4 > 1024 ** 3
    config = {'training_plans': len(train), 'validation_plans': len(sample), 'epochs': args.epochs,
              'steps_per_epoch': len(train) // BATCH, 'side': side, 'batch': BATCH, 'seed': SEED,
              'validation_seed': SEED + 1, 'initial_weights': str(DEFAULT_WEIGHTS.relative_to(ROOT)),
              'initial_weights_sha256': hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest(),
              'device': args.device,
              'train_families': dict(Counter(path.stem.rsplit('_', 1)[0] for path in train)),
              'validation_families': dict(Counter(family for family, _, _ in sample)),
              'train_sha256': split_hash(train), 'val_sha256': split_hash(validation_paths),
              'excluded_validation_plans': sorted(first_geometry_sample), 'lr': LEARNING_RATE,
              'door_weight': DOOR_WEIGHT, 'thin_wall_weight': THIN_WALL_WEIGHT, 'class_weights': weights.tolist(),
              'compressed_cache': compress_cache}
    results = {}
    dataset = TrainingPlans(train, side, compress_cache=compress_cache)
    regimes = ('baseline', 'joint') if args.joint_only else ('baseline', *REGIMES)
    print(f'Train {len(train)}, validation {len(sample)}, эпох {args.epochs}, модели {", ".join(regimes)}', flush=True)
    for regime in regimes:
        if regime == 'baseline':
            model, history = initial, []
            evaluation_side = initial_side
        else:
            model, history = train_model(regime, dataset, weights, args.epochs, args.out / f'{regime}.pt', args.device)
            evaluation_side = side
        summary, rows = evaluate_model(model, sample, args.data, evaluation_side)
        results[regime] = {'summary': summary, 'training': history, 'plans': rows}
        if regime != 'baseline':
            results[regime]['paired_vs_baseline'] = paired_intervals(results['baseline']['plans'], rows)
        if 'ce' in results and regime in ('door', 'thin_wall', 'joint'):
            results[regime]['paired_vs_ce'] = paired_intervals(results['ce']['plans'], rows)
        report = args.out / 'summary.json'
        temporary = report.with_suffix('.json.tmp')
        write_json(temporary, {'config': config, 'results': results})
        temporary.replace(report)
        counts = summary['counts']
        print(f'{regime} · помещения {counts["room_matched"]}/{counts["room_reference"]} · '
              f'двери с wall_id {counts["door_matched_linked"]}/{counts["door_reference"]} · '
              f'полнота осей тонких стен {summary["thin_wall_recall"]:.3f}', flush=True)


def confirm(args):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    trial = json.loads((args.out / 'summary.json').read_text(encoding='utf-8'))
    previous = set(trial['config']['excluded_validation_plans'])
    previous.update(f'{row["plan_id"]}.png' for row in trial['results']['baseline']['plans'])
    if args.pilot_dir:
        pilot = json.loads((args.pilot_dir / 'confirmation.json').read_text(encoding='utf-8'))
        sample = [(row['family'], row['size_group'], args.data / 'val/images' / f'{row["plan_id"]}.png')
                  for row in pilot['results']['joint']['plans']]
    else:
        sample = select_plans(args.data, per_group=2, seed=SEED + 2, exclude=previous)
    paths = [path for _, _, path in sample]
    results = {}
    checkpoints = [('baseline', DEFAULT_WEIGHTS)]
    if args.pilot_dir:
        checkpoints += [('pilot_joint', args.pilot_dir / 'joint.pt')]
    else:
        checkpoints += [('ce', args.out / 'ce.pt')]
    checkpoints += [('joint', args.out / 'joint.pt')]
    for name, path in checkpoints:
        model, side = load_model(path)
        metrics, rows = evaluate_model(model, sample, args.data, side, mask_metrics=bool(args.pilot_dir))
        results[name] = {'summary': metrics, 'plans': rows}
        if name != 'baseline':
            results[name]['paired_vs_baseline'] = paired_intervals(results['baseline']['plans'], rows)
        if name == 'joint':
            reference = 'pilot_joint' if args.pilot_dir else 'ce'
            results[name][f'paired_vs_{reference}'] = paired_intervals(results[reference]['plans'], rows)
        counts = metrics['counts']
        print(f'{name} · помещения {counts["room_matched"]}/{counts["room_reference"]} · '
              f'двери с wall_id {counts["door_matched_linked"]}/{counts["door_reference"]} · '
              f'полнота осей тонких стен {metrics["thin_wall_recall"]:.3f}', flush=True)
    config = {'seed': SEED + 2, 'validation_plans': len(sample), 'val_sha256': split_hash(paths),
              'excluded_validation_plans': sorted(previous)}
    write_json(args.out / 'confirmation.json', {'config': config, 'results': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Дообучение U-Net с акцентом на двери и тонкие стены')
    parser.add_argument('--data', type=Path, default=ROOT / 'src/plans_dataset')
    parser.add_argument('--out', type=Path, default=ROOT / 'archive/models/door_wall_trial')
    parser.add_argument('--train-size', type=int, default=512)
    parser.add_argument('--side', type=int, default=SIDE, help='Длинная сторона при обучении U-Net')
    parser.add_argument('--full-train', action='store_true', help='Использовать все планы train после исключений')
    parser.add_argument('--joint-only', action='store_true', help='Обучить только совместный режим')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--val-per-group', type=int, default=3)
    parser.add_argument('--confirm', action='store_true', help='Проверить сохранённые модели на новых планах validation')
    parser.add_argument('--pilot-dir', type=Path, help='Сравнить с сохранённой совместной моделью из пилота')
    args = parser.parse_args()
    if args.train_size < BATCH or args.train_size % BATCH or min(args.epochs, args.val_per_group) < 1:
        parser.error(f'Размер train должен делиться на {BATCH}, число эпох и планов на группу положительно')
    if args.side < 64 or args.side % 64:
        parser.error('Длинная сторона должна быть кратна 64')
    if args.full_train:
        args.train_size = None
    if args.confirm:
        confirm(args)
    else:
        run(args)
