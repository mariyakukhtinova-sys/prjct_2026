import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import time
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
import numpy as np
from PIL import Image
import torch

from experiments.run_architectures import KERNEL, boundary_counts, boundary_f1, read_mask, split_hash
from experiments.run_geometry import quality, select_plans
from floorplan_geometry import IGNORE, ROOM, WALL
from predict import PALETTE, read_rgb
from solution import BASELINE, FINAL_CONFIG, ROOT, finalize_geometry, geometry_from_mask, load_config, load_models, segment_plan


LABELS = ('background', 'room', 'wall', 'door', 'window')
HISTORICAL_RESULTS = ROOT / 'archive/deliverables/reproduction'
CE = 'models/unet_baseline/baseline_ce.pt'
WEIGHTED = 'models/unet_baseline/baseline_weighted_ce.pt'
PILOT = 'archive/models/door_wall_trial/joint.pt'
FULL = 'archive/models/door_wall_full_train/joint.pt'


def config(name, models, *, flip=False, repair=False):
    return {'name': name, 'models': models, 'horizontal_flip': flip, 'repair_gaps': repair}


SCREEN = (
    BASELINE,
    config('baseline_flip', {WEIGHTED: 1.0}, flip=True),
    config('ce', {CE: 1.0}),
    config('joint_pilot', {PILOT: 1.0}),
    config('joint_full', {FULL: 1.0}),
    config('joint_full_repair', {FULL: 1.0}, repair=True),
    config('ce_full', {CE: 0.50, FULL: 0.50}),
    config('ce_full_flip', {CE: 0.50, FULL: 0.50}, flip=True),
    config('ce_full_repair', {CE: 0.50, FULL: 0.50}, repair=True),
    config('ce_pilot_flip', {CE: 0.50, PILOT: 0.50}, flip=True),
    config('weighted_full_flip', {WEIGHTED: 0.55, FULL: 0.45}, flip=True),
)


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_files(dataset, split):
    paths = sorted((dataset / split / 'images').glob('*.png'))
    masks = {path.name for path in (dataset / split / 'masks').glob('*.png')}
    if not paths or {path.name for path in paths} != masks:
        raise ValueError(f'В {split} должны совпадать имена изображений и масок')
    return paths


def mask_counts(truth, prediction):
    known = truth != IGNORE
    pairs = 5 * truth[known] + prediction[known]
    matrix = np.bincount(pairs, minlength=25).reshape(5, 5)
    valid_edge = cv2.erode(known.astype(np.uint8), KERNEL)
    edges = np.stack([boundary_counts(truth, prediction, label, valid_edge) for label in (ROOM, WALL)])
    return matrix, edges


def mask_summary(matrix, edges):
    correct = matrix.diagonal()
    sizes = matrix.sum(axis=0) + matrix.sum(axis=1)
    iou = correct / (sizes - correct).clip(1)
    f1 = 2 * correct / sizes.clip(1)
    return {'miou4': float(iou[1:].mean()), 'openings_f1': float(f1[3:].mean()),
            'iou': dict(zip(LABELS, iou.tolist())), 'f1': dict(zip(LABELS, f1.tolist())),
            'room_boundary_f1': boundary_f1(edges[0]), 'wall_boundary_f1': boundary_f1(edges[1])}


def geom_summary(counts):
    def ratio(a, b):
        return counts[a] / counts[b] if counts[b] else 0.0

    return {'room_recall': ratio('room_matched', 'room_reference'),
            'room_precision': ratio('room_matched', 'room_predicted'),
            'door_linked_recall': ratio('door_matched_linked', 'door_reference'),
            'window_linked_recall': ratio('window_matched_linked', 'window_reference'),
            'wall_band_iou': ratio('wall_intersection', 'wall_union'), 'counts': dict(counts)}


def case_score(mask, geometry):
    average_boundary = (mask['room_boundary_f1'] + mask['wall_boundary_f1']) / 2
    return (50 * mask['miou4'] + 20 * mask['openings_f1'] + 20 * average_boundary + 10 * geometry['room_recall'])


def archive_result(archive, plan, ids, geometry):
    with BytesIO() as data:
        Image.fromarray(PALETTE[ids]).save(data, format='PNG', compress_level=4)
        archive.writestr(f'masks/{plan}.png', data.getvalue(), compress_type=ZIP_STORED)
    archive.writestr(f'geometry/{plan}.json', json.dumps(geometry, ensure_ascii=False, allow_nan=False) + '\n')


def measure(data, split, paths, configs, *, archive=None, diagnostics=False, cached_raster=None):
    models, side = load_models(configs)
    rows = {item['name']: [] for item in configs}
    accumulators = {item['name']: (np.zeros((5, 5), np.int64), np.zeros((2, 4), np.int64), Counter())
                    for item in configs}
    for index, path in enumerate(paths):
        started = time.perf_counter()
        image = read_rgb(path)
        decode_ms = (time.perf_counter() - started) * 1000
        truth = None
        for item in configs:
            started = time.perf_counter()
            ids, door_scores = segment_plan(image, item, models, side)
            inference_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            geometry, structure, repaired = geometry_from_mask(ids, path.stem, item, door_scores=door_scores)
            cached_raster_ms = 0
            if 'raster_room_fusion' in item:
                from raster_room_fusion import apply_raster_rooms, raster_prediction

                settings = item['raster_room_fusion']

                def load_prediction():
                    nonlocal cached_raster_ms
                    if cached_raster is None:
                        return raster_prediction(path, ROOT, settings)
                    prediction = cached_raster(path)
                    cached_raster_ms = 1000 * prediction['seconds']
                    return prediction

                raster_stats = apply_raster_rooms(geometry, ids, path.stem, settings, load_prediction)
                structure.update({key: value for key, value in raster_stats.items()
                                  if key != 'raster_uncovered_area_512'})
            _, checks = finalize_geometry(geometry, ids, repaired, item)
            structure.update({key: len(entries) for key, entries in checks.items()})
            if diagnostics:
                from wall_diagnostics import wall_issues

                gaps, doubles = wall_issues(geometry)
                structure['gap_candidates'] = len(gaps)
                structure['double_wall_candidates'] = len(doubles)
            geometry_ms = (time.perf_counter() - started) * 1000
            # Эталон используется только после получения результата по исходному изображению.
            if truth is None:
                truth = read_mask(data / split / 'masks' / path.name)
            if ids.shape != truth.shape:
                raise ValueError(f'Размеры маски и изображения различаются: {path.name}')
            matrix, edges = mask_counts(truth, ids)
            geometry_metrics = quality(geometry, ids, truth, added_doors=structure.get('added_doors', 0))
            geometry_metrics.update(structure)
            cm_total, edge_total, objects = accumulators[item['name']]
            cm_total += matrix
            edge_total += edges
            objects.update(geometry_metrics)
            row = {'plan_id': path.stem, 'family': path.stem.rsplit('_', 1)[0],
                   'long_side': max(image.size),
                   'mask': mask_summary(matrix, edges), 'geometry': geometry_metrics,
                   'timing_ms': {'decode': decode_ms, 'inference': inference_ms, 'geometry': geometry_ms},
                   'confusion': matrix.tolist(), 'boundary_counts': edges.tolist()}
            if cached_raster is not None and 'raster_room_fusion' in item:
                row['timing_ms']['raster_cached'] = cached_raster_ms
            rows[item['name']].append(row)
            if archive is not None and item is configs[-1]:
                archive_result(archive, path.stem, ids, geometry)
        if (index + 1) % 25 == 0 or index + 1 == len(paths):
            print(f'{split} · {index + 1}/{len(paths)} планов · вариантов {len(configs)}', flush=True)

    results = {}
    for name, (matrix, edges, objects) in accumulators.items():
        mask, geometry = mask_summary(matrix, edges), geom_summary(objects)
        timings = [row['timing_ms'] for row in rows[name]]
        warmed = timings[min(5, max(0, len(timings) - 1)):]
        total = [sum(t.values()) for t in warmed]
        timing = {key + '_p50': float(np.median([t[key] for t in warmed])) for key in timings[0]}
        timing.update(total_p50=float(np.median(total)), total_p95=float(np.percentile(total, 95)))
        results[name] = {'mask': mask, 'geometry': geometry, 'local_s': case_score(mask, geometry),
                         'timing_ms': timing, 'confusion': matrix.tolist(), 'plans': rows[name]}
        print(f'{name} · S лок. {results[name]["local_s"]:.2f} · mIoU₄ {mask["miou4"]:.4f} · '
              f'комнаты {geometry["room_recall"]:.3f}', flush=True)
    return {'split': split, 'plans': len(paths), 'plan_names_sha256': split_hash(paths), 'configs': configs,
            'hardware': {'platform': platform.platform(), 'torch_threads': torch.get_num_threads(),
                         'opencv_threads': cv2.getNumThreads(), 'torch': str(torch.__version__), 'side': side},
            'results': results}


def run(args):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == 'screen':
        paths = [path for _, _, path in select_plans(args.data, per_group=4, seed=20261220)]
        result = measure(args.data, 'val', paths, SCREEN)
        write_json(args.out / 'validation_screen.json', result)
    elif args.phase == 'validation':
        screen = json.loads((args.out / 'validation_screen.json').read_text(encoding='utf-8'))
        ranked = sorted((item for item in SCREEN if item != BASELINE),
                        key=lambda item: screen['results'][item['name']]['local_s'], reverse=True)
        paths = paired_files(args.data, 'val')
        selected = (BASELINE, *ranked[:2])
        result = measure(args.data, 'val', paths, selected)
        write_json(args.out / 'validation_metrics.json', result)
        best = max(selected[1:], key=lambda item: result['results'][item['name']]['local_s'])
        result_config = {**best, 'weights_sha256': {path: file_hash(ROOT / path) for path in best['models']},
                         'baseline_weights_sha256': {path: file_hash(ROOT / path) for path in BASELINE['models']},
                         'validation_plans_sha256': result['plan_names_sha256']}
        write_json(args.out / FINAL_CONFIG.name, result_config)
        print('Зафиксирована конфигурация', best['name'], flush=True)
    else:
        frozen = args.out / FINAL_CONFIG.name
        final = load_config(frozen)
        for path, digest in {**final['weights_sha256'], **final['baseline_weights_sha256']}.items():
            if file_hash(ROOT / path) != digest:
                raise ValueError(f'Веса изменились после выбора на validation: {path}')
        final_config_hash = file_hash(frozen)
        paths = paired_files(args.data, 'test')
        temporary = args.out / 'test_predictions.zip.tmp'
        with ZipFile(temporary, 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
            result = measure(args.data, 'test', paths, (BASELINE, final), archive=archive, diagnostics=True)
            archive.writestr('solution_config.json', frozen.read_bytes())
        temporary.replace(args.out / 'test_predictions.zip')
        result['solution_config_sha256'] = final_config_hash
        write_json(args.out / 'test_metrics.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Выбор решения по validation и фиксированная проверка на test')
    parser.add_argument('phase', choices=('screen', 'validation', 'test'))
    parser.add_argument('--data', type=Path, default=ROOT / 'src/plans_dataset')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = FINAL_CONFIG.parent if args.phase == 'test' else HISTORICAL_RESULTS
    run(args)
