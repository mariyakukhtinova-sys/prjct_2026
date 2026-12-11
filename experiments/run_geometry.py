import argparse
from collections import Counter
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from floorplan_geometry import IGNORE, OPENING_TYPES, ROOM, WALL, components, min_area, polygon_region, reconstruct_geometry
from predict import load_model, predict_ids, read_rgb


ROOT = Path(__file__).resolve().parents[1]
SEED = 20261210
MATCH_IOU = 0.5


def select_plans(data, *, per_group=1, seed=SEED, exclude=()):
    families = {}
    for path in sorted((data / 'val/images').glob('*.png')):
        if path.name in exclude:
            continue
        family = path.stem.rsplit('_', 1)[0]
        with Image.open(path) as image:
            families.setdefault(family, []).append((max(image.size), path))
    if not families:
        raise ValueError('В каталоге val/images отсутствуют планы')
    rng = np.random.default_rng(seed)
    sample = []
    for family, members in sorted(families.items()):
        ordered = sorted(members)
        for size_group, indices in enumerate(np.array_split(np.arange(len(ordered)), 4), 1):
            if not len(indices):
                continue
            chosen = [rng.choice(indices)] if per_group == 1 else sorted(
                rng.choice(indices, min(per_group, len(indices)), replace=False))
            for index in chosen:
                _, path = ordered[index]
                sample.append((family, size_group, path))
    return sample


def component_regions(truth, class_id):
    connectivity = 4 if class_id == ROOM else 8
    minimum = min_area(truth.shape, 48 if class_id == ROOM else 6)
    _, ids, stats, _ = components(truth == class_id, connectivity=connectivity)
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return ids, stats, keep


def raw_regions(truth, class_id):
    ids, stats, keep = component_regions(truth, class_id)
    for region in np.flatnonzero(keep):
        x, y, w, h, _ = stats[region]
        yield x, y, ids[y:y + h, x:x + w] == region


def match_regions(candidates, reference, valid):
    true_ids, stats, keep = reference
    proposals = []
    predicted = 0
    for candidate, (x, y, pixels) in enumerate(candidates):
        height, width = pixels.shape
        region = np.s_[y:y + height, x:x + width]
        known = pixels & valid[region]
        area = int(known.sum())
        if not area:
            continue
        predicted += 1
        intersections = np.bincount(true_ids[region][known], minlength=len(stats))
        for target in np.flatnonzero((intersections > 0) & keep):
            overlap = intersections[target]
            iou = overlap / (area + stats[target, cv2.CC_STAT_AREA] - overlap)
            if iou >= MATCH_IOU:
                proposals.append((iou, candidate, target))
    assigned, matched_ref = {}, set()
    for _, candidate, target in sorted(proposals, reverse=True):
        if candidate not in assigned and target not in matched_ref:
            assigned[candidate] = target
            matched_ref.add(target)
    return predicted, assigned


def quality(geometry, mask, truth, *, added_doors=0):
    valid = truth != IGNORE
    metrics = {}
    for class_id, name in {ROOM: 'room', **OPENING_TYPES}.items():
        reference = component_regions(truth, class_id)
        _, raw_matches = match_regions(raw_regions(mask, class_id), reference, valid)
        if class_id == ROOM:
            objects = geometry['rooms']
            candidates = [polygon_region(item['polygon'], item['holes'], truth.shape) for item in objects]
        else:
            objects = [item for item in geometry['openings'] if item['type'] == name]
            candidates = [polygon_region(item['geometry']['polygon'], [], truth.shape) for item in objects]
        evaluated, matches = match_regions(candidates, reference, valid)
        raw_targets = set(raw_matches.values())
        geometry_targets = set(matches.values())
        metrics[f'{name}_reference'] = int(reference[2].sum())
        metrics[f'{name}_raw_matches'] = len(raw_matches)
        metrics[f'{name}_raw_only'] = len(raw_targets - geometry_targets)
        metrics[f'{name}_geometry_only'] = len(geometry_targets - raw_targets)
        metrics[f'{name}_predicted'] = evaluated
        metrics[f'{name}_matched'] = len(matches)
        if class_id != ROOM:
            metrics[f'{name}_emitted'] = len(objects)
            metrics[f'{name}_linked'] = sum(item['wall_id'] is not None for item in objects)
            metrics[f'{name}_matched_linked'] = sum(objects[index]['wall_id'] is not None for index in matches)
            metrics[f'{name}_unlinked'] = sum(item['wall_id'] is None for item in objects)
            metrics[f'{name}_ambiguous'] = sum(item['attachment'] == 'ambiguous' for item in objects)
            if name == 'door' and added_doors:
                # Дополнительные двери дописываются в конец списка и уже имеют wall_id.
                metrics['added_doors_matched'] = sum(index >= len(objects) - added_doors for index in matches)

    metrics.update(wall_metrics(geometry, truth))
    return metrics


def wall_metrics(geometry, truth):
    line_raster = np.zeros(truth.shape, np.uint8)
    degrees = Counter()
    for wall in geometry['walls']:
        line = np.asarray(wall['geometry']['centerline'], dtype=np.int32)
        width = max(1, round(wall['geometry']['width_px']))
        cv2.polylines(line_raster, [line], False, 1, width)
        degrees.update((tuple(line[0]), tuple(line[-1])))
    structure = (truth >= WALL) & (truth <= 4)
    estimated = line_raster.astype(bool) & (truth != IGNORE)
    return {'walls': len(geometry['walls']), 'wall_free_ends': sum(degree == 1 for degree in degrees.values()),
            'wall_intersection': int((estimated & structure).sum()), 'wall_union': int((estimated | structure).sum())}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(rows):
    totals = Counter()
    for row in rows:
        totals.update(row['metrics'])
        totals.update(row['diagnostics'])
    summary = {'counts': dict(totals),
               'geometry_p50_ms': float(np.median([row['geometry_ms'] for row in rows])),
               'wall_band_iou': ratio(totals['wall_intersection'], totals['wall_union']),
               'room_exterior_fraction': ratio(totals['room_pixels_to_exterior'], totals['room_pixels'])}
    for name in ('room', *OPENING_TYPES.values()):
        reference = totals[f'{name}_reference']
        matched = totals[f'{name}_matched']
        summary[f'{name}_recall'] = ratio(matched, reference)
        summary[f'{name}_precision'] = ratio(matched, totals[f'{name}_predicted'])
        summary[f'{name}_raw_recall'] = ratio(totals[f'{name}_raw_matches'], reference)
        if name != 'room':
            summary[f'{name}_matched_linked_recall'] = ratio(totals[f'{name}_matched_linked'], reference)
    return summary


def show_geometry(image, geometry):
    color = np.asarray(image).copy()
    layer = color.copy()
    for room in geometry['rooms']:
        x, y, interior = polygon_region(room['polygon'], room['holes'], color.shape[:2])
        height, width = interior.shape
        layer[y:y + height, x:x + width][interior] = (114, 211, 237)
    overlay = cv2.addWeighted(layer, 0.45, color, 0.55, 0)
    width = max(2, round(max(color.shape[:2]) / 450))
    for wall in geometry['walls']:
        path = np.asarray(wall['geometry']['centerline'], dtype=np.int32)
        cv2.polylines(overlay, [path], False, (35, 57, 178), width, cv2.LINE_AA)
    for opening in geometry['openings']:
        polygon = np.rint(opening['geometry']['polygon']).astype(np.int32)
        style = (227, 34, 67) if opening['wall_id'] is None else (23, 151, 67)
        cv2.polylines(overlay, [polygon], True, style, width, cv2.LINE_AA)
    return Image.fromarray(overlay)


def save_examples(out, records):
    room_order = sorted(records, key=lambda item: (item[1]['metrics']['room_matched']
                                                   - item[2]['metrics']['room_matched']), reverse=True)
    opening_order = sorted(records, key=lambda item: sum(item[1]['metrics'][f'{kind}_matched']
                                                        - item[2]['metrics'][f'{kind}_matched']
                                                        for kind in OPENING_TYPES.values()), reverse=True)
    good_order = sorted(records, key=lambda item: item[2]['metrics']['room_matched'], reverse=True)
    used = set()
    examples = {}
    for name, ranking in [('room_loss', room_order), ('opening_loss', opening_order), ('many_rooms', good_order)]:
        record = next((item for item in ranking if item[0] not in used), None)
        if record is None:
            continue
        path, oracle, baseline = record
        used.add(path)
        image = read_rgb(path)
        panels = [image.copy()]
        for result in (oracle, baseline):
            model_geometry = json.loads((out / result['geometry_file']).read_text(encoding='utf-8'))
            panels.append(show_geometry(image, model_geometry))
        for panel in panels:
            panel.thumbnail((490, 560), Image.Resampling.LANCZOS)
        width, height = panels[0].size
        sheet = Image.new('RGB', (3 * width + 16, height), (245, 245, 245))
        for index, panel in enumerate(panels):
            sheet.paste(panel, (index * (width + 8), 0))
        target = f'{name}.png'
        sheet.save(out / target)
        examples[name] = {'plan_id': path.stem, 'image': target}
    return examples


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def run(data, out):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model, side = load_model()
    sample = select_plans(data)
    for source in ('reference', 'unet'):
        (out / source).mkdir(parents=True, exist_ok=True)
    rows = {'reference': [], 'unet': []}
    records = []
    for family, size_group, path in sample:
        image = read_rgb(path)
        with Image.open(data / 'val/masks' / path.name) as target:
            truth = np.array(target)
        if truth.shape != image.size[::-1]:
            raise ValueError(f'Размеры изображения и эталонной маски различаются: {path.name}')
        started = time.perf_counter()
        prediction = predict_ids(model, image, side)
        inference_ms = (time.perf_counter() - started) * 1000
        results = []
        for source, labels in [('reference', truth), ('unet', prediction)]:
            started = time.perf_counter()
            geometry, diagnostics = reconstruct_geometry(labels, path.stem)
            elapsed = (time.perf_counter() - started) * 1000
            filename = f'{source}/{path.stem}.json'
            metrics = quality(geometry, labels, truth)
            write_json(out / filename, geometry)
            result = {'plan_id': path.stem, 'family': family, 'size_group': size_group, 'geometry_ms': elapsed,
                      'inference_ms': inference_ms if source == 'unet' else None, 'metrics': metrics,
                      'diagnostics': diagnostics, 'geometry_file': filename}
            rows[source].append(result)
            results.append(result)
        records.append((path, *results))
        print(f'{path.stem} · помещения {results[0]["metrics"]["room_matched"]}/'
              f'{results[1]["metrics"]["room_matched"]} · геометрия '
              f'{results[0]["geometry_ms"]:.0f}/{results[1]["geometry_ms"]:.0f} мс', flush=True)
    summary = {source: summarize(items) for source, items in rows.items()}
    summary['unet']['inference_p50_ms'] = float(np.median([row['inference_ms'] for row in rows['unet']]))
    summary['unet']['inference_and_geometry_p50_ms'] = float(np.median(
        [row['inference_ms'] + row['geometry_ms'] for row in rows['unet']]))
    examples = save_examples(out, records)
    write_json(out / 'summary.json', {'config': {'seed': SEED, 'match_iou': MATCH_IOU, 'plans': len(sample)},
                                      'summary': summary, 'examples': examples, 'plans': rows})
    print(out / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Проверить геометрию на эталонных и предсказанных масках validation')
    parser.add_argument('--data', type=Path, default=ROOT / 'src/plans_dataset')
    parser.add_argument('--out', type=Path, default=ROOT / 'archive/experiments/geometry_trial')
    args = parser.parse_args()
    run(args.data, args.out)
