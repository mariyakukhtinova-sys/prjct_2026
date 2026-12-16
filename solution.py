import json
from pathlib import Path

import cv2
import numpy as np

from door_fusion import add_linked_doors, non_door_score
from floorplan_geometry import WALL, reconstruct_geometry
from predict import grid_logits, load_model, prepare_input, restore_scores


ROOT = Path(__file__).resolve().parent
FINAL_CONFIG = ROOT / 'deliverables/ensemble_768/solution_config.json'
BASELINE = {'name': 'baseline', 'models': {'models/unet_baseline/baseline_weighted_ce.pt': 1.0},
            'horizontal_flip': False, 'repair_gaps': False}


def load_config(path=FINAL_CONFIG):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_models(configs):
    paths = sorted({path for config in configs for weights in (config['models'], config.get('door_models', {}))
                    for path in weights})
    loaded = {path: load_model(ROOT / path) for path in paths}
    sides = {path: side for path, (_, side) in loaded.items()}
    unique_sides = set(sides.values())
    return {path: model for path, (model, _) in loaded.items()}, unique_sides.pop() if len(unique_sides) == 1 else sides


def weighted_grid(weights, models, batch, horizontal_flip, cache):
    scores = []
    for path, weight in weights.items():
        key = (path, horizontal_flip)
        if key not in cache:
            cache[key] = grid_logits(models[path], batch, horizontal_flip)
        scores.append(cache[key] * weight)
    return sum(scores)


def fused_opening_score(primary, donor, weight, class_id):
    def competing_score(scores):
        if class_id == 3:
            return non_door_score(scores)
        return np.maximum(np.maximum(scores[..., 0], scores[..., 1]), np.maximum(scores[..., 2], scores[..., 3]))

    primary_other = competing_score(primary)
    own_margin = primary[..., class_id] - primary_other
    donor_margin = donor[..., class_id] - competing_score(donor)
    return primary_other + (1 - weight) * own_margin + weight * donor_margin


def fuse_door_scores(primary, donor, weight):
    result = primary.copy()
    result[..., 3] = fused_opening_score(primary, donor, weight, 3)
    return result


def segment(image, config, models, side):
    ids, _ = segment_plan(image, config, models, side)
    return ids


def segment_plan(image, config, models, side):
    door_mix = config.get('door_mix', 0)
    window_mix = config.get('window_mix', 0)
    add_doors = 'add_doors_min_margin' in config
    primary = config['models']
    donors = config['door_models'] if door_mix or window_mix or add_doors else {}
    flip = config['horizontal_flip']
    donor_flip = config.get('door_horizontal_flip', flip)
    batches = {}
    cache = {}

    def scores_for(weights, horizontal_flip):
        groups = {}
        for path, weight in weights.items():
            resolution = side[path] if isinstance(side, dict) else side
            groups.setdefault(resolution, {})[path] = weight
        restored = None
        # Смешиваем оценки разных размеров после возврата в исходные координаты.
        for resolution, group in groups.items():
            if resolution not in batches:
                batches[resolution] = prepare_input(image, resolution)
            batch, resized = batches[resolution]
            scores = restore_scores(weighted_grid(group, models, batch, horizontal_flip, cache), resized, image.size)
            if restored is None:
                restored = scores
            else:
                restored += scores
        return restored

    primary_scores = scores_for(primary, flip)
    if not (door_mix or window_mix or add_doors):
        return primary_scores.argmax(axis=2).astype(np.uint8), None
    door_scores = scores_for(donors, donor_flip)
    if not (door_mix or window_mix):
        return primary_scores.argmax(axis=2).astype(np.uint8), door_scores
    scores = fuse_door_scores(primary_scores, door_scores, door_mix) if door_mix else primary_scores.copy()
    if window_mix:
        scores[..., 4] = fused_opening_score(primary_scores, door_scores, window_mix, 4)
    return scores.argmax(axis=2).astype(np.uint8), door_scores if add_doors else None


def repair_wall_gaps(ids):
    # Закрываем только короткие зазоры между участками стен в одном направлении.
    radius = max(1, min(3, round(max(ids.shape) / 650)))
    size = 2 * radius + 1
    diagonal = np.eye(size, dtype=np.uint8)
    kernels = (np.ones((1, size), np.uint8), np.ones((size, 1), np.uint8), diagonal, diagonal[:, ::-1])
    walls = (ids == WALL).astype(np.uint8)
    closed = np.zeros_like(walls)
    for kernel in kernels:
        cv2.bitwise_or(closed, cv2.morphologyEx(walls, cv2.MORPH_CLOSE, kernel), dst=closed)
    openings = cv2.dilate(((ids == 3) | (ids == 4)).astype(np.uint8), np.ones((3, 3), np.uint8))
    repairs = (closed != 0) & (walls == 0) & (openings == 0) & (ids <= 1)
    # В рамке продолжение стены снаружи изображения неизвестно.
    repairs[:radius] = repairs[-radius:] = False
    repairs[:, :radius] = repairs[:, -radius:] = False
    result = ids.copy()
    result[repairs] = WALL
    return result, repairs


def geometry_from_mask(ids, plan_id, config, *, door_scores=None):
    if config['repair_gaps']:
        structure, repaired = repair_wall_gaps(ids)
    else:
        structure, repaired = ids, None
    geometry, diagnostics = reconstruct_geometry(structure, plan_id, door_shape=config.get('door_shape', 'rectangle'),
                                                 window_shape=config.get('window_shape', 'rectangle'))
    diagnostics['repaired_wall_pixels'] = int(repaired.sum()) if repaired is not None else 0
    if 'add_doors_min_margin' in config:
        if door_scores is None or door_scores.shape != (*ids.shape, 5):
            raise ValueError('Оценки классов для добавления дверей должны совпадать с сеткой маски')
        diagnostics['added_doors'] = add_linked_doors(geometry, door_scores, config['add_doors_min_margin'])
    return geometry, diagnostics, repaired


def finalize_geometry(geometry, ids, repaired, config):
    """Проверить все комнаты после добавления полигонов Raster2Seq и вернуть стадию clean."""
    clean = ids
    if repaired is not None:
        clean = ids.copy()
        clean[repaired] = WALL
    if not config.get('repair_geometry'):
        return clean, {}
    from wall_repair import repair_geometry

    return clean, repair_geometry(geometry, clean)
