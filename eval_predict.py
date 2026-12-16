"""Функция predict для скрипта заказчика eval_s.py.

Повторяет цепочку solve.py и возвращает три стадии в индексах классов 0..4:
raw — маска сегментации, clean — маска после заделки разрывов стен,
vec — растеризованная итоговая геометрия (идёт в зачёт).
Стадии строятся так же, как в experiments/prepare_customer_masks.py,
по которому посчитаны результаты в deliverables/ensemble_768/customer_test_metrics.json.

    python experiments/eval_s.py --images src/plans_dataset/test/images \
        --gt src/plans_dataset/test/masks --predict eval_predict.py --out eval_s_out/ensemble

--ckpt необязателен. Можно передать путь к другой конфигурации решения (JSON)
или слово baseline, чтобы оценить исходную U-Net 512 тем же способом.
Модели загружаются один раз на процесс.
"""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import torch

from experiments.prepare_customer_masks import rasterize_geometry
from predict import read_rgb
from solution import BASELINE, FINAL_CONFIG, finalize_geometry, geometry_from_mask, load_config, load_models, segment_plan


_LOADED = {}


def _resolve_config(ckpt):
    if ckpt is None:
        ckpt = os.environ.get('PLAN_CHECKPOINT_PATH') or FINAL_CONFIG
    if str(ckpt) == 'baseline':
        final = load_config(FINAL_CONFIG)
        return 'baseline', {**BASELINE, 'weights_sha256': final['baseline_weights_sha256']}
    path = Path(ckpt)
    if path.suffix.lower() != '.json':
        raise ValueError(f'--ckpt должен указывать на конфигурацию решения (.json) или быть словом baseline: {ckpt}')
    return str(path.resolve()), load_config(path)


def _pipeline(ckpt):
    key, config = _resolve_config(ckpt)
    if key not in _LOADED:
        torch.set_num_threads(int(os.environ.get('PLAN_TORCH_THREADS', '4')))
        cv2.setNumThreads(1)
        for path, digest in config['weights_sha256'].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Веса не соответствуют конфигурации: {path}')
        models, side = load_models((config,))
        room_model = None
        if 'room_instance' in config:
            from room_instances import load_room_model

            room_model = load_room_model(ROOT / config['room_instance']['weights'])
        _LOADED[key] = config, models, side, room_model
    return _LOADED[key]


def predict(image_path, ckpt=None):
    config, models, side, room_model = _pipeline(ckpt)
    image_path = Path(image_path)
    name = image_path.stem
    image = read_rgb(image_path)
    ids, door_scores = segment_plan(image, config, models, side)
    geometry, _, repaired = geometry_from_mask(ids, name, config, door_scores=door_scores)
    if room_model is not None:
        from room_instances import room_scores, split_room_polygons, wall_ink

        settings = config['room_instance']
        model, room_side = room_model
        geometry['rooms'], _ = split_room_polygons(
            geometry['rooms'], room_scores(model, image, room_side), wall_ink(image),
            seed_threshold=settings['seed_threshold'], boundary_threshold=settings['boundary_threshold'])
    if 'raster_room_fusion' in config:
        from raster_room_fusion import apply_raster_rooms, raster_prediction

        settings = config['raster_room_fusion']
        apply_raster_rooms(geometry, ids, name, settings, lambda: raster_prediction(image_path, ROOT, settings))
    clean, _ = finalize_geometry(geometry, ids, repaired, config)
    return {'raw': ids, 'clean': clean, 'vec': rasterize_geometry(geometry, ids.shape)}
