import argparse
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image
import torch

from predict import PALETTE, read_rgb
from solution import FINAL_CONFIG, ROOT, finalize_geometry, geometry_from_mask, load_config, load_models, segment_plan
from wall_diagnostics import overlay, wall_issues


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def write_png(path, image):
    temporary = path.with_suffix(path.suffix + '.tmp')
    image.save(temporary, format='PNG')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description='Восстановить маску и геометрию по растровому плану')
    parser.add_argument('image', type=Path, help='Входной PNG или JPEG')
    parser.add_argument('--out', type=Path, default=Path('output'), help='Каталог результатов')
    parser.add_argument('--config', type=Path, default=FINAL_CONFIG, help='Конфигурация решения')
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f'Входной файл не найден: {args.image}')

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    config = load_config(args.config)
    for path, digest in config['weights_sha256'].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Веса не соответствуют конфигурации: {path}')
    models, side = load_models((config,))
    image = read_rgb(args.image)
    ids, door_scores = segment_plan(image, config, models, side)
    name = args.image.stem
    geometry, diagnostics, repaired = geometry_from_mask(ids, name, config, door_scores=door_scores)
    if 'room_instance' in config:
        from room_instances import load_room_model, room_scores, split_room_polygons, wall_ink

        settings = config['room_instance']
        room_model, room_side = load_room_model(ROOT / settings['weights'])
        geometry['rooms'], diagnostics['split_rooms'] = split_room_polygons(
            geometry['rooms'], room_scores(room_model, image, room_side), wall_ink(image),
            seed_threshold=settings['seed_threshold'], boundary_threshold=settings['boundary_threshold'])
    if 'raster_room_fusion' in config:
        from raster_room_fusion import apply_raster_rooms, raster_prediction

        settings = config['raster_room_fusion']
        diagnostics.update(apply_raster_rooms(geometry, ids, name, settings,
                                              lambda: raster_prediction(args.image, ROOT, settings)))
    _, checks = finalize_geometry(geometry, ids, repaired, config)
    diagnostics.update(checks)
    gaps, doubles = wall_issues(geometry)
    review = {**diagnostics, 'gap_candidates': gaps, 'double_wall_candidates': doubles,
              'unlinked_openings': [opening['id'] for opening in geometry['openings'] if opening['wall_id'] is None]}

    args.out.mkdir(parents=True, exist_ok=True)
    mask = args.out / f'{name}_mask.png'
    contour = args.out / f'{name}_geometry.json'
    preview = args.out / f'{name}_overlay.png'
    issues = args.out / f'{name}_review.json'
    if args.image.resolve() in {path.resolve() for path in (mask, contour, preview, issues)}:
        parser.error('Файлы выходных данных должны отличаться от исходного изображения')
    write_png(mask, Image.fromarray(PALETTE[ids]))
    write_json(contour, geometry)
    write_png(preview, overlay(image, geometry, gaps, doubles, repaired, checks))
    write_json(issues, review)
    for path in (mask, contour, preview, issues):
        print(path)


if __name__ == '__main__':
    main()
