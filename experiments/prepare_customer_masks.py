import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from floorplan_geometry import OPENING_TYPES, ROOM, WALL, polygon_region
from predict import PALETTE
from solution import BASELINE, repair_wall_gaps


def color_codes(rgb):
    channels = rgb.astype(np.int32)
    return (channels[..., 0] * 256 + channels[..., 1]) * 256 + channels[..., 2]


COLOR_IDS = np.full(256 ** 3, 255, dtype=np.uint8)
COLOR_IDS[color_codes(PALETTE)] = np.arange(len(PALETTE), dtype=np.uint8)
OPENING_IDS = {kind: class_id for class_id, kind in OPENING_TYPES.items()}


def rasterize_geometry(geometry, shape):
    ids = np.zeros(shape, dtype=np.uint8)
    for room in geometry['rooms']:
        x, y, region = polygon_region(room['polygon'], room['holes'], shape)
        height, width = region.shape
        ids[y:y + height, x:x + width][region] = ROOM
    for wall in geometry['walls']:
        line = np.asarray(wall['geometry']['centerline'], dtype=np.int32)
        width = max(1, round(wall['geometry']['width_px']))
        cv2.polylines(ids, [line], False, WALL, width, lineType=cv2.LINE_8)
    for opening in geometry['openings']:
        points = np.rint(opening['geometry']['polygon']).astype(np.int32)
        cv2.fillPoly(ids, [points], OPENING_IDS[opening['type']], lineType=cv2.LINE_8)
    return ids


def main():
    parser = argparse.ArgumentParser(description='Подготовить стадии raw, clean и vec для eval_s.py')
    parser.add_argument('archive', type=Path, help='ZIP с каталогами masks и geometry')
    parser.add_argument('--out', type=Path, required=True, help='Новый каталог индексных PNG')
    parser.add_argument('--baseline', action='store_true', help='Архив бейзлайна без solution_config.json')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with ZipFile(args.archive) as archive:
        masks = [PurePosixPath(name) for name in archive.namelist()]
        stems = sorted(path.stem for path in masks if path.parent == PurePosixPath('masks') and path.suffix == '.png')
        if not stems or len(stems) != len(set(stems)):
            raise ValueError('Ожидаются уникальные PNG в каталоге masks/')
        config = BASELINE if args.baseline else json.loads(archive.read('solution_config.json'))
        args.out.mkdir(parents=True)
        for index, stem in enumerate(stems, 1):
            with Image.open(BytesIO(archive.read(f'masks/{stem}.png'))) as image:
                raw = COLOR_IDS[color_codes(np.asarray(image.convert('RGB')))]
            geometry = json.loads(archive.read(f'geometry/{stem}.json'))
            if geometry['plan_id'] != stem or raw.shape != (geometry['height'], geometry['width']):
                raise ValueError(f'Размеры маски и геометрии различаются для {stem}')
            if (raw == 255).any():
                raise ValueError(f'Неизвестный цвет в предсказании {stem}')
            clean = repair_wall_gaps(raw)[0] if config['repair_gaps'] else raw
            vec = rasterize_geometry(geometry, raw.shape)
            for stage, ids in (('raw', raw), ('clean', clean), ('vec', vec)):
                path = args.out / f'{stem}_{stage}.png'
                if not cv2.imwrite(str(path), ids, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f'Не удалось сохранить {stem}_{stage}.png')
            if index % 100 == 0 or index == len(stems):
                print(f'{index}/{len(stems)} планов', flush=True)


if __name__ == '__main__':
    main()
