from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from floorplan_geometry import ROOM, WALL, closed_ring, components, min_area, polygon_region, polygonize_room, simple_polygon


def raster_rooms(predictions, shape):
    rooms, repaired = [], []
    invalid = 0
    epsilon = max(0.75, 0.7 * max(shape) / 512)
    for room in predictions:
        points = np.rint(room['polygon']).astype(np.int32)
        if not len(points):
            invalid += 1
            continue
        points = np.clip(points, 0, np.array(shape[::-1]) - 1)
        points = points[np.any(points != np.roll(points, 1, axis=0), axis=1)]
        if simple_polygon(points):
            rooms.append({'polygon': closed_ring(points), 'holes': []})
            continue
        invalid += 1
        if len(points) < 3:
            continue
        x, y, region = polygon_region(points, [], shape)
        count, labels, stats, _ = components(region, connectivity=4)
        if count > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            if stats[largest, cv2.CC_STAT_AREA] >= min_area(shape, 48):
                polygon = polygonize_room(labels == largest, x, y, epsilon)
                if polygon is not None:
                    repaired.append(polygon)
    return rooms, repaired, invalid


@dataclass
class RoomCandidate:
    x: int
    y: int
    region: np.ndarray
    room_support: float
    wall_support: float


def candidate_rooms(geometry, ids, predictions):
    barrier = ((ids >= WALL) & (ids <= 4)).astype(np.uint8)
    for wall in geometry['walls']:
        line = np.asarray(wall['geometry']['centerline'], dtype=np.int32)
        width = max(1, round(wall['geometry']['width_px']))
        cv2.polylines(barrier, [line], False, 1, width)
    distances = cv2.distanceTransform(1 - barrier, cv2.DIST_L2, 5)
    tolerance = max(2, round(5 * max(ids.shape) / 512))
    minimum = min_area(ids.shape, 48)
    kernel = np.ones((3, 3), np.uint8)
    valid, repaired, _ = raster_rooms(predictions, ids.shape)
    candidates = []
    for polygon in [*valid, *repaired]:
        x, y, region = polygon_region(polygon['polygon'], polygon['holes'], ids.shape)
        height, width = region.shape
        tile = np.s_[y:y + height, x:x + width]
        area = int(region.sum())
        if area < minimum:
            continue
        room_support = np.count_nonzero(region & (ids[tile] == ROOM)) / area
        boundary = region & ~cv2.erode(np.pad(region.astype(np.uint8), 1), kernel)[1:-1, 1:-1].astype(bool)
        wall_support = np.count_nonzero(boundary & (distances[tile] <= tolerance)) / max(1, int(boundary.sum()))
        # Отбрасываем контур, внутри которого предсказанная преграда разделяет две крупные области.
        _, _, parts, _ = components(region & (barrier[tile] == 0), connectivity=4)
        if np.count_nonzero(parts[1:, cv2.CC_STAT_AREA] >= max(minimum, 0.20 * area)) >= 2:
            continue
        candidates.append(RoomCandidate(x, y, region, room_support, wall_support))
    candidates.sort(key=lambda item: item.room_support * item.wall_support, reverse=True)
    return candidates


def room_occupancy(rooms, shape):
    occupancy = np.zeros(shape, np.int32)
    areas = [0]
    for index, room in enumerate(rooms, 1):
        x, y, mask = polygon_region(room['polygon'], room['holes'], shape)
        height, width = mask.shape
        occupancy[y:y + height, x:x + width][mask] = index
        areas.append(int(mask.sum()))
    return occupancy, areas


def uncovered_room_area(ids, occupancy):
    # Допуск убирает узкую кайму из-за округления полигонов.
    scale = max(ids.shape) / 512
    radius = max(1, round(2 * scale))
    covered = cv2.dilate((occupancy > 0).astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8))
    _, _, stats, _ = components((ids == ROOM) & (covered == 0), connectivity=4)
    return float(stats[1:, cv2.CC_STAT_AREA].max(initial=0) / scale ** 2)


def select_rooms(candidates, occupancy, occupied_areas, *, min_room, min_wall, max_overlap):
    occupancy = occupancy.copy()
    occupied_areas = list(occupied_areas)
    minimum = min_area(occupancy.shape, 48)
    epsilon = max(0.75, 0.7 * max(occupancy.shape) / 512)
    added = []
    for candidate in candidates:
        if candidate.room_support < min_room or candidate.wall_support < min_wall:
            continue
        x, y, region = candidate.x, candidate.y, candidate.region
        height, width = region.shape
        occupied = occupancy[y:y + height, x:x + width]
        area = int(region.sum())
        intersections = np.bincount(occupied[region], minlength=len(occupied_areas))[1:]
        if (intersections.sum() > max_overlap * area
                or np.any(intersections > max_overlap * np.minimum(area, occupied_areas[1:]))):
            continue
        free = region & (occupied == 0)
        count, labels, stats, _ = components(free, connectivity=4)
        if count <= 1:
            continue
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        remaining = int(stats[largest, cv2.CC_STAT_AREA])
        if remaining < max(minimum, 0.90 * np.count_nonzero(free)):
            continue
        polygon = polygonize_room(labels == largest, x, y, epsilon)
        if polygon is None:
            continue
        added.append({'id': f'room_{len(occupied_areas)}', **polygon})
        occupied[labels == largest] = len(occupied_areas)
        occupied_areas.append(remaining)
    return added


def apply_raster_rooms(geometry, ids, plan_id, settings, load_prediction):
    occupied, areas = room_occupancy(geometry['rooms'], ids.shape)
    threshold = settings.get('trigger_min_area_512', 0)
    uncovered = uncovered_room_area(ids, occupied) if threshold > 0 else None
    called = uncovered is None or uncovered >= threshold
    diagnostics = {'raster2seq_called': called, 'raster_rooms_added': 0}
    if uncovered is not None:
        diagnostics['raster_uncovered_area_512'] = round(uncovered, 2)
    if called:
        prediction = load_prediction()
        if prediction['plan_id'] != plan_id or tuple(prediction['size']) != ids.shape[::-1]:
            raise ValueError('Полигоны Raster2Seq не соответствуют входному плану')
        candidates = candidate_rooms(geometry, ids, prediction['rooms'])
        added = select_rooms(candidates, occupied, areas, **settings['selection'])
        geometry['rooms'].extend(added)
        diagnostics['raster_rooms_added'] = len(added)
    return diagnostics


def raster_prediction(image, root, settings):
    with TemporaryDirectory(prefix='raster_rooms_') as output:
        command = [sys.executable, '-m', 'experiments.run_raster2seq_macos', '--image', str(image.absolute()),
                   '--out', output, '--threads', str(settings['threads'])]
        for key in ('vendor', 'dependencies', 'weights'):
            if key in settings:
                command.extend((f'--{key}', str(root / settings[key])))
        if 'weights_sha256' in settings:
            command.extend(('--weights-sha256', settings['weights_sha256']))
        completed = subprocess.run(command, cwd=root, capture_output=True, text=True)
        if completed.returncode:
            raise RuntimeError(f'Raster2Seq завершился с ошибкой. {completed.stderr.strip()}')
        return json.loads((Path(output) / f'{image.stem}.json').read_text(encoding='utf-8'))
