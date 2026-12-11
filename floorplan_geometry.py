from dataclasses import dataclass

import cv2
import numpy as np


ROOM = 1
WALL = 2
OPENING_TYPES = {3: 'door', 4: 'window'}
IGNORE = 255
MIN_ROOM_COVERAGE = 0.55
ORTHOGONAL = ((1, 0), (-1, 0), (0, 1), (0, -1))
DIAGONAL = ((1, 1), (1, -1), (-1, 1), (-1, -1))


@dataclass
class Opening:
    kind: str
    center: np.ndarray
    axis: np.ndarray
    length: float
    width: float
    polygon: list
    bridge: bool = False


def min_area(shape, area_at_512):
    return max(4, round(area_at_512 * (max(shape) / 512) ** 2))


def components(binary, connectivity=8):
    return cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=connectivity)


def closed_ring(points):
    return [*points.tolist(), points[0].tolist()]


def polygon_region(polygon, holes, shape):
    points = np.rint(polygon).astype(np.int32)
    points = np.clip(points, 0, np.array(shape[::-1]) - 1)
    origin = points.min(axis=0)
    width, height = points.max(axis=0) - origin + 1
    raster = np.zeros((height, width), np.uint8)
    cv2.fillPoly(raster, [points - origin], 1)
    for hole in holes:
        cv2.fillPoly(raster, [np.rint(hole).astype(np.int32) - origin], 0)
    return origin[0], origin[1], raster.astype(bool)


def segments_intersect(a, b, c, d):
    bbox = ((np.maximum(a, b) >= np.minimum(c, d)) & (np.maximum(c, d) >= np.minimum(a, b))).all(axis=1)
    a, b, c, d = a[bbox], b[bbox], c[bbox], d[bbox]

    def side(start, end, point):
        vector = (end - start).astype(np.int64)
        offset = (point - start).astype(np.int64)
        return np.sign(vector[:, 0] * offset[:, 1] - vector[:, 1] * offset[:, 0])

    return np.any((side(a, b, c) * side(a, b, d) <= 0) & (side(c, d, a) * side(c, d, b) <= 0))


def simple_polygon(points):
    if len(points) < 3 or len(np.unique(points, axis=0)) != len(points):
        return False
    if cv2.contourArea(points) == 0:
        return False

    # Соседние рёбра имеют общую вершину. Проверяем пересечения остальных пар.
    other, first = np.triu_indices(len(points), k=2)
    keep = (other != 0) | (first != len(points) - 1)
    other, first = other[keep], first[keep]
    ends = np.roll(points, -1, axis=0)
    return not segments_intersect(points[other], ends[other], points[first], ends[first])


def rings_intersect(first, second):
    left = np.repeat(first, len(second), axis=0)
    left_end = np.repeat(np.roll(first, -1, axis=0), len(second), axis=0)
    right = np.tile(second, (len(first), 1))
    right_end = np.tile(np.roll(second, -1, axis=0), (len(first), 1))
    return segments_intersect(left, left_end, right, right_end)


def contains_point(polygon, point):
    return cv2.pointPolygonTest(polygon, tuple(map(float, point)), False) == 1


def room_regions(labels):
    barrier = (labels >= WALL) & (labels <= 4)
    # Пустая рамка соединяет внешние области вдоль всех границ изображения.
    free = np.pad(~barrier, 1, constant_values=True)
    count, free_ids, stats, _ = components(free, connectivity=4)
    exterior_id = free_ids[0, 0]
    room_pixels = np.pad(labels == ROOM, 1)
    votes = np.bincount(free_ids[room_pixels], minlength=count)
    # Карта ID уже без рамки. Координаты прямоугольников в stats включают рамку.
    return free_ids[1:-1, 1:-1], stats, votes, exterior_id


def room_polygons(labels):
    free_ids, stats, votes, exterior_id = room_regions(labels)
    rooms = []
    epsilon = max(0.75, 0.7 * max(labels.shape) / 512)
    area_limit = min_area(labels.shape, 48)
    closed_candidates = 0
    invalid = 0
    for region in range(1, len(stats)):
        x, y, width, height, area = stats[region]
        if region == exterior_id or area < area_limit or votes[region] < MIN_ROOM_COVERAGE * area:
            continue
        closed_candidates += 1
        crop = (free_ids[y - 1:y + height - 1, x - 1:x + width - 1] == region).astype(np.uint8)
        polygon = polygonize_room(crop, x - 1, y - 1, epsilon)
        if polygon is not None:
            rooms.append({'id': f'room_{len(rooms) + 1}', **polygon})
        else:
            invalid += 1
    return rooms, {'closed_room_candidates': closed_candidates, 'invalid_room_polygons': invalid,
                   'room_pixels_to_exterior': int(votes[exterior_id]), 'room_pixels': int(votes.sum())}


def polygonize_room(crop, x, y, epsilon):
    contours, hierarchy = cv2.findContours(crop.astype(np.uint8, copy=False), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    parents = hierarchy[0, :, 3]
    outlines = np.flatnonzero(parents == -1)
    if len(outlines) != 1:
        return None
    outline = outlines[0]
    offset = np.array([x, y], dtype=np.int32)
    # При самокасаниях пробуем более сглаженный контур и проверяем отверстия.
    for tolerance in (epsilon, 2 * epsilon, 3 * epsilon):
        outer = cv2.approxPolyDP(contours[outline], tolerance, True).reshape(-1, 2)
        if not simple_polygon(outer):
            continue
        holes = []
        for index in np.flatnonzero(parents == outline):
            hole = cv2.approxPolyDP(contours[index], tolerance, True).reshape(-1, 2)
            if len(hole) < 3 or cv2.contourArea(hole) == 0:
                continue
            if not simple_polygon(hole) or not contains_point(outer, hole[0]) or rings_intersect(outer, hole):
                break
            if any(rings_intersect(existing, hole) or contains_point(existing, hole[0])
                   or contains_point(hole, existing[0]) for existing in holes):
                break
            holes.append(hole)
        else:
            region_area = cv2.contourArea(outer) - sum(cv2.contourArea(hole) for hole in holes)
            if region_area > 0:
                return {'polygon': closed_ring(outer + offset), 'holes': [closed_ring(hole + offset) for hole in holes],
                        'area_px2': round(region_area, 2)}
    return None


def opening_outline(crop, x, y):
    contours, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return None
    for tolerance in (0.50, 0.85, 1.20):
        points = cv2.approxPolyDP(contours[0], tolerance, True).reshape(-1, 2)
        if simple_polygon(points):
            return closed_ring(points + np.array([x, y]))
    return None


def opening_components(labels, door_shape='rectangle', *, window_shape='rectangle', class_ids=tuple(OPENING_TYPES)):
    walls = labels == WALL
    from_wall = cv2.distanceTransform((~walls).astype(np.uint8), cv2.DIST_L2, 5)
    openings = []
    bridge_mask = np.zeros(labels.shape, bool)
    area_limit = min_area(labels.shape, 6)
    for class_id in class_ids:
        kind = OPENING_TYPES[class_id]
        shape = door_shape if kind == 'door' else window_shape
        count, ids, stats, _ = components(labels == class_id)
        for component in range(1, count):
            x, y, width, height, area = stats[component]
            if area < area_limit:
                continue
            crop = ids[y:y + height, x:x + width] == component
            rows, columns = np.where(crop)
            points = np.column_stack((columns + x, rows + y)).astype(np.float32)
            center, (length, breadth), angle = cv2.minAreaRect(points)
            if length < breadth:
                length, breadth = breadth, length
                angle += 90
            angle_rad = np.deg2rad(angle)
            axis = np.array([np.cos(angle_rad), np.sin(angle_rad)])
            center = np.array(center)
            half_length = (length + 1) / 2
            estimated_width = breadth + 1
            half_breadth = estimated_width / 2
            helper = np.array([-axis[1], axis[0]])
            corners = np.array([center + sign_a * half_length * axis + sign_b * half_breadth * helper
                                for sign_a, sign_b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            corners = np.clip(corners, 0, np.array(labels.shape[::-1]) - 1).round(2)
            polygon = closed_ring(corners)
            rectangularity = area / ((length + 1) * (breadth + 1))
            if shape == 'contour' or (shape == 'hybrid' and rectangularity < 0.85):
                outline = opening_outline(crop, x, y)
                if outline is not None:
                    polygon = outline

            tips = (center + np.array([[-1], [1]]) * (half_length + 1) * axis).round().astype(int)
            tips = np.clip(tips, 0, np.array(labels.shape[::-1]) - 1)
            tip_distances = from_wall[tips[:, 1], tips[:, 0]]
            bridge = bool(np.all(tip_distances <= max(2, 0.6 * estimated_width)))
            if bridge:
                bridge_mask[y:y + height, x:x + width] |= crop
            openings.append(Opening(kind, center, axis, length + 1, estimated_width, polygon, bridge))
    return openings, bridge_mask


def thin(binary):
    # Истончение Чжанга — Суня. Нулевая рамка защищает структуру у края растра.
    pixels = np.pad(binary, 1)
    inside = pixels[1:-1, 1:-1]
    while True:
        changed = False
        for second_pass in (False, True):
            around = (pixels[:-2, 1:-1], pixels[:-2, 2:], pixels[1:-1, 2:], pixels[2:, 2:],
                      pixels[2:, 1:-1], pixels[2:, :-2], pixels[1:-1, :-2], pixels[:-2, :-2])
            count = np.zeros_like(inside, dtype=np.uint8)
            changes = np.zeros_like(count)
            for index, neighbor in enumerate(around):
                count += neighbor
                changes += (~neighbor & around[(index + 1) % 8])
            north, east, south, west = around[::2]
            first_triplet = north & east & (west if second_pass else south)
            second_triplet = (north if second_pass else east) & south & west
            drop = inside & (count >= 2) & (count <= 6) & (changes == 1) & ~first_triplet & ~second_triplet
            if drop.any():
                inside[drop] = False
                changed = True
        if not changed:
            return inside


def wall_paths(skeleton):
    pixels = {(x, y) for y, x in zip(*np.nonzero(skeleton))}
    neighbors = {}
    for x, y in pixels:
        adjacent = [(x + dx, y + dy) for dx, dy in ORTHOGONAL if (x + dx, y + dy) in pixels]
        for dx, dy in DIAGONAL:
            # Если ортогональный путь уже есть, диагональ создаст ложное ответвление.
            if (x + dx, y + dy) in pixels and (x + dx, y) not in pixels and (x, y + dy) not in pixels:
                adjacent.append((x + dx, y + dy))
        neighbors[(x, y)] = adjacent

    nodes = sorted((p for p in pixels if len(neighbors[p]) != 2))
    rest = sorted(pixels.difference(nodes))
    used = set()
    for start in (*nodes, *rest):
        for next_point in neighbors[start]:
            if (start, next_point) in used:
                continue
            path = [start, next_point]
            used.add((start, next_point))
            used.add((next_point, start))
            while path[-1] != start and len(neighbors[path[-1]]) == 2:
                previous, current = path[-2:]
                first, second = neighbors[current]
                following = second if first == previous else first
                used.add((current, following))
                used.add((following, current))
                path.append(following)
            terminal = len(neighbors[path[0]]) == 1 or len(neighbors[path[-1]]) == 1
            yield np.asarray(path, dtype=np.int32), terminal


def wall_geometry(labels, bridges):
    bed = (labels == WALL) | bridges
    if not bed.any():
        return []
    x, y, width, height = cv2.boundingRect(bed.astype(np.uint8))
    crop = bed[y:y + height, x:x + width]
    distance = cv2.distanceTransform(np.pad(crop.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    walls = []
    for path, terminal in wall_paths(thin(crop)):
        thickness = max(1.0, 2 * float(np.median(distance[path[:, 1], path[:, 0]])) - 1)
        loop = np.array_equal(path[0], path[-1])
        length = cv2.arcLength(path, False)
        if terminal and length < max(3, 0.55 * thickness):
            continue
        epsilon = min(2.5, max(0.75, thickness * 0.15))
        centerline = cv2.approxPolyDP(path[:-1] if loop else path, epsilon, loop).reshape(-1, 2)
        if len(centerline) < (3 if loop else 2):
            centerline = (path[:-1] if loop else path).copy()
        centerline += np.array([x, y], dtype=np.int32)
        coords = closed_ring(centerline) if loop else centerline.tolist()
        walls.append({'id': f'wall_{len(walls) + 1}',
                      'geometry': {'centerline': coords, 'width_px': round(thickness, 2)}})
    return walls


def attach_openings(openings, walls, shape):
    starts, ends, widths, ids = [], [], [], []
    for wall in walls:
        geometry = wall['geometry']
        for start, end in zip(geometry['centerline'], geometry['centerline'][1:]):
            if start != end:
                starts.append(start)
                ends.append(end)
                widths.append(geometry['width_px'])
                ids.append(wall['id'])
    if starts:
        starts = np.array(starts, dtype=float)
        vectors = np.array(ends, dtype=float) - starts
        lengths = np.linalg.norm(vectors, axis=1)
        directions = vectors / lengths[:, None]
        widths = np.asarray(widths)

    attached = []
    bounds = np.array(shape[::-1]) - 1
    for index, opening in enumerate(openings, 1):
        status, wall_id = 'no_wall', None
        if ids:
            projected = np.clip(((opening.center - starts) * directions).sum(axis=1), 0, lengths)
            feet = starts + projected[:, None] * directions
            distances = np.linalg.norm(feet - opening.center, axis=1)
            alignment = np.abs(directions @ opening.axis)
            elongated = opening.length >= 1.5 * opening.width
            tolerance = 2 + 0.6 * (widths + opening.width)
            eligible = distances <= tolerance
            if elongated:
                eligible &= alignment >= 0.87
            candidates = np.flatnonzero(eligible)
            if candidates.size:
                penalty = (1 - alignment) * opening.width if elongated else np.zeros_like(alignment)
                scores = distances + penalty
                best = candidates[np.argmin(scores[candidates])]
                alternatives = [candidate for candidate in candidates
                                if ids[candidate] != ids[best] and scores[candidate] <= scores[best] + 1.0
                                and np.linalg.norm(feet[candidate] - feet[best]) > max(2, opening.width / 2)]
                if alternatives:
                    status = 'ambiguous'
                else:
                    status, wall_id = 'linked', ids[best]

        endpoints = opening.center + np.array([[-1], [1]]) * (opening.length / 2) * opening.axis
        attached.append({'id': f'opening_{index}', 'type': opening.kind,
                         'geometry': {'polygon': opening.polygon,
                                      'centerline': np.clip(endpoints, 0, bounds).round(2).tolist()},
                         'wall_id': wall_id, 'attachment': status})
    return attached


def reconstruct_geometry(labels, plan_id, *, door_shape='rectangle', window_shape='rectangle'):
    """Восстановить геометрию из индексной маски в системе координат исходного растра."""
    if labels.ndim != 2 or labels.size == 0 or not np.isin(labels, [0, 1, 2, 3, 4, IGNORE]).all():
        raise ValueError('Ожидается двумерная индексная маска с ID 0–4 и необязательным 255')
    if not {door_shape, window_shape} <= {'rectangle', 'contour', 'hybrid'}:
        raise ValueError(f'Неизвестный способ построения проёмов: {door_shape}, {window_shape}')
    rooms, diagnostics = room_polygons(labels)
    openings, bridges = opening_components(labels, door_shape, window_shape=window_shape)
    walls = wall_geometry(labels, bridges)
    geometry = {'plan_id': plan_id, 'width': labels.shape[1], 'height': labels.shape[0],
                'rooms': rooms, 'walls': walls, 'openings': attach_openings(openings, walls, labels.shape)}
    diagnostics['openings_used_in_wall_axes'] = sum(item.bridge for item in openings)
    return geometry, diagnostics
