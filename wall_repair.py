"""Проверка связности после упрощения осей стен и добавления комнат."""

import cv2
import numpy as np

from floorplan_geometry import ROOM, WALL, polygon_region
from wall_diagnostics import wall_issues


def wall_line(wall):
    data = wall['geometry']
    return np.int32(data['centerline']), max(1, round(data['width_px']))


def draw_wall(mask, wall):
    line, width = wall_line(wall)
    cv2.polylines(mask, [line], False, 1, width)


def add_span(geometry, line, width, reason):
    wall = {
        'id': f"wall_{len(geometry['walls']) + 1}",
        'source': reason,
        'geometry': {'centerline': line.tolist(), 'width_px': int(width)},
    }
    geometry['walls'].append(wall)
    return wall


def best_host(opening, lines, boxes, shape):
    """Проверяем площадь пересечения и длину опоры вдоль оси проёма."""
    ends = np.asarray(opening['geometry']['centerline'])
    vector = ends[1] - ends[0]
    length = np.linalg.norm(vector)
    if length < 1 or not len(lines):
        return None
    axis = vector / length
    x, y, region = polygon_region(opening['geometry']['polygon'], [], shape)
    h, w = region.shape
    nearby = np.flatnonzero(
        (boxes[:, 0] < x + w) & (boxes[:, 1] < y + h) & (boxes[:, 2] >= x) & (boxes[:, 3] >= y)
    )
    area = int(region.sum())
    points = np.rint(np.linspace(*ends, max(5, round(length))) - (x, y)).astype(int)
    cols, rows = np.clip(points, 0, [w - 1, h - 1]).T
    band = np.zeros(region.shape, np.uint8)
    best = None
    score = 0
    runner_up = 0
    for i in nearby:
        wall, line, width = lines[i]
        band.fill(0)
        cv2.polylines(band, [line - (x, y)], False, 1, width)
        overlap = np.count_nonzero(region & band) / max(area, 1)
        if overlap < 0.30:
            continue
        support = float(band[rows, cols].mean())
        if support < 0.6:
            continue
        # Широкая поперечная стена может покрывать середину проёма.
        along = (line - ends[0]) @ axis
        # Учитываем только участки оси возле самого проёма, включая повороты.
        vectors = np.diff(line, axis=0)
        parallel = np.abs(vectors @ axis) >= 0.75 * np.linalg.norm(vectors, axis=1)
        low, high = (np.minimum(along[:-1], along[1:]), np.maximum(along[:-1], along[1:]))
        span = np.maximum(0, np.minimum(length, high) - np.maximum(0, low))
        offset = (line - ends[0]) @ [-axis[1], axis[0]]
        local = np.minimum(np.abs(offset[:-1]), np.abs(offset[1:])) <= width / 2 + 2
        if span[parallel & local].sum() < 0.5 * length:
            continue
        rank = overlap + support
        if rank > score:
            runner_up = score
            best, score = wall['id'], rank
        else:
            runner_up = max(runner_up, rank)
    return 'ambiguous' if best and score - runner_up < 0.05 else best


def opening_span(opening, structure, walls):
    """Ищем опоры у торцов. Односторонняя опора требует отдельной проверки."""
    tips = np.asarray(opening['geometry']['centerline'])
    length = np.linalg.norm(tips[1] - tips[0])
    if length < 3:
        return None
    axis = (tips[1] - tips[0]) / length
    polygon = np.float32(opening['geometry']['polygon'])
    thickness = max(1, cv2.contourArea(polygon) / length)
    radius = max(4, min(2.5 * thickness + 2, length * 0.75))
    anchors = []
    normal = np.array([-axis[1], axis[0]])
    for tip, direction in zip(tips, (-axis, axis)):
        x, y = np.maximum(0, np.floor(tip - radius).astype(int))
        tile = np.s_[y : y + int(2 * radius) + 2, x : x + int(2 * radius) + 2]
        points = np.argwhere((structure[tile] == WALL) & (walls[tile] != 0))[:, ::-1] + (x, y)
        delta = points - tip
        along = delta @ direction
        across = np.abs(delta @ normal)
        ok = (along >= -min(0.25 * length, thickness)) & (along <= radius) & (across <= 2 + thickness)
        if ok.any():
            anchors.append(points[np.argmin(np.where(ok, np.abs(along) + 1.5 * across, np.inf))])
        else:
            anchors.append(None)
    if all(point is None for point in anchors):
        return None
    samples = np.linspace(*tips, max(5, round(length)))
    col, row = np.rint(samples).astype(int).T
    # Для одностороннего примыкания требуем опору на границу комнаты.
    if any(point is None for point in anchors):
        if length < 2 * thickness or length < 8:
            return None
        side = normal * (thickness * 0.8 + 1.5)
        edge = np.zeros(len(samples), bool)
        for offset in (-side, side):
            x, y = np.clip(np.rint(samples + offset).astype(int), 0, np.array(structure.shape[::-1]) - 1).T
            edge |= structure[y, x] == ROOM
        supported = next(p for p in anchors if p is not None)
        if edge.mean() < 0.75 or np.min(np.linalg.norm(tips - supported, axis=1)) > thickness:
            return None
        if np.mean(structure[row, col] >= WALL) < 0.80:
            return None
    # Соседние дверь и окно могут лежать на одной оси. Их полигоны сохраняются.
    control = [point if point is not None else tip for point, tip in zip(anchors, tips)]
    inset = max(0.12 * length, (control[0] - tips[0]) @ axis, (tips[1] - control[1]) @ axis)
    line = np.rint([control[0], tips[0] + inset * axis, tips[1] - inset * axis, control[1]]).astype(int)
    line = line[np.r_[True, np.any(np.diff(line, axis=0), axis=1)]]
    if len(line) < 2:
        return None
    width = max(1, round(0.75 * thickness))
    x, y, region = polygon_region(opening['geometry']['polygon'], [], structure.shape)
    band = np.zeros(region.shape, np.uint8)
    cv2.polylines(band, [line - (x, y)], False, 1, width)
    if np.count_nonzero(region & band) < 0.4 * region.sum():
        return None
    source = 'opening' if all(p is not None for p in anchors) else 'single_support'
    return line, width, source


def link_openings(geometry, structure, walls):
    lines, boxes = [], []
    for wall in geometry['walls']:
        line, width = wall_line(wall)
        lines.append((wall, line, width))
        boxes.append([*(line.min(axis=0) - width), *(line.max(axis=0) + width)])
    boxes = np.asarray(boxes)
    pending = []
    for opening in geometry['openings']:
        host = best_host(opening, lines, boxes, structure.shape)
        if host == 'ambiguous':
            opening.update(wall_id=None, attachment='ambiguous')
        elif host:
            opening.update(wall_id=host, attachment='linked')
        else:
            opening.update(wall_id=None, attachment='unconfirmed')
            span = opening_span(opening, structure, walls)
            if span is not None:
                pending.append((opening, span))

    # У соседних окна и двери может быть общая опора. Сначала строим длинные
    # участки с двумя опорами, короткие проверяем на уже построенных стенах.
    def priority(item):
        line, _, source = item[1]
        return source == 'single_support', -np.linalg.norm(line[-1] - line[0])

    added, bounds = [], []
    for opening, (line, width, source) in sorted(pending, key=priority):
        host = best_host(opening, added, np.asarray(bounds), structure.shape)
        if host == 'ambiguous':
            opening.update(wall_id=None, attachment='ambiguous')
            continue
        if host:
            wall = next(w for w, _, _ in added if w['id'] == host)
        else:
            wall = add_span(geometry, line, width, source)
            added.append((wall, line, width))
            bounds.append([*(line.min(axis=0) - width), *(line.max(axis=0) + width)])
        status = 'provisional' if wall['source'] == 'single_support' else 'linked'
        opening.update(wall_id=wall['id'], attachment=status)


def close_contacts(geometry, structure, barrier, missing, limit, reason):
    """Восстанавливаем утраченные при векторизации перемычки между полосами."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(missing)
    kernel = np.ones((3, 3), np.uint8)
    if reason == 'wall_contact':
        distance = cv2.distanceTransform((structure >= WALL).astype(np.uint8), cv2.DIST_L2, 5)
    for index in range(1, count):
        x, y, w, h, _ = stats[index]
        origin = np.maximum([x - 1, y - 1], 0)
        tile = np.s_[origin[1] : y + h + 1, origin[0] : x + w + 1]
        region = np.uint8(labels[tile] == index)
        contact = cv2.dilate(region, kernel) & barrier[tile]
        n, groups = cv2.connectedComponents(contact)
        # Фон и ровно две раздельные области контакта.
        if n != 3:
            continue
        first, last = (np.argwhere(groups == i)[:, ::-1] for i in (1, 2))
        # Не выделяем квадратичный массив для протяжённых границ.
        if len(first) * len(last) > 100000:
            continue
        delta = first[:, None, :] - last[None, :, :]
        distances = np.sum(delta**2, axis=2)
        i, j = np.unravel_index(distances.argmin(), distances.shape)
        a, b = first[i] + origin, last[j] + origin
        length = np.linalg.norm(b - a)
        if length > limit or length < 2:
            continue
        cx, cy = np.rint(np.linspace(a, b, round(length) + 1)[1:-1]).astype(int).T
        if not np.all(missing[cy, cx]) or np.any(barrier[cy, cx]):
            continue
        if reason == 'room_gap':
            width = max(1, round(length / 2))
        else:
            width = max(1, min(round(length), round(np.median(distance[cy, cx]))))
        draw_wall(barrier, add_span(geometry, np.array([a, b]), width, reason))


def exterior_rooms(geometry, barrier):
    """Доступность с края растра при условно закрытых дверях и окнах."""
    free = np.pad(1 - barrier, 1, constant_values=1)
    cv2.floodFill(free, None, (0, 0), 2)
    exterior = free[1:-1, 1:-1] == 2
    result = []
    for room in geometry['rooms']:
        x, y, region = polygon_region(room['polygon'], room['holes'], barrier.shape)
        h, w = region.shape
        fraction = np.count_nonzero(exterior[y : y + h, x : x + w] & region) / max(1, int(region.sum()))
        if fraction > 0.5:
            result.append({'id': room['id'], 'exterior_fraction': round(fraction, 4)})
    return result


def join_ends(geometry, structure, walls):
    """Продлеваем ось к соседней стене, проверяя зазор по исходной маске."""
    gaps, _ = wall_issues(geometry)
    by_id = {w['id']: w for w in geometry['walls']}
    extended = []
    for gap in sorted(gaps, key=lambda g: g['distance_px']):
        first, last = np.rint(gap['segment']).astype(int)
        for key in gap['walls']:
            wall = by_id[key]
            line, width = wall_line(wall)
            if np.array_equal(first, line[-1]):
                line = line[::-1]
            elif not np.array_equal(first, line[0]):
                continue
            # Выход за пределы двух толщин и пересечение с проёмом исключены в wall_issues.
            count = max(3, round(gap['distance_px']) + 1)
            x, y = np.rint(np.linspace(first, last, count)).astype(int).T
            free = walls[y, x] == 0
            if not free.any() or np.any(structure[y, x] >= 3):
                break
            missing = structure[y[free], x[free]]
            tangent = line[0] - line[1]
            step = last - first
            alignment = np.dot(tangent, step) / (np.linalg.norm(tangent) * np.linalg.norm(step))
            if np.mean(missing == WALL) < 0.6:
                if len(missing) > max(2, width * 0.6) or alignment < 0.9:
                    break
            wall['geometry']['centerline'] = [last.tolist(), *line.tolist()]
            draw_wall(walls, wall)
            extended.append({'wall_id': key, 'segment': [first.tolist(), last.tolist()]})
            break
    return extended


def remove_conflicts(geometry, start):
    """Сохраняем старые стены при конфликте с параллельной достройкой."""
    added = {w['id'] for w in geometry['walls'][start:]}
    if not added:
        return False
    _, pairs = wall_issues(geometry)
    rejected = {key for pair in pairs for key in pair['walls'] if key in added}
    if not rejected:
        return False
    geometry['walls'][:] = [w for w in geometry['walls'] if w['id'] not in rejected]
    for opening in geometry['openings']:
        if opening['wall_id'] in rejected:
            opening.update(wall_id=None, attachment='ambiguous')

    return True


def make_barrier(geometry, walls, start):
    barrier = walls.copy()
    for wall in geometry['walls'][start:]:
        draw_wall(barrier, wall)
    for opening in geometry['openings']:
        cv2.fillPoly(barrier, [np.rint(opening['geometry']['polygon']).astype(np.int32)], 1)
    return barrier


def close_room_gaps(geometry, structure, barrier):
    """Проверяем узкие щели у границ помещений, доступных с внешней рамки."""
    outside = {item['id'] for item in exterior_rooms(geometry, barrier)}
    if not outside:
        return
    radius = max(2, round(max(structure.shape) / 160))

    def outlines(ids):
        edge = np.zeros_like(barrier)
        for room in geometry['rooms']:
            if room['id'] in ids:
                cv2.polylines(edge, [np.int32(room['polygon'])], True, 1, 4 * radius)
        return edge

    edge = outlines(outside)
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    closed = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE, kernel)
    near = cv2.dilate(np.uint8(structure == WALL), kernel)
    holes = closed & (1 - barrier) & edge & near & (structure < 3)
    start = len(geometry['walls'])
    trial = barrier.copy()
    close_contacts(geometry, structure, trial, holes, 2 * radius + 1, 'room_gap')
    if len(geometry['walls']) == start:
        return
    fixed = outside - {item['id'] for item in exterior_rooms(geometry, trial)}
    if not fixed:
        del geometry['walls'][start:]
        return
    edge = outlines(fixed)
    additions = geometry['walls'][start:]
    del geometry['walls'][start:]
    for wall in additions:
        line, _ = wall_line(wall)
        x, y = np.rint(line.mean(axis=0)).astype(int)
        if edge[y, x]:
            geometry['walls'].append(wall)
            draw_wall(barrier, wall)


def repair_geometry(geometry, structure):
    """Изменяет итоговую геометрию по предсказанной маске и возвращает отметки для проверки."""
    walls = np.zeros_like(structure)
    for wall in geometry['walls']:
        draw_wall(walls, wall)
    start = len(geometry['walls'])
    extended = join_ends(geometry, structure, walls)
    link_openings(geometry, structure, walls)
    barrier = make_barrier(geometry, walls, start)
    missing = np.uint8((structure == WALL) & (barrier == 0))
    close_contacts(geometry, structure, barrier, missing, max(6, round(max(structure.shape) / 22)), 'wall_contact')
    close_room_gaps(geometry, structure, barrier)
    if remove_conflicts(geometry, start):
        barrier = make_barrier(geometry, walls, start)
    return {
        'extended_walls': extended,
        'repaired_walls': [w['id'] for w in geometry['walls'][start:]],
        'single_support_openings': [o['id'] for o in geometry['openings'] if o['attachment'] == 'provisional'],
        'rooms_open_to_exterior': exterior_rooms(geometry, barrier),
    }
