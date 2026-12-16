from collections import Counter

import cv2
import numpy as np
from PIL import Image


def wall_segments(walls):
    segments, widths, owners = [], [], []
    for wall in walls:
        line = wall['geometry']['centerline']
        for start, end in zip(line, line[1:]):
            if start != end:
                segments.append((start, end))
                widths.append(wall['geometry']['width_px'])
                owners.append(wall['id'])
    return np.asarray(segments, dtype=float), np.asarray(widths), np.asarray(owners)


def gap_candidates(geometry, starts, lengths, directions, owners):
    walls = geometry['walls']
    degrees = Counter(tuple(point) for wall in walls for point in
                      (wall['geometry']['centerline'][0], wall['geometry']['centerline'][-1]))
    openings = np.zeros((geometry['height'], geometry['width']), np.uint8)
    for opening in geometry['openings']:
        polygon = np.rint(opening['geometry']['polygon']).astype(np.int32)
        cv2.fillPoly(openings, [polygon], 1)
    # Если полосы стен уже соприкасаются, расстояние между их осями не означает разрыв.
    footprint = np.zeros_like(openings)
    for wall in walls:
        line = np.int32(wall['geometry']['centerline'])
        cv2.polylines(footprint, [line], False, 1, max(1, round(wall['geometry']['width_px'])))
    best = {}
    for wall in walls:
        line = np.asarray(wall['geometry']['centerline'], dtype=float)
        thickness = wall['geometry']['width_px']
        for endpoint, neighbor in ((line[0], line[1]), (line[-1], line[-2])):
            if degrees[tuple(endpoint)] != 1:
                continue
            tangent = endpoint - neighbor
            norm = np.linalg.norm(tangent)
            if norm == 0:
                continue
            relative = endpoint - starts
            along = np.clip((relative * directions).sum(axis=1), 0, lengths)
            projections = starts + directions * along[:, None]
            gaps = projections - endpoint
            distances = np.linalg.norm(gaps, axis=1)
            forward = gaps @ (tangent / norm)
            candidates = np.flatnonzero((owners != wall['id']) & (distances >= 1.5)
                                        & (distances <= 2 * thickness) & (forward >= 0.65 * distances))
            for index in candidates[np.argsort(distances[candidates])]:
                end = projections[index]
                samples = np.rint(np.linspace(endpoint, end, max(2, int(np.ceil(distances[index])) + 1))).astype(int)
                if openings[samples[:, 1], samples[:, 0]].any() or footprint[samples[:, 1], samples[:, 0]].all():
                    continue
                pair = tuple(sorted((wall['id'], str(owners[index]))))
                if pair not in best or distances[index] < best[pair]['distance_px']:
                    best[pair] = {'walls': list(pair), 'segment': [endpoint.tolist(), end.round(2).tolist()],
                                  'distance_px': float(round(distances[index], 2))}
                break
    return list(best.values())


def double_candidates(starts, vectors, lengths, directions, widths, owners):
    use = lengths >= np.maximum(8, 2 * widths)
    starts, vectors, lengths = starts[use], vectors[use], lengths[use]
    directions, widths, owners = directions[use], widths[use], owners[use]
    ends = starts + vectors
    centers = starts + 0.5 * vectors
    best = {}
    for index in range(len(starts) - 1):
        rest = slice(index + 1, None)
        tangent = directions[index]
        normal = np.array((-tangent[1], tangent[0]))
        separation = np.abs((centers[rest] - starts[index]) @ normal)
        first = (starts[rest] - starts[index]) @ tangent
        last = (ends[rest] - starts[index]) @ tangent
        overlap = np.minimum(np.maximum(first, last), lengths[index]) - np.maximum(np.minimum(first, last), 0)
        fraction = overlap / np.minimum(lengths[index], lengths[rest])
        parallel = np.abs(directions[rest] @ tangent) >= 0.985
        near = (separation >= 1.5) & (separation < (widths[index] + widths[rest]) / 2)
        candidates = np.flatnonzero(parallel & near & (fraction > 0.5) & (owners[rest] != owners[index]))
        for local in candidates:
            other = index + 1 + local
            pair = tuple(sorted((str(owners[index]), str(owners[other]))))
            if pair not in best or fraction[local] > best[pair]['overlap_fraction']:
                best[pair] = {'walls': list(pair), 'segments': [[starts[index].tolist(), ends[index].tolist()],
                                                               [starts[other].tolist(), ends[other].tolist()]],
                              'separation_px': float(round(separation[local], 2)),
                              'overlap_fraction': float(round(fraction[local], 3))}
    return list(best.values())


def wall_issues(geometry):
    """Найти участки для ручной проверки по геометрическим признакам."""
    segments, widths, owners = wall_segments(geometry['walls'])
    if not len(segments):
        return [], []
    starts = segments[:, 0]
    vectors = segments[:, 1] - starts
    lengths = np.linalg.norm(vectors, axis=1)
    directions = vectors / lengths[:, None]
    return (gap_candidates(geometry, starts, lengths, directions, owners),
            double_candidates(starts, vectors, lengths, directions, widths, owners))


def overlay(image, geometry, gaps, doubles, repaired=None, checks=None):
    origin = np.asarray(image).copy()
    room_mask = np.zeros(origin.shape[:2], np.uint8)
    for room in geometry['rooms']:
        outer = np.asarray(room['polygon'], dtype=np.int32)
        offset = outer.min(axis=0)
        width, height = outer.max(axis=0) - offset + 1
        region = np.zeros((height, width), np.uint8)
        cv2.fillPoly(region, [outer - offset], 1)
        for hole in room['holes']:
            cv2.fillPoly(region, [np.asarray(hole, dtype=np.int32) - offset], 0)
        x, y = offset
        room_mask[y:y + height, x:x + width] |= region
    layer = origin.copy()
    layer[room_mask != 0] = (114, 211, 237)
    view = cv2.addWeighted(layer, 0.42, origin, 0.58, 0)
    line_width = max(2, round(max(image.size) / 550))
    checks = checks or {}
    outside = {entry['id'] for entry in checks.get('rooms_open_to_exterior', [])}
    for room in geometry['rooms']:
        if room['id'] in outside:
            cv2.polylines(view, [np.int32(room['polygon'])], True, (170, 81, 183), line_width, cv2.LINE_AA)
    for wall in geometry['walls']:
        color = (0, 174, 178) if wall.get('source') else (35, 57, 178)
        cv2.polylines(view, [np.asarray(wall['geometry']['centerline'], dtype=np.int32)],
                      False, color, line_width, cv2.LINE_AA)
    for change in checks.get('extended_walls', []):
        cv2.polylines(view, [np.int32(change['segment'])], False, (0, 174, 178), line_width + 1, cv2.LINE_AA)
    if repaired is not None:
        magnified = cv2.dilate(repaired.astype(np.uint8), np.ones((3, 3), np.uint8))
        view[magnified != 0] = (28, 124, 219)
    for group, key, color in ((gaps, 'segment', (212, 25, 167)), (doubles, 'segments', (236, 132, 16))):
        for item in group:
            lines = [item[key]] if key == 'segment' else item[key]
            cv2.polylines(view, [np.rint(line).astype(np.int32) for line in lines], False, color,
                          line_width + 1, cv2.LINE_AA)
    for opening in geometry['openings']:
        polygon = np.rint(opening['geometry']['polygon']).astype(np.int32)
        color = (227, 34, 67) if opening['wall_id'] is None else (23, 151, 67)
        if opening.get('attachment') == 'provisional':
            color = (248, 186, 10)
        cv2.polylines(view, [polygon], True, color, line_width, cv2.LINE_AA)
    return Image.fromarray(view)
