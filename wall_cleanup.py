from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np


DETACHED_LIMIT_AT_512 = 16


@dataclass
class TerminalChain:
    wall_ids: tuple
    points: np.ndarray
    tip: tuple
    anchor: tuple
    length_px: float
    width_px: float
    room_support: float
    protects_opening: bool

    @property
    def relative_length(self):
        return self.length_px / self.width_px


def sample_chain(points, trim_at_anchor=0):
    """Выбрать точки примерно через пиксель, начиная со свободного конца оси."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    distances = np.r_[0, np.cumsum(steps)]
    last = max(0.0, distances[-1] - trim_at_anchor)
    locations = np.linspace(0, last, max(2, int(np.ceil(last)) + 1))
    samples = np.column_stack([np.interp(locations, distances, points[:, i]) for i in range(2)])
    return np.rint(samples).astype(int)


def inspect_terminal_chains(geometry):
    walls = {wall['id']: wall['geometry'] for wall in geometry['walls']}
    ends = {}
    incident = defaultdict(list)
    for wall_id, wall in walls.items():
        line = wall['centerline']
        first, last = tuple(line[0]), tuple(line[-1])
        ends[wall_id] = (first, last)
        incident[first].append(wall_id)
        incident[last].append(wall_id)
    degrees = {point: len(edges) for point, edges in incident.items()}
    protected_ids = {opening['wall_id'] for opening in geometry['openings'] if opening['wall_id'] is not None}

    room_distance = None
    if geometry['rooms']:
        contours = np.ones((geometry['height'], geometry['width']), dtype=np.uint8)
        for room in geometry['rooms']:
            rings = [room['polygon'], *room['holes']]
            cv2.polylines(contours, [np.asarray(ring, dtype=np.int32) for ring in rings], True, 0, 1)
        room_distance = cv2.distanceTransform(contours, cv2.DIST_L2, 5)

    chains = []
    for tip in sorted(point for point in incident if degrees[point] == 1):
        node = tip
        next_wall = incident[node][0]
        wall_ids, coords, spans, widths = [], [tip], [], []
        while next_wall not in wall_ids:
            first, last = ends[next_wall]
            line = walls[next_wall]['centerline']
            if node != first:
                line = line[::-1]
            coords.extend(line[1:])
            wall_ids.append(next_wall)
            spans.append(cv2.arcLength(np.asarray(line, dtype=np.float32), False))
            widths.append(walls[next_wall]['width_px'])
            node = last if node == first else first
            if degrees[node] != 2:
                break
            left, right = incident[node]
            next_wall = right if left == next_wall else left

        length = sum(spans)
        if length <= 0:
            continue
        width = max(1.0, float(np.average(widths, weights=spans)))
        points = np.asarray(coords, dtype=np.int32)
        room_support = 0.0
        # Пропускаем окрестность узла, где ветвь касается поддерживающей стены.
        if room_distance is not None:
            trim = min(length / 3, width) if degrees[node] >= 3 else 0
            x, y = sample_chain(points, trim).T
            room_support = float((room_distance[y, x] <= width / 2 + 1.5).mean())
        chains.append(TerminalChain(tuple(wall_ids), points, tip, node, length, width,
                                    room_support, bool(protected_ids.intersection(wall_ids))))
    return chains, degrees


def removable_chains(chains, degrees, max_relative_length):
    """Найти короткие ветви, сохраняя минимум две оси в каждом опорном узле."""
    remaining_degree = degrees.copy()
    selected = []
    for branch in sorted(chains, key=lambda item: (item.relative_length, item.tip)):
        if (remaining_degree[branch.anchor] < 3 or branch.relative_length > max_relative_length
                or branch.protects_opening or branch.room_support >= 0.25):
            continue
        selected.append(branch)
        remaining_degree[branch.anchor] -= 1
    return selected


def removable_detached_chains(chains, degrees, max_length_px):
    """Найти отдельные компактные цепочки вне границ восстановленных комнат."""
    return [branch for branch in chains
            if degrees[branch.anchor] == 1 and branch.tip < branch.anchor
            and branch.length_px <= max_length_px and branch.relative_length <= 5
            and not branch.protects_opening and branch.room_support < 0.25]


def remove_chains(geometry, branches):
    removed = {wall_id for branch in branches for wall_id in branch.wall_ids}
    return {**geometry, 'walls': [wall for wall in geometry['walls'] if wall['id'] not in removed]}


def prune_detached_walls(geometry, max_length_at_512=DETACHED_LIMIT_AT_512):
    chains, degrees = inspect_terminal_chains(geometry)
    scale = max(geometry['width'], geometry['height']) / 512
    return remove_chains(geometry, removable_detached_chains(chains, degrees, max_length_at_512 * scale))
