import numpy as np

from floorplan_geometry import attach_openings, opening_components, polygon_region


def non_door_score(scores):
    return np.maximum(np.maximum(scores[..., 0], scores[..., 1]), np.maximum(scores[..., 2], scores[..., 4]))


def duplicate_opening(first, second):
    x, y, mask, area = first
    other_x, other_y, other_mask, other_area = second
    x0, y0 = max(x, other_x), max(y, other_y)
    x1 = min(x + mask.shape[1], other_x + other_mask.shape[1])
    y1 = min(y + mask.shape[0], other_y + other_mask.shape[0])
    if x0 >= x1 or y0 >= y1:
        return False
    intersection = np.count_nonzero(mask[y0 - y:y1 - y, x0 - x:x1 - x]
                                    & other_mask[y0 - other_y:y1 - other_y, x0 - other_x:x1 - other_x])
    return intersection >= 0.25 * min(area, other_area)


def add_linked_doors(geometry, scores, min_margin):
    """Дополнить JSON дверями, привязанными к уже восстановленным стенам."""
    labels = scores.argmax(axis=-1).astype(np.uint8)
    candidates, _ = opening_components(labels, 'contour', class_ids=(3,))
    attachments = attach_openings(candidates, geometry['walls'], labels.shape)
    margins = scores[..., 3] - non_door_score(scores)
    openings = geometry['openings']

    def region(item):
        x, y, mask = polygon_region(item['geometry']['polygon'], [], labels.shape)
        return x, y, mask, int(mask.sum())

    occupied = [region(item) for item in openings]
    ranked = []
    for entry in attachments:
        if entry['wall_id'] is None:
            continue
        candidate = region(entry)
        x, y, mask, _ = candidate
        height, width = mask.shape
        pixels = np.s_[y:y + height, x:x + width]
        support = mask & (labels[pixels] == 3)
        if support.any():
            margin = float(np.median(margins[pixels][support]))
            if margin >= min_margin:
                ranked.append((margin, entry, candidate))

    added = 0
    for _, entry, candidate in sorted(ranked, key=lambda row: row[0], reverse=True):
        if any(duplicate_opening(candidate, existing) for existing in occupied):
            continue
        entry['id'] = f'opening_{len(openings) + 1}'
        openings.append(entry)
        occupied.append(candidate)
        added += 1
    return added
