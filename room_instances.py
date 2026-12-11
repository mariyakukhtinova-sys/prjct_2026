import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from floorplan_geometry import components, min_area, polygon_region, polygonize_room
from predict import FloorUNet, prepare_input, restore_scores


class RoomInstanceNet(nn.Module):
    def __init__(self, kind='dense'):
        super().__init__()
        self.backbone = FloorUNet(kind)
        self.backbone.head = nn.Identity()
        self.head = nn.Sequential(nn.Conv2d(16, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
                                  nn.Conv2d(24, 32, 1), nn.PixelShuffle(4))

    def forward(self, image):
        return self.head(self.backbone(image))


def load_room_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = RoomInstanceNet(checkpoint['kind']).to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), checkpoint['side']


@torch.inference_mode()
def room_scores(model, image, side):
    batch, resized = prepare_input(image, side)
    scores = model(batch)[0].sigmoid()
    return restore_scores(scores, resized, image.size)


def wall_ink(image):
    # Допуск учитывает небольшое смещение границы относительно штриха чертежа.
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    radius = max(1, round(2 * max(gray.shape) / 512))
    return cv2.dilate((gray <= 128).astype(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8))


def split_room(region, heatmap, ink, seed_threshold, boundary_threshold, scale, area_limit):
    padded = np.pad(region.astype(np.uint8), 1)
    clearance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    seeds, boundary = heatmap[..., 0], heatmap[..., 1]
    seed_scores = np.where(clearance >= max(2, 2 * scale), seeds, 0).astype(np.float32)
    radius = max(3, round(6 * scale))
    maxima = cv2.dilate(seed_scores, np.ones((2 * radius + 1,) * 2, np.uint8))
    count, islands, stats, _ = components((seed_scores >= seed_threshold) & (seed_scores == maxima))
    if not 3 <= count <= 13:
        return []
    markers = np.zeros(region.shape, np.int32)
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        tile = np.s_[y:y + height, x:x + width]
        local = np.where(islands[tile] == label, seed_scores[tile], -1)
        yy, xx = np.unravel_index(local.argmax(), local.shape)
        markers[y + yy, x + xx] = label
    elevation = np.pad(np.where(region, np.rint(250 * boundary), 255).astype(np.uint8), 1, constant_values=255)
    labels = cv2.watershed(cv2.cvtColor(elevation, cv2.COLOR_GRAY2BGR), np.pad(markers, 1))[1:-1, 1:-1].copy()
    unfilled = region & (labels <= 0)
    if unfilled.any():
        # OpenCV оставляет пиксели линии водораздела без номера. Отдаём их ближайшей части.
        nearest = distance_transform_edt((labels <= 0) | ~region, return_distances=False, return_indices=True)
        labels[unfilled] = labels[nearest[0][unfilled], nearest[1][unfilled]]
    labels[~region] = 0
    sizes = np.bincount(labels.ravel(), minlength=count)
    if (sizes[1:] < area_limit).any():
        return []
    supported = cv2.dilate(boundary, np.ones((3, 3), np.uint8)) >= boundary_threshold
    # Принимаем разрез только при поддержке обученной границы и штриха на исходном плане.
    pair_support = np.zeros(count * count, np.int64)
    pair_ink = np.zeros_like(pair_support)
    pair_counts = np.zeros_like(pair_support)
    for labels_view, support_view, ink_view in ((labels, supported, ink), (labels.T, supported.T, ink.T)):
        first, second = labels_view[:-1], labels_view[1:]
        crossing = (first != second) & (first > 0) & (second > 0)
        a, b = first[crossing], second[crossing]
        indices = count * np.minimum(a, b) + np.maximum(a, b)
        pair_counts += np.bincount(indices, minlength=len(pair_counts))
        pair_support += np.bincount(indices[(support_view[:-1] | support_view[1:])[crossing]],
                                   minlength=len(pair_support))
        pair_ink += np.bincount(indices[(ink_view[:-1] | ink_view[1:])[crossing] != 0], minlength=len(pair_ink))
    joined = pair_counts > 0
    if not joined.any() or np.any(pair_support[joined] < 0.55 * pair_counts[joined]):
        return []
    if np.any(pair_ink[joined] < 0.40 * pair_counts[joined]):
        return []
    return [labels == label for label in range(1, count)]


def split_room_polygons(rooms, scores, ink, *, seed_threshold, boundary_threshold):
    size = scores.shape[:2]
    scale = max(size) / 512
    minimum = min_area(size, 48)
    epsilon = max(0.75, 0.7 * scale)
    result = []
    split_count = 0
    for room in rooms:
        x, y, region = polygon_region(room['polygon'], room['holes'], size)
        height, width = region.shape
        tile = np.s_[y:y + height, x:x + width]
        parts = split_room(region, scores[tile], ink[tile], seed_threshold, boundary_threshold, scale, minimum)
        polygons = [polygonize_room(part, x, y, epsilon) for part in parts]
        if polygons and all(polygon is not None for polygon in polygons):
            result.extend(polygons)
            split_count += 1
        else:
            result.append(room)
    return [{**room, 'id': f'room_{index}'} for index, room in enumerate(result, 1)], split_count
