"""Нормализация, строгая проверка и перенос геометрии в систему координат входа."""
from copy import deepcopy
from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np

SIDE = 384
MARGIN = 12
# Эмбеддинг и основное совмещение остаются на 384; мелкие проёмы проверяем отдельно.
DETAIL_SIDE = 1024
DETAIL_SCALE = np.diag([(DETAIL_SIDE - 1) / (SIDE - 1)] * 2 + [1.])


@dataclass
class Normalized:
    ink: np.ndarray
    matrix: np.ndarray  # исходное изображение -> квадрат SIDE x SIDE
    detail: np.ndarray = None  # существующий детальный растр (если доступен)


@dataclass
class Match:
    matrix: np.ndarray  # эталон -> вход
    score: float
    local_score: float


def image_ink(image):
    """Бинаризация без масштабирования."""
    gray = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if ink.mean() > 0.5:
        ink = 1 - ink
    return ink


def normalize(image):
    """Выделить тёмные линии, удалить белые поля и масштабировать без искажения пропорций."""
    ink = image_ink(image)
    x, y, w, h = cv2.boundingRect(ink)
    if min(w, h) < 8 or int(ink.sum()) < 50:
        return None
    scale = (SIDE - 2 * MARGIN - 1) / max(w - 1, h - 1)
    matrix = np.array([[scale, 0, (SIDE - 1 - scale * (w - 1)) / 2 - scale * x],
                       [0, scale, (SIDE - 1 - scale * (h - 1)) / 2 - scale * y],
                       [0, 0, 1]], dtype=float)
    normalized = cv2.warpAffine(ink, matrix[:2], (SIDE, SIDE), flags=cv2.INTER_NEAREST)
    if normalized.sum() < 50:
        return None
    detail = cv2.warpAffine(ink, (DETAIL_SCALE @ matrix)[:2],
                            (DETAIL_SIDE, DETAIL_SIDE), flags=cv2.INTER_NEAREST)
    return Normalized(normalized, matrix, detail)



def detail_ink(image, normalized):
    """Бинарный растр для проверки мелких деталей в той же системе координат."""
    return cv2.warpAffine(image_ink(image), (DETAIL_SCALE @ normalized.matrix)[:2],
                          (DETAIL_SIDE, DETAIL_SIDE), flags=cv2.INTER_NEAREST)


def different_scale(reference, query):
    """Заметное изменение дискретизации; погрешность рамки не считается масштабом."""
    ratio = reference.matrix[0, 0] / query.matrix[0, 0]
    return ratio > 1.08 or ratio < 1 / 1.08


def pooled_ink(detail):
    """Агрегация детальных штрихов вместо выборки одного пикселя (только для совмещения)."""
    occupancy = cv2.resize(detail.astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return (occupancy > .10).astype(np.uint8)


def structural_change(reference_ink, reference, query_ink, query, geometry, match):
    """Изменения штрихов вдоль стен и проёмов в обе стороны.

    Проверяем локальную долю добавленных/исчезнувших линий с допуском на
    дискретизацию, а также изменение плотности (заполнение тонкой щели).
    Полосы стен охватывают и места, где на эталоне проёма ещё нет.
    Эвристика консервативна: при сомнении лучше повторный инференс.
    """
    if reference_ink.shape != (DETAIL_SIDE, DETAIL_SIDE):
        return True
    query_matrix = DETAIL_SCALE @ query.matrix
    source_to_query = query_matrix @ match.matrix
    alignment = source_to_query @ np.linalg.inv(DETAIL_SCALE @ reference.matrix)
    first = cv2.warpAffine(reference_ink, alignment[:2], (DETAIL_SIDE, DETAIL_SIDE),
                           flags=cv2.INTER_NEAREST)
    second = query_ink
    region = np.zeros_like(second)

    def coordinates(points):
        arr = np.asarray(points, dtype=float)
        return np.rint(arr @ source_to_query[:2, :2].T + source_to_query[:2, 2]).astype(np.int32)

    scale = np.linalg.norm(source_to_query[:2, 0])
    for wall in geometry['walls']:
        shape = wall['geometry']
        width = max(1, round(float(shape['width_px']) * scale))
        cv2.polylines(region, [coordinates(shape['centerline'])], False, 1, width + 10)
    openings = np.zeros_like(region)
    for opening in geometry['openings']:
        cv2.fillPoly(openings, [coordinates(opening['geometry']['polygon'])], 1)
    region |= cv2.dilate(openings, np.ones((11, 11), np.uint8))
    if not region.any():
        return True

    # Окна 24x24 перекрываются (центр в каждом пикселе): изменения, попавшие
    # на границу плиток старой метрики, больше не усредняются большим участком.
    def local_count(pixels):
        return cv2.boxFilter((pixels & region).astype(np.float32), -1, (24, 24),
                             normalize=False, borderType=cv2.BORDER_CONSTANT)

    # На сетке 1024 исходный пиксель низкого разрешения может покрывать
    # сразу несколько пикселей. Для изменённого масштаба учитываем этот
    # шаг дискретизации, но ограничиваем допуск, чтобы не скрыть проёмы.
    scaled = different_scale(reference, query)
    radius, density_radius = 2, 1
    if scaled:
        step = DETAIL_SCALE[0, 0] * max(reference.matrix[0, 0], query.matrix[0, 0])
        radius = min(4, max(2, ceil(.65 * step)))
        density_radius = min(3, max(1, ceil(.5 * step)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    count_a, count_b = local_count(first), local_count(second)
    missing = local_count(first & (1 - cv2.dilate(second, kernel)))
    added = local_count(second & (1 - cv2.dilate(first, kernel)))
    # По отдельности отслеживаем потерю и появление линии. Плотность
    # дополнительно отличает заполненный стеной оконный проём от тонких штрихов.
    changed = ((missing >= 8) & (missing > .15 * count_a)) | ((added >= 8) & (added > .15 * count_b))
    density = np.abs(count_a - count_b)
    if scaled:
        # Изменение толщины в пределах дискретизации допускается, но
        # плотность за пределами этой полосы остаётся признаком изменения.
        border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * density_radius + 1,) * 2)
        density = np.maximum(count_a - local_count(cv2.dilate(second, border)),
                             count_b - local_count(cv2.dilate(first, border)))
    changed |= (density >= 36) & (density > .22 * np.maximum(count_a, count_b))
    return bool(changed.any())

def orientations():
    """Восемь ортогональных поворотов и отражений относительно центра квадрата."""
    center = (SIDE - 1) / 2
    mirror = np.array([[-1, 0, SIDE - 1], [0, 1, 0], [0, 0, 1]], dtype=float)
    for reflected in (False, True):
        for k in range(4):
            rotation = np.vstack((cv2.getRotationMatrix2D((center, center), 90 * k, 1), [0, 0, 1]))
            yield rotation @ mirror if reflected else rotation


def warp(ink, matrix):
    return cv2.warpAffine(ink, matrix[:2], (SIDE, SIDE), flags=cv2.INTER_NEAREST)


def compare(first, second, tolerance=2):
    """Двустороннее совпадение линий и минимум по локальным участкам.

    Метрика намеренно консервативна: похожий внешний контур недостаточен.
    Это эвристика, а не вероятность правильного распознавания.
    """
    if not first.any() or not second.any():
        return 0.0, 0.0
    a, b = first.astype(bool), second.astype(bool)
    near_a = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5) <= tolerance
    near_b = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5) <= tolerance
    matches_a, matches_b = a & near_b, b & near_a
    score = min(matches_a.sum() / a.sum(), matches_b.sum() / b.sum())
    # Дополнительная проверка в небольших областях помогает обнаружить изменённую перегородку.
    local = [float(score)]
    for y in range(0, SIDE, 48):
        for x in range(0, SIDE, 48):
            region = np.s_[y:y + 48, x:x + 48]
            for pixels, matched in ((a, matches_a), (b, matches_b)):
                count = pixels[region].sum()
                if count >= 12:
                    local.append(float(matched[region].sum() / count))
    return float(score), min(local)


def feature_transform(source, target):
    """Дополнительная попытка совмещения небольшого произвольного поворота через ORB."""
    detector = cv2.ORB_create(nfeatures=1200, fastThreshold=7)
    a, da = detector.detectAndCompute(np.uint8(source * 255), None)
    b, db = detector.detectAndCompute(np.uint8(target * 255), None)
    if da is None or db is None or len(db) < 2:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(good) < 12:
        return None
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2)
    if matrix is None or inliers is None or int(inliers.sum()) < 10:
        return None
    scale = np.linalg.norm(matrix[:, 0])
    if not 0.7 <= scale <= 1.4:
        return None
    return np.vstack((matrix, [0, 0, 1]))


def align(reference, query, threshold=0.965, local_threshold=0.80):
    """Найти единственное надёжное подобие; при сомнении вернуть None."""
    source, target = reference.ink, query.ink
    if different_scale(reference, query) and reference.detail is not None and query.detail is not None:
        source, target = pooled_ink(reference.detail), pooled_ink(query.detail)
    candidates = []
    for orientation in orientations():
        rotated = warp(source, orientation)
        score, local = compare(rotated, target)
        candidates.append((score, local, orientation))
    # ORB необязательно: ортогональные ориентации уже покрывают типичные повороты сканов.
    if not any(score >= threshold and local >= local_threshold for score, local, _ in candidates):
        mirror = np.array([[-1, 0, SIDE - 1], [0, 1, 0], [0, 0, 1]], dtype=float)
        for initial in (np.eye(3), mirror):
            feature = feature_transform(warp(source, initial), target)
            if feature is not None:
                transform = feature @ initial
                score, local = compare(warp(source, transform), target)
                candidates.append((score, local, transform))
    passed = sorted((item for item in candidates if item[0] >= threshold and item[1] >= local_threshold),
                    key=lambda item: (item[0], item[1]), reverse=True)
    if not passed:
        return None
    score, local, chosen = passed[0]
    # Симметричное изображение может соответствовать двум разным геометриям.
    for alternative, _, matrix in passed[1:]:
        if score - alternative <= 0.01 and not np.allclose(chosen, matrix, atol=0.05):
            return None
    full = np.linalg.inv(query.matrix) @ chosen @ reference.matrix
    return Match(full, score, local)


def transform_geometry(geometry, matrix, size, plan_id):
    """Перенести только известные поля формата solve.py, включая толщину и площадь."""
    result = deepcopy(geometry)
    width, height = size
    scale = float(np.linalg.norm(matrix[:2, 0]))
    limit = np.array([width - 1, height - 1], dtype=float)

    def coordinates(points):
        array = np.asarray(points, dtype=float)
        new = array @ matrix[:2, :2].T + matrix[:2, 2]
        if not np.isfinite(new).all() or (new < -1).any() or (new > limit + 1).any():
            raise ValueError('Геометрия вышла за пределы входного изображения')
        return np.clip(new, 0, limit).round(2).tolist()

    for room in result['rooms']:
        room['polygon'] = coordinates(room['polygon'])
        room['holes'] = [coordinates(ring) for ring in room['holes']]
        area = cv2.contourArea(np.asarray(room['polygon'], dtype=np.float32))
        area -= sum(cv2.contourArea(np.asarray(hole, dtype=np.float32)) for hole in room['holes'])
        if area <= 0:
            raise ValueError('Некорректная площадь преобразованного помещения')
        room['area_px2'] = round(area, 2)
    for wall in result['walls']:
        shape = wall['geometry']
        shape['centerline'] = coordinates(shape['centerline'])
        shape['width_px'] = round(max(1, float(shape['width_px']) * scale), 2)
    for opening in result['openings']:
        shape = opening['geometry']
        shape['polygon'] = coordinates(shape['polygon'])
        shape['centerline'] = coordinates(shape['centerline'])
    result.update(plan_id=plan_id, width=width, height=height)
    return result
