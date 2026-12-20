"""Единый solve: кеш -> поиск -> совмещение -> исходный solve.py при отсутствии совпадения."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image

from .database import pixels_hash
from .geometry import Normalized, align, detail_ink, normalize, structural_change, transform_geometry

ROOT = Path(__file__).resolve().parents[1]
FINAL_CONFIG = ROOT / 'deliverables/ensemble_768/solution_config.json'


def read_rgb(path):
    # Такая же обработка прозрачности, как в predict.read_rgb.
    with Image.open(path) as image:
        if 'A' in image.getbands() or 'transparency' in image.info:
            rgba = image.convert('RGBA')
            return Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
        return image.convert('RGB')


def solver_version(config):
    """Не переиспользовать кеш от другой конфигурации или версии исходного решателя."""
    digest = hashlib.sha256(b'layout-cache-v1')
    digest.update(Path(config).read_bytes())
    for name in ('solve.py', 'solution.py', 'predict.py', 'floorplan_geometry.py',
                 'wall_repair.py', 'wall_diagnostics.py', 'raster_room_fusion.py',
                 'door_fusion.py', 'room_instances.py'):
        digest.update((ROOT / name).read_bytes())
    return digest.hexdigest()


def artifacts(out, stem):
    return {key: Path(out) / f'{stem}_{suffix}' for key, suffix in
            (('mask', 'mask.png'), ('geometry', 'geometry.json'),
             ('overlay', 'overlay.png'), ('review', 'review.json'))}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                    encoding='utf-8')


def encode_png(image):
    stream = BytesIO()
    image.save(stream, format='PNG')
    return base64.b64encode(stream.getvalue()).decode('ascii')


def decode_png(data):
    with Image.open(BytesIO(base64.b64decode(data))) as image:
        return image.copy()


def encode_file(path):
    return base64.b64encode(path.read_bytes()).decode('ascii')


def original_solver(image, out, config):
    """Вызов исходного решателя как чёрного ящика, без изменений его кода."""
    subprocess.run([sys.executable, str(ROOT / 'solve.py'), str(image.resolve()),
                    '--out', str(out.resolve()), '--config', str(Path(config).resolve())],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def detail_payload(image, normalized):
    return {'detail_ink_png': encode_png(Image.fromarray(detail_ink(image, normalized) * 255))}


def normalized_payload(normalized):
    return {'ink_png': encode_png(Image.fromarray(normalized.ink * 255)),
            'normalization': normalized.matrix.tolist()}


def from_payload(payload):
    ink = (np.asarray(decode_png(payload['ink_png']).convert('L')) > 0).astype(np.uint8)
    return Normalized(ink, np.asarray(payload['normalization'], dtype=float))


def summary(payload):
    keys = ('is_typical', 'layout_name', 'country', 'series', 'source', 'license', 'verified')
    return {key: payload.get(key) for key in keys}


def write_exact(paths, payload, stem, info):
    # Совпадение RGB: сохраняется именно прежняя маска/геометрия, а не новый инференс.
    geometry = {**payload['geometry'], 'plan_id': stem}
    review = {**payload['review'], 'retrieval': info}
    paths['mask'].write_bytes(base64.b64decode(payload['mask_png']))
    paths['overlay'].write_bytes(base64.b64decode(payload['overlay_png']))
    write_json(paths['geometry'], geometry)
    write_json(paths['review'], review)


def write_adapted(paths, payload, match, image, stem, info, config):
    """Сохранить тот же контракт файлов solve, не выдавая перенесённую маску за новый инференс."""
    from wall_diagnostics import overlay, wall_issues
    from wall_repair import exterior_rooms, make_barrier

    geometry = transform_geometry(payload['geometry'], match.matrix, image.size, stem)
    reference_mask = np.asarray(decode_png(payload['mask_png']).convert('RGB'))
    mask = cv2.warpAffine(reference_mask, match.matrix[:2], image.size, flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    # Как и у исходного solve, raw остаётся неизменным, а clean можно восстановить по review.
    repaired = None
    if read_json(Path(config)).get('repair_gaps'):
        from predict import PALETTE
        from solution import repair_wall_gaps

        ids = np.zeros(mask.shape[:2], dtype=np.uint8)
        for class_id, color in enumerate(PALETTE):
            ids[(mask == color).all(axis=2)] = class_id
        _, repaired = repair_wall_gaps(ids)
    gaps, doubles = wall_issues(geometry)
    review = {'repaired_wall_pixels': int(repaired.sum()) if repaired is not None else 0,
              'gap_candidates': gaps, 'double_wall_candidates': doubles,
              'unlinked_openings': [opening['id'] for opening in geometry['openings']
                                    if opening['wall_id'] is None],
              'single_support_openings': [opening['id'] for opening in geometry['openings']
                                          if opening.get('attachment') == 'provisional'],
              'retrieval': info}
    # Только диагностика готовой геометрии, без повторного ремонта стен.
    barrier = make_barrier(geometry, np.zeros(mask.shape[:2], dtype=np.uint8), 0)
    review['rooms_open_to_exterior'] = exterior_rooms(geometry, barrier)
    preview = overlay(image, geometry, gaps, doubles, repaired, review)
    Image.fromarray(mask).save(paths['mask'])
    preview.save(paths['overlay'])
    write_json(paths['geometry'], geometry)
    write_json(paths['review'], review)


def permitted_metadata(metadata):
    """Проверка явного запрета использования. Это не юридическая проверка источника."""
    license_name = str(metadata.get('license') or '').upper()
    if any(marker in license_name for marker in ('NONCOMMERCIAL', 'NON-COMMERCIAL', '-NC', ' NC',
                                                 'NODERIVATIVES', 'NO DERIVATIVES', '-ND', ' ND')):
        return False
    # Для типового датасета источник и разрешение должны быть явно указаны.
    if metadata.get('is_typical') is True and (not metadata.get('source') or not metadata.get('license')):
        return False
    return True


def solve(image_path, out, catalog, encoder, settings, *, config=FINAL_CONFIG, metadata=None,
          solver=original_solver, mark_verified=False):
    """Обработать один план; запись — только при включённом auto_enroll."""
    started = time.monotonic()
    image_path = Path(image_path)
    out = Path(out)
    paths = artifacts(out, image_path.stem)
    if image_path.resolve() in {path.resolve() for path in paths.values()}:
        raise ValueError('Выходные файлы не должны перезаписывать вход')
    out.mkdir(parents=True, exist_ok=True)
    metadata = {k: (metadata or {}).get(k) for k in
                ('is_typical', 'layout_name', 'country', 'series', 'source', 'license')}
    if metadata['is_typical'] is not None and not isinstance(metadata['is_typical'], bool):
        raise ValueError('is_typical: true, false или null')
    auto_enroll = settings['database']['auto_enroll']
    if auto_enroll != catalog.writable:
        raise ValueError('Настройки режима записи не соответствуют открытому каталогу')
    if mark_verified and not auto_enroll:
        raise ValueError('--mark-verified требует разрешения записи')
    digest = pixels_hash((image := read_rgb(image_path)))
    point = catalog.exact(digest)
    if point is not None:
        payload = point.payload
        if mark_verified and not permitted_metadata(metadata):
            raise ValueError('Нельзя подтвердить запись с непригодными условиями использования')
        if auto_enroll and permitted_metadata(metadata):
            # Не меняем оригинальную лицензию/источник уже заполненной записи при повторах.
            updates = {k: v for k, v in metadata.items() if payload.get(k) is None}
            # Старые записи можно обновить точным повтором без инференса.
            if not payload.get('detail_ink_png'):
                normalized = normalize(image)
                if normalized is not None:
                    updates.update(detail_payload(image, normalized))
            payload = catalog.update_existing(point, updates, mark_verified)
        info = {'route': 'exact', 'reference_id': str(point.id), **summary(payload)}
        info['elapsed_seconds'] = round(time.monotonic() - started, 3)
        write_exact(paths, payload, image_path.stem, info)
        return info
    if mark_verified:
        raise ValueError('Проверить можно только уже сохранённую планировку; сначала выполните solve')

    normalized = vector = None
    encoder_warning = None
    if auto_enroll or catalog.exists():
        normalized = normalize(image)
        if normalized is not None:
            try:
                vector = encoder(normalized.ink)
            except (OSError, ImportError, RuntimeError) as exc:
                # Отсутствие модели не ломает базовый solve: запись не создаётся.
                encoder_warning = f'{type(exc).__name__}: {exc}'

    passed = []
    rejected = []
    query_detail = None
    if vector is not None and catalog.exists():
        candidates = catalog.candidates(vector, settings['top_k'], settings['similarity_threshold'],
                                        settings['allow_unverified'])
        for candidate in candidates:
            payload = candidate.payload
            reference = from_payload(payload)
            match = align(reference, normalized,
                          settings['geometry_threshold'], settings['local_threshold'])
            if match is not None:
                # Полностью помещающаяся в исходный растр геометрия — обязательное условие.
                try:
                    transform_geometry(payload['geometry'], match.matrix, image.size, image_path.stem)
                except ValueError:
                    continue
                if not payload.get('detail_ink_png'):
                    rejected.append('reference_detail_missing')
                    continue
                if query_detail is None:
                    query_detail = detail_ink(image, normalized)
                reference_detail = (np.asarray(decode_png(payload['detail_ink_png']).convert('L')) > 0).astype(np.uint8)
                if structural_change(reference_detail, reference, query_detail, normalized,
                                     payload['geometry'], match):
                    rejected.append('structural_change')
                    continue
                passed.append((candidate, match))
    passed.sort(key=lambda item: (item[1].score, item[1].local_score, item[0].score), reverse=True)
    # Отказываемся от близких конкурирующих эталонов; cosine score — не вероятность.
    unique = len(passed) == 1 or (len(passed) > 1 and passed[0][1].score - passed[1][1].score > 0.01)
    if unique:
        candidate, match = passed[0]
        payload = candidate.payload
        info = {'route': 'template', 'reference_id': str(candidate.id), **summary(payload),
                'similarity': round(float(candidate.score), 6), 'geometry_score': round(match.score, 6),
                'local_geometry_score': round(match.local_score, 6), 'matrix': match.matrix.tolist(),
                'mask_origin': 'transformed_reference'}
        info['elapsed_seconds'] = round(time.monotonic() - started, 3)
        write_adapted(paths, payload, match, image, image_path.stem, info, config)
        return info

    solver(image_path, out, config)
    review = read_json(paths['review'])
    info = {'route': 'fallback', 'enrolled': False, 'verified': False,
            'reason': 'no_confirmed_match' if normalized is not None else 'no_catalog_or_usable_ink'}
    if rejected:
        info['reason'] = 'structural_change' if 'structural_change' in rejected else 'reference_detail_missing'
    if encoder_warning:
        info.update(reason='encoder_unavailable', encoder_warning=encoder_warning)
    if auto_enroll and vector is not None:
        if permitted_metadata(metadata):
            geometry = read_json(paths['geometry'])
            payload = {**metadata, 'image_path': str(image_path),
                       'template_eligible': bool(geometry['rooms'] and geometry['walls']),
                       'geometry': geometry, 'review': review,
                       'mask_png': encode_file(paths['mask']), 'overlay_png': encode_file(paths['overlay']),
                       **normalized_payload(normalized), **detail_payload(image, normalized)}
            catalog.add(digest, vector, payload)
            info.update(enrolled=True, reference_id=catalog.point_id(digest))
        else:
            info['enrollment_skipped'] = 'missing_dataset_rights_or_restricted_license'
    info['elapsed_seconds'] = round(time.monotonic() - started, 3)
    write_json(paths['review'], {**review, 'retrieval': info})
    return info
