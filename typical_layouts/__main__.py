"""Один CLI для обработки файла и пакетного прогона каталога планировок."""
import argparse
import json
from pathlib import Path

import cv2

from .database import Catalog, pixels_hash
from .encoder import Encoder, MODEL, REVISION
from .pipeline import FINAL_CONFIG, artifacts, read_json, read_rgb, solve, solver_version, write_json

DEFAULT_CONFIG = Path(__file__).with_name('config.json')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Поиск планировки и fallback на существующий solve.py')
    parser.add_argument('command', choices=['solve'])
    parser.add_argument('input', type=Path, help='PNG/JPG или каталог изображений (рекурсивный обход)')
    parser.add_argument('--out', type=Path, default=Path('output'))
    parser.add_argument('--config', type=Path, default=FINAL_CONFIG, help='Конфигурация исходного решателя')
    parser.add_argument('--retrieval-config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--db', type=Path)
    parser.add_argument('--auto-enroll', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--allow-unverified', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--evaluate', action='store_true',
                        help='Оценка на неизменяемом каталоге train; отчёт evaluation.json')
    parser.add_argument('--mark-verified', action='store_true',
                        help='Подтвердить уже существующую запись после ручной проверки (один файл)')
    parser.add_argument('--metadata', type=Path, help='JSON-объект: относительный путь -> метаданные; необязательные _defaults')
    parser.add_argument('--model', default=MODEL, help='HF DINOv2 либо каталог дообученных весов')
    parser.add_argument('--revision', default=REVISION, help='SHA версии модели или уникальная версия локальных весов')
    parser.add_argument('--local-only', action='store_true')
    args = parser.parse_args(argv)
    cv2.setNumThreads(1)
    settings = read_json(args.retrieval_config)
    if args.db is not None:
        settings['database']['path'] = str(args.db)
    if args.auto_enroll is not None:
        settings['database']['auto_enroll'] = args.auto_enroll
    if args.allow_unverified is not None:
        settings['allow_unverified'] = args.allow_unverified
    if args.evaluate and (settings['database']['auto_enroll'] or args.mark_verified):
        parser.error('--evaluate несовместим с пополнением и подтверждением записей')
    if args.evaluate and args.out.resolve().is_relative_to(Path(settings['database']['path']).resolve()):
        parser.error('Результаты оценки должны храниться вне каталога базы')
    if args.mark_verified and (not args.input.is_file() or not settings['database']['auto_enroll']):
        parser.error('--mark-verified: нужен один файл и --auto-enroll')
    if settings['top_k'] < 1:
        parser.error('top_k должен быть положительным')
    for key in ('similarity_threshold', 'geometry_threshold', 'local_threshold'):
        if not 0 <= settings[key] <= 1:
            parser.error(f'{key} должен быть от 0 до 1')
    if not isinstance(settings['database']['auto_enroll'], bool) or not isinstance(settings['allow_unverified'], bool):
        parser.error('Настройки auto_enroll и allow_unverified должны быть bool')
    if args.model != MODEL and args.revision == REVISION:
        parser.error('Для других/дообученных весов укажите их уникальную --revision')
    metadata = read_json(args.metadata) if args.metadata else {}
    if not isinstance(metadata, dict):
        parser.error('Ожидается JSON-объект метаданных по относительным путям')
    defaults = metadata.get('_defaults', {})
    if not isinstance(defaults, dict) or any(not isinstance(value, dict) for value in metadata.values()):
        parser.error('Каждый элемент манифеста должен быть JSON-объектом')

    if args.input.is_dir():
        root = args.input.resolve()
        if args.out.resolve() == root:
            parser.error('Каталог результатов должен отличаться от каталога датасета')
        excluded = (args.out.resolve(), Path(settings['database']['path']).resolve())
        images = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ('.png', '.jpeg', '.jpg')
                        and not any(p.resolve().is_relative_to(directory) for directory in excluded))
    elif args.input.is_file():
        root = args.input.resolve().parent
        images = [args.input.resolve()]
    else:
        parser.error('Входной файл или каталог не найден')
    if not images:
        parser.error('Не найдены PNG/JPEG')
    keys = [(p.relative_to(root).parent, p.stem) for p in images]
    if len(set(keys)) != len(keys):
        parser.error('В одном каталоге есть изображения с одинаковым stem; переименуйте их')
    encoder = Encoder(args.model, args.revision, args.local_only)
    counts, failures = {}, []
    clean_counts, evaluations = {}, []
    version = solver_version(args.config)
    with Catalog(settings['database']['path'], encoder.version, version,
                 writable=settings['database']['auto_enroll']) as catalog:
        if args.evaluate:
            manifest = catalog.manifest()
            if not any(row['solver_version'] == version for row in manifest):
                parser.error('--evaluate требует заранее наполненного каталога train текущей версии')
            train_hashes = {row['image_hash'] for row in manifest if row['solver_version'] == version}
        for image in images:
            relative = image.relative_to(root)
            output = args.out / relative.parent
            try:
                if args.evaluate:
                    digest = pixels_hash(read_rgb(image))
                    overlap = digest in train_hashes
                info = solve(image, output, catalog, encoder, settings, config=args.config,
                             metadata={**defaults, **metadata.get(relative.as_posix(), {})},
                             mark_verified=args.mark_verified)
                counts[info['route']] = counts.get(info['route'], 0) + 1
                if args.evaluate:
                    evaluations.append({'file': relative.as_posix(), 'image_hash': digest,
                                        'train_rgb_overlap': overlap, 'route': info['route'],
                                        'reference_id': info.get('reference_id')})
                    if not overlap:
                        clean_counts[info['route']] = clean_counts.get(info['route'], 0) + 1
                print(json.dumps({'file': relative.as_posix(), **info}, ensure_ascii=False), flush=True)
                for path in artifacts(output, image.stem).values():
                    print(path)
            except Exception as exc:
                if len(images) == 1 and not args.evaluate:
                    raise
                failures.append({'file': relative.as_posix(), 'error': str(exc)})
                print(json.dumps(failures[-1], ensure_ascii=False), flush=True)
    if args.evaluate:
        # Qdrant COSINE нормализует векторы в памяти при запросах.
        # Сравниваем именно сохранённые записи после повторного открытия.
        with Catalog(settings['database']['path'], encoder.version, version) as catalog:
            unchanged = catalog.manifest() == manifest
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / 'evaluation.json', {
            'encoder_version': encoder.version, 'solver_version': version,
            'settings': settings, 'catalog': manifest, 'catalog_unchanged': unchanged,
            'routes': counts, 'routes_without_train_rgb_overlap': clean_counts,
            'examples': evaluations, 'failures': failures})
        if not unchanged:
            raise RuntimeError('Каталог изменился во время оценки')
    print(json.dumps({'routes': counts, 'failures': failures}, ensure_ascii=False), flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
