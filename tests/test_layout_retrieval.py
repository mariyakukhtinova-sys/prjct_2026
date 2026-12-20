"""Тесты нового модуля; тяжёлый исходный решатель заменён контролируемым результатом."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

from typical_layouts.database import Catalog
from typical_layouts.geometry import align, normalize, transform_geometry
from typical_layouts.pipeline import artifacts, read_json, solve, solver_version, write_json

SETTINGS = {
    'database': {'auto_enroll': True}, 'top_k': 5, 'similarity_threshold': .8,
    'geometry_threshold': .965, 'local_threshold': .8, 'allow_unverified': False
}
META = {'is_typical': True, 'layout_name': 'test', 'country': 'FI', 'source': 'own test',
        'license': 'CC0-1.0'}


def plan():
    # Несимметричная планировка: 3 помещения и отличающиеся проёмы.
    image = Image.new('RGB', (240, 200), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 210, 170), outline='black', width=4)
    draw.line((100, 20, 100, 115), fill='black', width=4)
    draw.line((20, 115, 100, 115), fill='black', width=4)
    draw.line((100, 140, 210, 140), fill='black', width=4)
    draw.line((158, 20, 158, 60), fill='black', width=4)
    return image


def transformed(image):
    rotated = image.transpose(Image.Transpose.ROTATE_90).resize((300, 360), Image.Resampling.NEAREST)
    result = Image.new('RGB', (340, 400), 'white')
    result.paste(rotated, (19, 15))
    return result


def fake_geometry(stem, size):
    ring = [[25, 25], [94, 25], [94, 110], [25, 110], [25, 25]]
    return {'plan_id': stem, 'width': size[0], 'height': size[1],
            'rooms': [{'id': 'room_1', 'polygon': ring, 'holes': [], 'area_px2': 5865}],
            'walls': [{'id': 'wall_1', 'geometry': {'centerline': [[20, 20], [210, 20]], 'width_px': 4}}],
            'openings': [{'id': 'opening_1', 'type': 'window',
                          'geometry': {'polygon': [[40, 20], [60, 20], [60, 23], [40, 23], [40, 20]],
                                       'centerline': [[40, 21], [60, 21]]},
                          'wall_id': 'wall_1', 'attachment': 'linked'}]}


def detailed_plan():
    """Искусственный пример с 24x10-пиксельным окном в наружной стене."""
    image = Image.new('RGB', (512, 512), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 486, 480), outline='black', width=10)
    draw.line((220, 30, 220, 470), fill='black', width=7)
    draw.line((30, 280, 220, 280), fill='black', width=7)
    draw.line((305, 20, 305, 125), fill='black', width=7)
    window(draw, 192)
    return image


def window(draw, y):
    draw.rectangle((477, y, 486, y + 23), fill='white')
    for x in (477, 481, 486):
        draw.line((x, y, x, y + 23), fill='black')


def detailed_geometry(stem, size):
    geometry = fake_geometry(stem, size)
    geometry['walls'] = [
        {'id': 'wall_1', 'geometry': {'centerline': [[481, 20], [481, 480]], 'width_px': 10}},
        {'id': 'wall_2', 'geometry': {'centerline': [[220, 30], [220, 470]], 'width_px': 7}},
    ]
    geometry['openings'][0]['geometry'] = {
        'polygon': [[477, 192], [486, 192], [486, 215], [477, 215]],
        'centerline': [[481, 192], [481, 215]],
    }
    # Имитируем результат исходного решателя для изображения с заложенным окном.
    if stem == 'removed':
        geometry['openings'] = []
    return geometry


class FakeEncoder:
    """Одинаковый вектор для всех изображений: проверяется именно геометрический фильтр."""
    def __init__(self):
        self.calls = 0

    def __call__(self, _ink):
        self.calls += 1
        return [1., 0., 0.]


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.db = self.root / 'db'
        self.out = self.root / 'out'
        self.config = self.root / 'config.json'
        write_json(self.config, {'repair_gaps': False})
        self.img = self.root / 'plan.png'
        plan().save(self.img)
        self.encoder = FakeEncoder()
        self.calls = 0
        self.settings = deepcopy(SETTINGS)
        self.geometry_builder = fake_geometry

    def fake_solver(self, image, out, config):
        self.calls += 1
        paths = artifacts(out, image.stem)
        with Image.open(image) as original:
            size = original.size
            original.save(paths['overlay'])
        Image.new('RGB', size, (0, 0, 0)).save(paths['mask'])
        write_json(paths['geometry'], self.geometry_builder(image.stem, size))
        write_json(paths['review'], {'repaired_wall_pixels': 0})

    def run_plan(self, image=None, mark_verified=False, metadata=META, solver_version='solver-v1'):
        with Catalog(self.db, 'test-encoder', solver_version,
                     writable=self.settings['database']['auto_enroll']) as catalog:
            return solve(image or self.img, self.out, catalog, self.encoder, self.settings,
                         metadata=metadata, solver=self.fake_solver, mark_verified=mark_verified, config=self.config)

    def test_default_no_database_created(self):
        self.settings['database']['auto_enroll'] = False
        result = self.run_plan()
        self.assertEqual(result['route'], 'fallback')
        self.assertFalse(self.db.exists())
        self.assertEqual(self.encoder.calls, 0)

    def test_enrollment_then_exact_cache_even_with_writes_off(self):
        first = self.run_plan()
        self.assertTrue(first['enrolled'])
        self.settings['database']['auto_enroll'] = False
        second = self.run_plan()
        self.assertEqual(second['route'], 'exact')
        self.assertEqual(self.calls, 1)
        self.assertEqual(self.encoder.calls, 1)
        self.assertTrue(second['is_typical'])
        self.assertEqual(second['source'], META['source'])

    def test_version_change_does_not_reuse_cache(self):
        self.run_plan()
        result = self.run_plan(solver_version='solver-v2')
        self.assertEqual(result['route'], 'fallback')
        self.assertEqual(self.calls, 2)

    def test_verified_template_rotation_scale_and_shift(self):
        self.run_plan()
        result = self.run_plan(mark_verified=True)
        self.assertTrue(result['verified'])
        query = self.root / 'query.png'
        transformed(plan()).save(query)
        self.settings['database']['auto_enroll'] = False
        result = self.run_plan(query)
        self.assertEqual(result['route'], 'template')
        self.assertEqual(self.calls, 1)
        paths = artifacts(self.out, query.stem)
        geometry = read_json(paths['geometry'])
        self.assertEqual((geometry['width'], geometry['height']), (340, 400))
        self.assertEqual(geometry['plan_id'], 'query')
        self.assertAlmostEqual(geometry['walls'][0]['geometry']['width_px'], 6, delta=.25)
        self.assertAlmostEqual(geometry['rooms'][0]['area_px2'], 5865 * 2.25, delta=250)
        self.assertEqual(geometry['openings'][0]['wall_id'], 'wall_1')
        with Image.open(paths['mask']) as mask:
            self.assertEqual(mask.size, (340, 400))
        self.assertTrue(paths['overlay'].is_file())

    def test_unverified_not_reused_by_default(self):
        self.run_plan()
        query = self.root / 'query.png'
        transformed(plan()).save(query)
        self.settings['database']['auto_enroll'] = False
        self.assertEqual(self.run_plan(query)['route'], 'fallback')
        self.settings['allow_unverified'] = True
        self.assertEqual(self.run_plan(query)['route'], 'template')

    def test_changed_wall_routes_to_fallback(self):
        self.run_plan()
        self.run_plan(mark_verified=True)
        changed = plan()
        ImageDraw.Draw(changed).line((130, 65, 130, 140), fill='black', width=4)
        query = self.root / 'changed.png'
        changed.save(query)
        self.settings['database']['auto_enroll'] = False
        self.assertEqual(self.run_plan(query)['route'], 'fallback')
        self.assertEqual(self.calls, 2)

    def test_small_structural_changes_rejected_even_with_verified_reference(self):
        image = detailed_plan()
        image.save(self.img)
        self.geometry_builder = detailed_geometry
        self.run_plan()
        self.run_plan(mark_verified=True)
        self.settings['database']['auto_enroll'] = False
        for change in ('removed', 'inserted', 'moved', 'partition'):
            with self.subTest(change=change):
                modified = image.copy()
                draw = ImageDraw.Draw(modified)
                if change in ('removed', 'moved'):
                    draw.rectangle((477, 192, 486, 215), fill='black')
                if change in ('inserted', 'moved'):
                    window(draw, 230)
                if change == 'partition':
                    draw.rectangle((217, 340, 223, 352), fill='white')
                # Старая проверка пропускала все эти изменения.
                self.assertIsNotNone(align(normalize(image), normalize(modified)))
                query = self.root / (change + '.png')
                modified.save(query)
                info = self.run_plan(query)
                self.assertEqual(info['route'], 'fallback')
                self.assertEqual(info['reason'], 'structural_change')
                review = read_json(artifacts(self.out, query.stem)['review'])
                self.assertEqual(review['retrieval']['reason'], 'structural_change')
                if change == 'removed':
                    self.assertFalse(read_json(artifacts(self.out, query.stem)['geometry'])['openings'])

    def test_detail_check_accepts_unchanged_rotation_reflection_and_scaling(self):
        image = detailed_plan()
        image.save(self.img)
        self.geometry_builder = detailed_geometry
        self.run_plan()
        self.run_plan(mark_verified=True)
        self.settings['database']['auto_enroll'] = False
        for i, modified in enumerate((image.transpose(Image.Transpose.ROTATE_90),
                                      image.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
                                      image.resize((768, 768), Image.Resampling.NEAREST),
                                      image.resize((768, 768), Image.Resampling.BILINEAR))):
            query = self.root / f'positive_{i}.png'
            modified.save(query)
            self.assertEqual(self.run_plan(query)['route'], 'template')

    def test_low_resolution_rotation_and_scale_with_all_walls(self):
        def complete_geometry(stem, size):
            g = fake_geometry(stem, size)
            lines = [
                [[20, 20], [210, 20], [210, 170], [20, 170], [20, 20]],
                [[100, 20], [100, 115]], [[20, 115], [100, 115]],
                [[100, 140], [210, 140]], [[158, 20], [158, 60]],
            ]
            g['walls'] = [{'id': f'wall_{i}', 'geometry': {'centerline': line, 'width_px': 4}}
                          for i, line in enumerate(lines, 1)]
            return g

        self.geometry_builder = complete_geometry
        self.run_plan()
        self.run_plan(mark_verified=True)
        self.settings['database']['auto_enroll'] = False
        query = self.root / 'scaled_rotated.png'
        transformed(plan()).save(query)
        self.assertEqual(self.run_plan(query)['route'], 'template')

    def test_scaled_structural_changes_still_use_fallback(self):
        image = detailed_plan()
        image.save(self.img)
        self.geometry_builder = detailed_geometry
        self.run_plan()
        self.run_plan(mark_verified=True)
        self.settings['database']['auto_enroll'] = False
        for change in ('removed', 'inserted', 'moved', 'partition'):
            with self.subTest(change=change):
                modified = image.copy()
                draw = ImageDraw.Draw(modified)
                if change in ('removed', 'moved'):
                    draw.rectangle((477, 192, 486, 215), fill='black')
                if change in ('inserted', 'moved'):
                    window(draw, 230)
                if change == 'partition':
                    draw.rectangle((217, 340, 223, 352), fill='white')
                query = self.root / (change + '.png')
                modified.resize((768, 768), Image.Resampling.BILINEAR).save(query)
                info = self.run_plan(query)
                self.assertEqual(info['route'], 'fallback')
                if change == 'removed':
                    self.assertFalse(read_json(artifacts(self.out, query.stem)['geometry'])['openings'])

    def test_legacy_reference_requires_detail_and_can_be_refreshed(self):
        self.run_plan()
        self.run_plan(mark_verified=True)
        with Catalog(self.db, 'test-encoder', 'solver-v1', writable=True) as catalog:
            point = catalog.client.scroll(catalog.collection)[0][0]
            catalog.client.delete_payload(catalog.collection, ['detail_ink_png'], points=[point.id])
        query = self.root / 'query.png'
        transformed(plan()).save(query)
        self.settings['database']['auto_enroll'] = False
        self.assertEqual(self.run_plan(query)['reason'], 'reference_detail_missing')
        self.settings['database']['auto_enroll'] = True
        self.assertEqual(self.run_plan()['route'], 'exact')
        self.assertEqual(self.calls, 2)  # новое поле восстановлено без работы решателя
        self.settings['database']['auto_enroll'] = False
        self.assertEqual(self.run_plan(query)['route'], 'template')

    def test_exterior_warning_recomputed_on_reflected_template(self):
        self.run_plan()
        self.run_plan(mark_verified=True)
        self.settings['database']['auto_enroll'] = False
        query = self.root / 'reflected.png'
        plan().transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(query)
        self.assertEqual(self.run_plan(query)['route'], 'template')
        paths = artifacts(self.out, query.stem)
        warning = read_json(paths['review'])['rooms_open_to_exterior']
        self.assertEqual(warning[0]['id'], 'room_1')
        self.assertGreater(warning[0]['exterior_fraction'], .9)
        with Image.open(paths['overlay']) as overlay:
            self.assertTrue(np.all(np.asarray(overlay) == [170, 81, 183], axis=2).any())

    def test_closed_room_has_empty_exterior_warning(self):
        def closed(stem, size):
            g = fake_geometry(stem, size)
            g['walls'][0]['geometry']['centerline'] = [[20, 20], [100, 20], [100, 115], [20, 115], [20, 20]]
            return g
        self.geometry_builder = closed
        self.run_plan()
        self.run_plan(mark_verified=True)
        self.settings['database']['auto_enroll'] = False
        query = self.root / 'reflected.png'
        plan().transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(query)
        self.assertEqual(self.run_plan(query)['route'], 'template')
        self.assertEqual(read_json(artifacts(self.out, query.stem)['review'])['rooms_open_to_exterior'], [])

    def test_evaluation_is_read_only_and_order_independent(self):
        from typical_layouts.__main__ import main
        version = solver_version(self.config)
        # Реалистичный CLS-вектор: Qdrant COSINE может повторно нормализовать
        # его в памяти при поиске (в отличие от единичного FakeEncoder).
        vector = np.random.default_rng(42).normal(size=384).astype(np.float32)
        vector = (vector / np.linalg.norm(vector)).tolist()
        class DenseEncoder(FakeEncoder):
            def __call__(self, _ink):
                return vector.copy()
        self.encoder = DenseEncoder()
        self.run_plan(solver_version=version)
        self.run_plan(mark_verified=True, solver_version=version)
        self.encoder.version = 'test-encoder'
        with Catalog(self.db, self.encoder.version, version) as catalog:
            original = catalog.manifest()
        changed = plan()
        ImageDraw.Draw(changed).line((130, 65, 130, 140), fill='black', width=4)
        values = [plan(), transformed(plan()), changed]

        def run_order(number, images):
            folder = self.root / f'input{number}'
            folder.mkdir()
            out = self.root / f'eval{number}'
            for i, im in enumerate(images):
                im.save(folder / f'{i}.png')
            with patch('typical_layouts.__main__.Encoder', return_value=self.encoder), \
                 patch('typical_layouts.__main__.solve',
                       side_effect=lambda *a, **kw: solve(*a, **kw, solver=self.fake_solver)), \
                 redirect_stdout(StringIO()):
                self.assertEqual(main(['solve', str(folder), '--evaluate', '--db', str(self.db),
                                       '--out', str(out), '--config', str(self.config)]), 0)
            report = read_json(out / 'evaluation.json')
            self.assertTrue(report['catalog_unchanged'])
            self.assertEqual(report['catalog'], original)
            self.assertEqual(report['routes'], {'exact': 1, 'template': 1, 'fallback': 1})
            self.assertEqual(report['routes_without_train_rgb_overlap'], {'template': 1, 'fallback': 1})
            comparable = {}
            for entry in report['examples']:
                g = read_json(out / (Path(entry['file']).stem + '_geometry.json'))
                g.pop('plan_id')
                comparable[entry['image_hash']] = (entry['route'], entry['reference_id'], g)
            return comparable

        self.assertEqual(run_order(1, values), run_order(2, values[::-1]))
        with Catalog(self.db, self.encoder.version, version) as catalog:
            self.assertEqual(catalog.manifest(), original)
        for flag in ('--auto-enroll', '--mark-verified'):
            with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(['solve', str(self.img), '--evaluate', flag, '--db', str(self.db)])

    def test_evaluation_rgb_overlap_uses_only_current_solver_version(self):
        from typical_layouts.__main__ import main
        version = solver_version(self.config)
        self.encoder.version = 'test-encoder'
        query = self.root / 'query.png'
        transformed(plan()).save(query)
        self.run_plan(query, solver_version='old')

        def evaluate(image, name):
            out = self.root / name
            with patch('typical_layouts.__main__.Encoder', return_value=self.encoder), \
                 patch('typical_layouts.__main__.solve',
                       side_effect=lambda *a, **kw: solve(*a, **kw, solver=self.fake_solver)), \
                 redirect_stdout(StringIO()):
                self.assertEqual(main(['solve', str(image), '--evaluate', '--db', str(self.db),
                                       '--out', str(out), '--config', str(self.config)]), 0)
            return read_json(out / 'evaluation.json')

        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            evaluate(query, 'old_only')
        self.run_plan(solver_version=version)
        report = evaluate(query, 'mixed')
        self.assertEqual(len(report['catalog']), 2)
        self.assertTrue(report['catalog_unchanged'])
        self.assertFalse(report['examples'][0]['train_rgb_overlap'])
        self.assertEqual(report['routes_without_train_rgb_overlap'], {'fallback': 1})
        report = evaluate(self.img, 'current_only')
        self.assertTrue(report['examples'][0]['train_rgb_overlap'])
        self.assertEqual(report['routes_without_train_rgb_overlap'], {})
        self.run_plan(query, solver_version=version)
        report = evaluate(query, 'both')
        self.assertEqual(len(report['catalog']), 3)
        self.assertTrue(report['examples'][0]['train_rgb_overlap'])
        self.assertEqual(report['routes'], {'exact': 1})
        self.assertEqual(report['routes_without_train_rgb_overlap'], {})

    def test_evaluation_detects_persisted_catalog_change(self):
        from typical_layouts.__main__ import main
        version = solver_version(self.config)
        self.run_plan(solver_version=version)
        info = self.run_plan(solver_version='old')
        self.encoder.version = 'test-encoder'

        def unexpected_write(*args, **kwargs):
            result = solve(*args, **kwargs, solver=self.fake_solver)
            # Имитируем ошибку, при которой запись всё же меняется в Qdrant.
            catalog = args[2]
            catalog.client.set_payload(catalog.collection, {'layout_name': 'changed'},
                                       points=[info['reference_id']], wait=True)
            return result

        with patch('typical_layouts.__main__.Encoder', return_value=self.encoder), \
             patch('typical_layouts.__main__.solve', side_effect=unexpected_write), \
             redirect_stdout(StringIO()), self.assertRaisesRegex(RuntimeError, 'Каталог изменился'):
            main(['solve', str(self.img), '--evaluate', '--db', str(self.db),
                  '--out', str(self.out), '--config', str(self.config)])
        self.assertFalse(read_json(self.out / 'evaluation.json')['catalog_unchanged'])

    def test_missing_rights_for_typical_dataset_skips_enrollment(self):
        result = self.run_plan(metadata={'is_typical': True})
        self.assertFalse(result['enrolled'])
        self.assertEqual(result['enrollment_skipped'], 'missing_dataset_rights_or_restricted_license')

    def test_noncommercial_dataset_skips_enrollment(self):
        result = self.run_plan(metadata={**META, 'license': 'CC-BY-NC-4.0'})
        self.assertFalse(result['enrolled'])

    def test_no_derivatives_dataset_skips_enrollment(self):
        result = self.run_plan(metadata={**META, 'license': 'CC-BY-ND-4.0'})
        self.assertFalse(result['enrolled'])

    def test_alignment_reflection(self):
        image = plan()
        mirrored = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        match = align(normalize(image), normalize(mirrored))
        self.assertIsNotNone(match)
        self.assertLess(np.linalg.det(match.matrix[:2, :2]), 0)

    def test_transformation_rejects_out_of_bounds(self):
        with self.assertRaises(ValueError):
            transform_geometry(fake_geometry('plan', (240, 200)),
                               np.array([[1., 0, 1000], [0, 1., 0], [0, 0, 1.]]), (240, 200), 'x')



    def test_exact_cache_uses_new_stem_without_duplicates(self):
        self.run_plan()
        query = self.root / 'same.jpg.png'
        plan().save(query)
        result = self.run_plan(query)
        self.assertEqual(result['route'], 'exact')
        self.assertEqual(read_json(artifacts(self.out, query.stem)['geometry'])['plan_id'], query.stem)
        with Catalog(self.db, 'test-encoder', 'solver-v1') as catalog:
            self.assertEqual(catalog.client.count(catalog.collection).count, 1)

    def test_encoder_unavailable_keeps_fallback(self):
        def unavailable(_ink):
            raise OSError('weights unavailable')
        self.encoder = unavailable
        result = self.run_plan()
        self.assertEqual(result['reason'], 'encoder_unavailable')
        self.assertFalse(result['enrolled'])
        self.assertEqual(self.calls, 1)


if __name__ == '__main__':
    unittest.main()
