"""Тесты нового модуля; тяжёлый исходный решатель заменён контролируемым результатом."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from typical_layouts.database import Catalog
from typical_layouts.geometry import align, normalize, transform_geometry
from typical_layouts.pipeline import artifacts, read_json, solve, write_json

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

    def fake_solver(self, image, out, config):
        self.calls += 1
        paths = artifacts(out, image.stem)
        with Image.open(image) as original:
            size = original.size
            original.save(paths['overlay'])
        Image.new('RGB', size, (0, 0, 0)).save(paths['mask'])
        write_json(paths['geometry'], fake_geometry(image.stem, size))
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
