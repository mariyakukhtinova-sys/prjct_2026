"""Явный интеграционный тест с настоящими весами: запускать отдельно от быстрых тестов."""
from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from test_layout_retrieval import SETTINGS, plan, transformed
from typical_layouts.database import Catalog
from typical_layouts.encoder import Encoder
from typical_layouts.pipeline import FINAL_CONFIG, artifacts, read_json, solve, solver_version


class SmokeTest(unittest.TestCase):
    def test_real_pipeline(self):
        from experiments.prepare_customer_masks import prepare_solve_output

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'out'
            original, rotated, changed = (root / f'{name}.png' for name in ('original', 'rotated', 'changed'))
            image = plan()
            image.save(original)
            transformed(image).save(rotated)
            ImageDraw.Draw(image).line((130, 65, 130, 140), fill='black', width=4)
            image.save(changed)
            encoder = Encoder(local_only=True)
            version = solver_version(FINAL_CONFIG)
            settings = deepcopy(SETTINGS)
            # Первый запуск: настоящая сегментация + эмбеддинг + запись.
            with Catalog(root / 'db', encoder.version, version, writable=True) as catalog:
                first = solve(original, out, catalog, encoder, settings)
                self.assertEqual(first['route'], 'fallback')
                self.assertTrue(first['enrolled'])
            settings['database']['auto_enroll'] = False
            settings['allow_unverified'] = True  # тест идеи, а не утверждение о качестве геометрии
            with Catalog(root / 'db', encoder.version, version) as catalog:
                exact = solve(original, out, catalog, encoder, settings)
                template = solve(rotated, out, catalog, encoder, settings)
                miss = solve(changed, out, catalog, encoder, settings)
                print({key: value for key, value in (('first', first), ('exact', exact),
                                                      ('template', template), ('changed', miss))})
                self.assertEqual(exact['route'], 'exact')
                self.assertEqual(template['route'], 'template')
                self.assertEqual(miss['route'], 'fallback')
                self.assertEqual(catalog.client.count(catalog.collection).count, 1)
            for image_path in (original, rotated, changed):
                paths = artifacts(out, image_path.stem)
                self.assertTrue(all(path.is_file() for path in paths.values()))
                self.assertEqual(read_json(paths['geometry'])['plan_id'], image_path.stem)
            evaluation = root / 'evaluation'
            evaluation.mkdir()
            prepare_solve_output(out, evaluation)
            self.assertEqual(len(list(evaluation.glob('*.png'))), 9)

    @unittest.skipUnless(os.environ.get('LAYOUT_RETRIEVAL_MOS02_IMAGE'),
                         'Нужен локальный исходный mos_02.png из демонстрационного каталога')
    def test_real_bilinear_scale_and_closed_window(self):
        # У этого исходника известны координаты левого наружного окна.
        # Само изображение и полученные артефакты не включены в Git.
        with Image.open(os.environ['LAYOUT_RETRIEVAL_MOS02_IMAGE']) as source:
            image = source.convert('RGB')
        self.assertEqual(image.size, (1401, 1400))
        size = tuple(round(dim * 1.5) for dim in image.size)
        edited = np.array(image)
        edited[197:265, 413:661] = edited[197:265, 348:349]

        def has_window(geometry, scale=1):
            for opening in geometry['openings']:
                if opening['type'] == 'window':
                    x, y = np.mean(opening['geometry']['centerline'], axis=0) / scale
                    if 413 <= x <= 661 and 197 <= y <= 265:
                        return True
            return False

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'out'
            original, scaled, closed = (root / f'{name}.png'
                                        for name in ('original', 'scaled', 'closed'))
            image.save(original)
            image.resize(size, Image.Resampling.BILINEAR).save(scaled)
            Image.fromarray(edited).resize(size, Image.Resampling.BILINEAR).save(closed)
            encoder = Encoder(local_only=True)
            version = solver_version(FINAL_CONFIG)
            settings = deepcopy(SETTINGS)
            with Catalog(root / 'db', encoder.version, version, writable=True) as catalog:
                self.assertTrue(solve(original, out, catalog, encoder, settings)['enrolled'])
            self.assertTrue(has_window(read_json(artifacts(out, original.stem)['geometry'])))
            settings['database']['auto_enroll'] = False
            settings['allow_unverified'] = True
            with Catalog(root / 'db', encoder.version, version) as catalog:
                self.assertEqual(solve(scaled, out, catalog, encoder, settings)['route'], 'template')
                self.assertEqual(solve(closed, out, catalog, encoder, settings)['route'], 'fallback')
                self.assertEqual(catalog.client.count(catalog.collection).count, 1)
            self.assertFalse(has_window(read_json(artifacts(out, closed.stem)['geometry']), 1.5))


if __name__ == '__main__':
    unittest.main()
