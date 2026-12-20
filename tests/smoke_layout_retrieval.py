"""Явный интеграционный тест с настоящими весами: запускать отдельно от быстрых тестов."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import ImageDraw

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


if __name__ == '__main__':
    unittest.main()
