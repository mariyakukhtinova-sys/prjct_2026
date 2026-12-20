"""Проверка веб-адаптера с настоящим локальным каталогом и тестовым решателем."""
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from test_layout_retrieval import META, FakeEncoder, fake_geometry, plan, transformed
from typical_layouts.pipeline import artifacts, write_json
from web_ui.service import Processor, validate_image


def as_png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class WebProcessorTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / "solution.json"
        write_json(self.config, {"repair_gaps": False})
        self.encoder = FakeEncoder()
        self.encoder.version = "web-test"
        self.calls = 0
        self.processor = Processor(self.root / "db", encoder=self.encoder,
                                   solver=self.fake_solver, config=self.config)

    def fake_solver(self, image, out, config):
        self.calls += 1
        paths = artifacts(out, image.stem)
        with Image.open(image) as original:
            size = original.size
            original.save(paths["overlay"])
        Image.new("RGB", size).save(paths["mask"])
        write_json(paths["geometry"], fake_geometry(image.stem, size))
        write_json(paths["review"], {"repaired_wall_pixels": 0})

    def test_default_and_downloads(self):
        result = self.processor.process(as_png(plan()), "../../flat.png")
        self.assertEqual(result.info["route"], "fallback")
        self.assertEqual(result.count, 0)
        self.assertFalse((self.root / "db").exists())
        self.assertEqual(set(result.files), {"mask", "geometry", "overlay", "review"})
        self.assertEqual(json.loads(result.files["geometry"])["plan_id"], "flat")
        self.assertEqual(result.download_name("geometry"), "flat_geometry.json")
        self.assertEqual(self.encoder.calls, 0)
        self.assertEqual(json.loads(result.files["review"])["retrieval"]["route"], "fallback")

    def test_enroll_and_retrieve(self):
        data = as_png(plan())
        first = self.processor.process(data, "reference.png", auto_enroll=True, metadata=META)
        self.assertTrue(first.info["enrolled"])
        self.assertEqual(first.count, 1)
        exact = self.processor.process(data, "copy.png")
        self.assertEqual(exact.info["route"], "exact")
        self.assertEqual(exact.info["reference_id"], first.info["reference_id"])
        self.assertEqual(exact.count, 1)
        self.assertEqual(self.calls, 1)
        self.assertEqual(json.loads(exact.files["geometry"])["plan_id"], "copy")

        query = self.processor.process(as_png(transformed(plan())), "rotated.png",
                                       allow_unverified=True)
        self.assertEqual(query.info["route"], "template")
        self.assertEqual(query.info["reference_id"], first.info["reference_id"])
        self.assertEqual(json.loads(query.files["geometry"])["width"], 340)
        self.assertEqual(self.calls, 1)

        changed = plan()
        ImageDraw.Draw(changed).line((130, 65, 130, 140), fill="black", width=4)
        unknown = self.processor.process(as_png(changed), "changed.png", allow_unverified=True)
        self.assertEqual(unknown.info["route"], "fallback")
        self.assertEqual(unknown.count, 1)
        self.assertEqual(self.calls, 2)

    def test_metadata_filter_is_not_bypassed(self):
        restricted = self.processor.process(as_png(plan()), "flat.png", auto_enroll=True,
                                            metadata={**META, "license": "CC BY-NC 4.0"})
        self.assertFalse(restricted.info["enrolled"])
        self.assertEqual(restricted.count, 0)
        self.assertIn("enrollment_skipped", restricted.info)

    def test_upload_and_threshold_validation(self):
        with self.assertRaises(ValueError):
            self.processor.process(b"not an image", "bad.png")
        self.assertEqual(validate_image(as_png(plan()), "..\\..\\name.jpg"), "name.png")
        with self.assertRaises(ValueError):
            self.processor.process(as_png(plan()), "flat.png", similarity_threshold=2)


if __name__ == "__main__":
    unittest.main()
