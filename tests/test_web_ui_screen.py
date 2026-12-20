"""Проверка виджетов Streamlit без браузера и загрузки тяжёлых весов."""
from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from test_web_ui import as_png
from test_layout_retrieval import plan
from web_ui.service import Result

APP = Path(__file__).resolve().parents[1] / "web_ui" / "app.py"


class ScreenTests(TestCase):
    def setUp(self):
        if find_spec("streamlit") is None:
            self.skipTest("Установите requirements-web.txt для проверки интерфейса.")
        from streamlit.testing.v1 import AppTest
        self.app = AppTest.from_file(str(APP))

    def test_initial_controls_and_metadata(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.title[0].value, "Распознавание планировок")
        self.assertTrue(self.app.button[0].disabled)
        self.assertEqual([box.value for box in self.app.checkbox], [False])
        self.assertEqual(self.app.slider[0].value, 0.8)
        self.app.checkbox[0].check().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.text_input), 5)

    def test_uploaded_result_and_rerun(self):
        data = as_png(plan())

        class Upload:
            name = "plan.png"

            def getvalue(self):
                return data

        class DemoProcessor:
            calls = 0

            def process(self, image, filename, **kwargs):
                self.calls += 1
                return Result(filename, image, {"route": "template", "verified": False,
                                                "elapsed_seconds": 0.9, "similarity": 0.99,
                                                "geometry_score": 1.0, "local_geometry_score": 1.0},
                              {"overlay": data, "mask": data, "geometry": b"{}", "review": b"{}"}, 100)

        import streamlit as st
        demo = DemoProcessor()
        with patch("streamlit.file_uploader", return_value=Upload()), patch("web_ui.service.Processor", return_value=demo):
            self.app.run()
            self.assertFalse(self.app.button[0].disabled)
            self.app.button[0].click().run()
            self.assertFalse(self.app.exception)
            self.assertEqual(self.app.metric[0].value, "Найден эталон")
            self.assertEqual(self.app.metric[2].value, "100")
            self.assertFalse(self.app.warning)
            self.assertEqual(len(self.app.get("download_button")), 4)
            self.app.run()
            self.assertFalse(self.app.exception)
            self.assertEqual(demo.calls, 1)
        st.cache_resource.clear()
