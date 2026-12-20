"""Адаптер веб-интерфейса к существующему typical_layouts.solve."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import cv2
from PIL import Image, UnidentifiedImageError

from typical_layouts.database import Catalog
from typical_layouts.encoder import Encoder
from typical_layouts.pipeline import (
    FINAL_CONFIG, artifacts, original_solver, read_json, solve, solver_version,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "typical_layouts" / "config.json"
MAX_UPLOAD_MB = 20
MAX_PIXELS = 40_000_000


@dataclass
class Result:
    """Самодостаточный результат: временные файлы уже удалены."""

    filename: str
    original: bytes
    info: dict
    files: dict
    count: int

    def download_name(self, key):
        return f"{Path(self.filename).stem}_{key}{'.json' if key in ('geometry', 'review') else '.png'}"


def validate_image(data, filename):
    """Проверить реальный формат/размер и подготовить безопасное имя файла."""
    if not data or len(data) > MAX_UPLOAD_MB * 1024 ** 2:
        raise ValueError(f"Допустимый размер файла: до {MAX_UPLOAD_MB} МБ.")
    try:
        with Image.open(BytesIO(data)) as image:
            suffix = {"PNG": ".png", "JPEG": ".jpg"}.get(image.format)
            if suffix is None:
                raise ValueError("Поддерживаются только PNG и JPEG.")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Слишком большое разрешение (максимум 40 млн пикселей).")
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Изображение повреждено или не поддерживается.") from exc

    stem = Path(filename.replace("\\", "/")).stem
    stem = "".join(c for c in stem if c.isalnum() or c in "_-")[:100] or "plan"
    return stem + suffix


class Processor:
    """Один лениво загружаемый энкодер на процесс и последовательный доступ к Qdrant."""

    def __init__(self, db_path=ROOT / "layouts_db", *, encoder=None, solver=original_solver,
                 config=FINAL_CONFIG):
        self.db_path = Path(db_path)
        self.encoder = encoder if encoder is not None else Encoder(local_only=True)
        self.solver = solver
        self.config = Path(config)
        self.version = solver_version(self.config)
        self.lock = Lock()
        cv2.setNumThreads(1)

    def process(self, data, filename, *, auto_enroll=False,
                similarity_threshold=None, metadata=None):
        """Вызвать существующий модуль без изменения его логики и формата результата."""
        name = validate_image(data, filename)
        settings = read_json(CONFIG)
        settings["database"]["path"] = str(self.db_path)
        settings["database"]["auto_enroll"] = bool(auto_enroll)
        # В демонстрационном веб-интерфейсе все сохранённые эталоны
        # участвуют в поиске; геометрическая проверка остаётся обязательной.
        settings["allow_unverified"] = True
        if similarity_threshold is not None:
            if not 0 <= similarity_threshold <= 1:
                raise ValueError("Порог сходства должен быть от 0 до 1.")
            settings["similarity_threshold"] = similarity_threshold

        # Локальный Qdrant не допускает одновременного открытия одной базы.
        with self.lock, TemporaryDirectory(prefix="layout-ui-") as directory:
            root = Path(directory)
            image = root / name
            image.write_bytes(data)
            output = root / "output"
            with Catalog(self.db_path, self.encoder.version, self.version,
                         writable=settings["database"]["auto_enroll"]) as catalog:
                info = solve(image, output, catalog, self.encoder, settings,
                             config=self.config, metadata=metadata, solver=self.solver)
                count = catalog.client.count(catalog.collection).count if catalog.exists() else 0
            files = {key: path.read_bytes() for key, path in artifacts(output, image.stem).items()}
        return Result(name, data, info, files, count)
