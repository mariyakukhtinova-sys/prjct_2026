"""DINOv2: один эмбеддинг на планировку независимо от поворота и отражения."""
import numpy as np
from PIL import Image

MODEL = 'facebook/dinov2-small'
REVISION = 'ed25f3a31f01632728cabb09d1542f84ab7b0056'
# Версия включает не только веса, но и способ получения эмбеддинга.
PREPROCESS_VERSION = 'ink-d4-mean-v1'


class Encoder:
    def __init__(self, model=MODEL, revision=REVISION, local_only=False):
        self.model = model
        self.revision = revision
        self.local_only = local_only
        self._net = None
        self.version = f'{model}@{revision}:{PREPROCESS_VERSION}'

    def load(self):
        if self._net is None:
            import torch
            from transformers import AutoImageProcessor, Dinov2Model

            # Только официальные веса в safetensors, без загрузки стороннего кода.
            torch.set_num_threads(4)
            self._processor = AutoImageProcessor.from_pretrained(
                self.model, revision=self.revision, local_files_only=self.local_only, use_fast=False)
            self._net = Dinov2Model.from_pretrained(
                self.model, revision=self.revision, local_files_only=self.local_only,
                use_safetensors=True).eval()
        return self._net

    def __call__(self, ink):
        """Нормализованное среднее CLS-эмбеддингов восьми ориентаций изображения."""
        import torch

        model = self.load()
        image = 255 * (1 - ink.astype(np.uint8))
        views = [Image.fromarray(np.ascontiguousarray(np.rot90(variant, k))).convert('RGB')
                 for variant in (image, np.fliplr(image)) for k in range(4)]
        batch = self._processor(images=views, return_tensors='pt')
        with torch.inference_mode():
            vectors = model(**batch).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(vectors, dim=-1)
            vector = torch.nn.functional.normalize(vectors.mean(dim=0), dim=0)
        return vector.cpu().numpy().astype(np.float32).tolist()
