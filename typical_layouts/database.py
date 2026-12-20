"""Локальная Qdrant: эмбеддинги, геометрия, метаданные и кеш артефактов."""
import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models


def pixels_hash(image):
    """Одинаковый RGB в разных форматах кодирования — один ключ."""
    digest = hashlib.sha256(f'{image.width}x{image.height}:RGB:'.encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


class Catalog:
    def __init__(self, path, encoder_version, solver_version, writable=False):
        self.path = Path(path)
        self.writable = writable
        self.solver_version = solver_version
        self.encoder_version = encoder_version
        key = hashlib.sha256(encoder_version.encode()).hexdigest()[:20]
        self.collection = f'layouts_{key}'
        # Пустую базу при обычном solve не создаём.
        self.client = QdrantClient(path=str(self.path)) if writable or self.path.exists() else None

    def close(self):
        if self.client is not None:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def exists(self):
        return self.client is not None and self.client.collection_exists(self.collection)

    def point_id(self, digest):
        return str(uuid5(NAMESPACE_URL, f'{self.solver_version}:{digest}'))

    def exact(self, digest):
        if not self.exists():
            return None
        found = self.client.retrieve(self.collection, [self.point_id(digest)], with_payload=True)
        return found[0] if found else None

    def candidates(self, vector, limit, threshold, allow_unverified=False):
        if not self.exists():
            return []
        conditions = [models.FieldCondition(key='solver_version',
                                           match=models.MatchValue(value=self.solver_version)),
                      models.FieldCondition(key='template_eligible', match=models.MatchValue(value=True))]
        if not allow_unverified:
            conditions.append(models.FieldCondition(key='verified', match=models.MatchValue(value=True)))
        return self.client.query_points(self.collection, query=vector, limit=limit,
                                        query_filter=models.Filter(must=conditions),
                                        score_threshold=threshold, with_payload=True).points

    def manifest(self):
        """Снимок состава и содержимого локального каталога для воспроизводимой оценки."""
        if not self.exists():
            return []
        rows, offset = [], None
        while True:
            points, offset = self.client.scroll(self.collection, limit=16, offset=offset,
                                                with_payload=True, with_vectors=True)
            for point in points:
                payload = point.payload
                raw = json.dumps([payload, point.vector], sort_keys=True, ensure_ascii=False).encode('utf-8')
                rows.append({'id': str(point.id), 'image_hash': payload.get('image_hash'),
                             'encoder_version': payload.get('encoder_version'),
                             'solver_version': payload.get('solver_version'),
                             'content_sha256': hashlib.sha256(raw).hexdigest()})
            if offset is None:
                break
        return sorted(rows, key=lambda row: row['id'])

    def add(self, digest, vector, payload):
        if not self.writable:
            raise PermissionError('Наполнение базы отключено')
        if not self.exists():
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(
                size=len(vector), distance=models.Distance.COSINE))
        attributes = {**payload, 'image_hash': digest, 'encoder_version': self.encoder_version,
                      'solver_version': self.solver_version, 'verified': False}
        self.client.upsert(self.collection, points=[models.PointStruct(
            id=self.point_id(digest), vector=vector, payload=attributes)], wait=True)

    def update_existing(self, point, metadata, mark_verified=False):
        if not self.writable:
            raise PermissionError('Наполнение базы отключено')
        updates = {key: value for key, value in metadata.items() if value is not None}
        if mark_verified:
            updates['verified'] = True
        if updates:
            self.client.set_payload(self.collection, payload=updates, points=[point.id], wait=True)
        return {**point.payload, **updates}
