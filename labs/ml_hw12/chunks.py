"""Фрагменты ML-HW11 и стабильные идентификаторы ML-HW12.

Берём уже нарезанные куски до 256 токенов Qwen из архива индексов.
chunk_id — K и порядковый номер в этом архиве. doc_id — R и позиция резюме
в корпусе из 400 документов. Порядок в архиве не пересчитывается.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .config import EMBEDDINGS


def repo_root():
    env = os.getenv("HW11_REPO_DIR") or os.getenv("HW12_REPO_DIR")
    if env:
        return Path(env).resolve()
    start = Path(__file__).resolve()
    for directory in (start.parent, *start.parents):
        if (directory / "data" / "ML-HW11" / "indices.zip").is_file():
            return directory
    return start.parents[2]


def normalize(text):
    return (text or "").casefold().replace("ё", "е")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    category: str
    text: str
    source_index: str
    source_file: str
    tokens: int

    @property
    def link(self):
        file_part = self.source_file or "файл резюме в data/ML-HW11/resumes_selected_raw"
        return f"{self.chunk_id} → {self.doc_id}, исходная запись {self.source_index}, {file_part}"

    @property
    def shown(self):
        """Текст для поиска BM25 и для модели: внутренний номер архива заменён на публичный R.

        У первых 18 резюме в тексте уже стоит «Кандидат №N». У остальных заголовок
        хранит исходный index, например «Резюме R62» при публичном id R80.
        Векторы MiniLM посчитаны по исходному тексту и здесь не переписываются.
        """
        internal = f"R{self.source_index}"
        if internal == self.doc_id:
            return self.text
        return re.sub(rf"\b{re.escape(internal)}\b", self.doc_id, self.text)


@dataclass(frozen=True)
class ChunkStore:
    chunks: tuple[Chunk, ...]
    embeddings: np.ndarray
    fingerprint: str
    chars_per_token: float
    archive: str

    def by_id(self):
        return {chunk.chunk_id: chunk for chunk in self.chunks}


def _archive_members(archive: ZipFile):
    names = archive.namelist()
    chunks = next(name for name in names if name.endswith("longrag_chunks-256/documents.json"))
    folder = chunks.rsplit("documents.json", 1)[0]
    return folder


def _source_file(root: Path, doc_number: int):
    folder = root / "data" / "ML-HW11" / "resumes_selected_raw"
    matches = sorted(folder.glob(f"candidate_{doc_number:03d}_*.txt"))
    if not matches:
        return ""
    return matches[0].relative_to(root).as_posix()


def load_store(root=None):
    root = Path(root) if root else repo_root()
    archive_path = Path(os.getenv("HW11_INDEX_BUNDLE", str(root / "data" / "ML-HW11" / "indices.zip")))
    with ZipFile(archive_path) as archive:
        folder = _archive_members(archive)
        documents = json.loads(archive.read(folder + "documents.json"))
        rows = list(csv.DictReader(io.StringIO(archive.read(folder + "meta.csv").decode("utf-8-sig"))))
        with archive.open(folder + "embeddings.npy") as stream:
            embeddings = np.load(stream, allow_pickle=False)
    if len(documents) != len(rows) or embeddings.shape[0] != len(rows):
        raise ValueError("В архиве ML-HW11 не совпали тексты, метаданные и векторы фрагментов.")
    if embeddings.shape[1] != 384 or embeddings.dtype != np.float32:
        raise ValueError("Ожидаются векторы MiniLM размера 384 и типа float32.")
    longest = max(len(text) for text in documents)
    chars_per_token = max(longest / 256, 1)
    chunks = []
    for number, (text, row) in enumerate(zip(documents, rows, strict=True)):
        if text != row["text"]:
            raise ValueError(f"Текст фрагмента {number} разошёлся с meta.csv.")
        doc_number = int(row["candidate_id"])
        chunks.append(Chunk(
            chunk_id=f"K{number:04d}",
            doc_id=f"R{doc_number}",
            category=row["class"],
            text=text,
            source_index=str(row["index"]),
            source_file=_source_file(root, doc_number),
            tokens=max(1, round(len(text) / chars_per_token)),
        ))
    digest = hashlib.sha256("\n".join(chunk.chunk_id + chunk.text for chunk in chunks).encode()).hexdigest()[:16]
    return ChunkStore(tuple(chunks), embeddings, digest, chars_per_token, str(archive_path))


def subset(store, doc_ids):
    wanted = set(doc_ids)
    positions = [i for i, chunk in enumerate(store.chunks) if chunk.doc_id in wanted]
    chunks = tuple(store.chunks[i] for i in positions)
    vectors = np.ascontiguousarray(store.embeddings[positions])
    return ChunkStore(chunks, vectors, store.fingerprint + "-sub", store.chars_per_token, store.archive)
