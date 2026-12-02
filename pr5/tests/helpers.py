"""Спільне для тестів: штучний ембедер без моделі й мережі.

Вектор — хеш символьних триграм, нормалізований: тексти зі спільними
фрагментами слів виходять близькими. Це не якість моделі, а лише
детермінована заміна, щоб перевіряти логіку індексу й веб-рівня.
"""
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import embeddings  # noqa: E402

DIM = 256


def fake_vec(text: str) -> np.ndarray:
    t = f"  {text.lower()}  "
    v = np.zeros(DIM, dtype=np.float32)
    for i in range(len(t) - 2):
        v[zlib.crc32(t[i:i + 3].encode()) % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def install_fake_embeddings() -> None:
    embeddings.embed_passages = lambda texts: np.array([fake_vec(t) for t in texts], dtype=np.float32)
    embeddings.embed_query = lambda text: fake_vec(text)
    embeddings.warm_up = lambda: None
    embeddings.MODEL_NAME = "fake-model"
