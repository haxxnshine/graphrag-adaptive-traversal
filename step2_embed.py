"""
Step 2: 노드 임베딩 생성

실행:
    python step2_embed.py

출력:
    graphs/musique_embeddings.pkl  — {qid: {node_name: np.ndarray}}
"""

import os
import pickle
import time
from pathlib import Path
from typing import Union

import numpy as np
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    EMBEDDING_BACKEND, OPENAI_EMBED_MODEL, ST_MODEL,
    GRAPH_DIR, OPENAI_API_KEY
)


# ══════════════════════════════════════════════════════
# 2-1. 임베딩 백엔드
# ══════════════════════════════════════════════════════

class EmbeddingModel:
    """
    임베딩 모델 추상화.
    EMBEDDING_BACKEND 설정에 따라 OpenAI 또는 SentenceTransformers 사용.
    """

    def __init__(self, backend: str = EMBEDDING_BACKEND):
        self.backend = backend
        self._model = None
        self._setup()

    def _setup(self):
        if self.backend == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=OPENAI_API_KEY)
            print(f"[embed] OpenAI 임베딩: {OPENAI_EMBED_MODEL}")

        elif self.backend == "sentence_transformers":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(ST_MODEL)
            print(f"[embed] SentenceTransformers: {ST_MODEL}")

        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def encode(self, texts: list[str], batch_size: int = 100) -> np.ndarray:
        """
        텍스트 리스트 → (N, D) numpy 배열.
        """
        if self.backend == "openai":
            return self._encode_openai(texts, batch_size)
        else:
            return self._encode_st(texts, batch_size)

    def _encode_openai(self, texts: list[str], batch_size: int) -> np.ndarray:
        """
        OpenAI Embedding API 호출.
        Rate limit 대비 배치 처리 + 재시도 로직 포함.
        """
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            # 빈 텍스트 처리 (API 오류 방지)
            batch = [t if t.strip() else "<empty>" for t in batch]

            for attempt in range(3):
                try:
                    response = self._client.embeddings.create(
                        model=OPENAI_EMBED_MODEL,
                        input=batch,
                    )
                    embeddings = [e.embedding for e in response.data]
                    all_embeddings.extend(embeddings)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise e
                    wait = 2 ** attempt
                    print(f"[embed] API 오류, {wait}초 후 재시도: {e}")
                    time.sleep(wait)

        return np.array(all_embeddings, dtype=np.float32)

    def _encode_st(self, texts: list[str], batch_size: int) -> np.ndarray:
        """
        SentenceTransformers 로컬 인코딩.
        """
        return self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,   # 코사인 유사도 = 내적이 됨
        ).astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """단일 텍스트 임베딩."""
        return self.encode([text])[0]


# ══════════════════════════════════════════════════════
# 2-2. 코사인 유사도
# ══════════════════════════════════════════════════════

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    두 벡터 간 코사인 유사도.
    SentenceTransformers는 normalize_embeddings=True이므로 내적과 동일.
    OpenAI embedding도 정규화되어 있음.
    """
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    b_norm = b / (np.linalg.norm(b) + 1e-10)
    return float(np.dot(a_norm, b_norm))


def cosine_similarity_batch(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    query (D,) vs matrix (N, D) → similarities (N,).
    노드 선택 시 벡터화 연산으로 속도 향상.
    """
    query_norm = query / (np.linalg.norm(query) + 1e-10)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10
    matrix_norm = matrix / norms
    return (matrix_norm @ query_norm).astype(float)


# ══════════════════════════════════════════════════════
# 2-3. 그래프별 노드 임베딩 생성
# ══════════════════════════════════════════════════════

def get_node_text(G, node: str) -> str:
    """
    노드 텍스트 구성:
    - paragraph_text가 있으면 사용 (풍부한 컨텍스트)
    - 없으면 노드 이름(엔티티) 자체 사용
    """
    data = G.nodes[node]
    text = data.get("text", "")
    if not text:
        text = node
    # 너무 긴 텍스트는 잘라서 임베딩 (토큰 제한)
    return text[:512]


def embed_graphs(
    graphs: dict,
    embed_model: EmbeddingModel,
    cache_path: str = None,
) -> dict:
    """
    모든 그래프의 노드를 임베딩.

    Returns:
        embeddings: {
            qid: {
                node_name: np.ndarray (D,)
            }
        }

    캐시 지원: 이미 처리된 qid는 스킵.
    """
    # 캐시 로딩
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            embeddings = pickle.load(f)
        print(f"[embed] 캐시 로딩: {len(embeddings)}개 / {len(graphs)}개")
    else:
        embeddings = {}

    to_process = {qid: G for qid, G in graphs.items() if qid not in embeddings}
    if not to_process:
        print("[embed] 모두 캐시됨. 스킵.")
        return embeddings

    print(f"[embed] {len(to_process)}개 그래프 임베딩 시작...")

    for qid, G in tqdm(to_process.items(), desc="임베딩"):
        nodes = list(G.nodes())
        texts = [get_node_text(G, n) for n in nodes]

        vecs = embed_model.encode(texts)  # (N, D)

        embeddings[qid] = {
            node: vecs[i]
            for i, node in enumerate(nodes)
        }

        # 중간 저장 (100개마다)
        if cache_path and len(embeddings) % 100 == 0:
            _save_embeddings(embeddings, cache_path)

    # 최종 저장
    if cache_path:
        _save_embeddings(embeddings, cache_path)

    return embeddings


def _save_embeddings(embeddings: dict, path: str):
    with open(path, "wb") as f:
        pickle.dump(embeddings, f)


def load_embeddings(prefix: str = "musique") -> dict:
    path = os.path.join(GRAPH_DIR, f"{prefix}_embeddings.pkl")
    with open(path, "rb") as f:
        embeddings = pickle.load(f)
    print(f"[embed] {len(embeddings)}개 임베딩 로딩 완료")
    return embeddings


# ══════════════════════════════════════════════════════
# 메인
# ══════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="musique")
    parser.add_argument("--backend", default=EMBEDDING_BACKEND,
                        choices=["openai", "sentence_transformers"])
    args = parser.parse_args()

    # 그래프 로딩
    from step1_build_graph import load_graphs
    graphs, meta = load_graphs(prefix=args.prefix)

    # 임베딩 모델 초기화
    embed_model = EmbeddingModel(backend=args.backend)

    # 임베딩 생성
    cache_path = os.path.join(GRAPH_DIR, f"{args.prefix}_embeddings.pkl")
    embeddings = embed_graphs(graphs, embed_model, cache_path=cache_path)

    # 확인
    sample_qid = list(embeddings.keys())[0]
    sample_emb = embeddings[sample_qid]
    first_node = list(sample_emb.keys())[0]
    vec = sample_emb[first_node]
    print(f"\n[확인] QID: {sample_qid}")
    print(f"  노드: {first_node}")
    print(f"  임베딩 shape: {vec.shape}, dtype: {vec.dtype}")
    print(f"  L2 norm: {np.linalg.norm(vec):.4f}")