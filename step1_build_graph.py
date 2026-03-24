"""
Step 1: MuSiQue-Ans 데이터 로딩 & 지식 그래프 구축

실행:
    python step1_build_graph.py

출력:
    graphs/musique_graphs.pkl   — {qid: nx.Graph} 딕셔너리
    graphs/musique_meta.jsonl   — 질문/정답/hop_type 메타데이터
"""

import json
import pickle
import re
import os
from pathlib import Path
from typing import Optional

import networkx as nx
from tqdm import tqdm

# ── config import ──────────────────────────────────────
import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    MUSIQUE_DEV, GRAPH_DIR, SAMPLE_SIZE, RANDOM_SEED
)


# ══════════════════════════════════════════════════════
# 1-1. 데이터 로딩
# ══════════════════════════════════════════════════════

def load_musique(path: str, n: Optional[int] = None, seed: int = 42) -> list[dict]:
    """
    MuSiQue-Ans jsonl 파일 로딩.

    각 레코드 구조 (중요 필드만):
    {
      "id": "2hop__xxx",
      "question": "...",
      "answer": "...",
      "question_decomposition": [
          {"id": 1, "question": "...", "answer": "...", "paragraph_support_idx": 0},
          ...
      ],
      "paragraphs": [
          {"idx": 0, "title": "...", "paragraph_text": "...", "is_supporting": true},
          ...
      ]
    }
    """
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    if n is not None:
        import random
        random.seed(seed)
        data = random.sample(data, min(n, len(data)))

    print(f"[load] {len(data)}개 로딩 완료 from {path}")
    return data


# ══════════════════════════════════════════════════════
# 1-2. 그래프 구축 핵심 함수
# ══════════════════════════════════════════════════════

def extract_entities_from_title(title: str) -> str:
    """
    paragraph title을 엔티티 노드 이름으로 사용.
    ex) "Tony Stark" → "Tony Stark"
    MuSiQue는 Wikipedia 기반이라 title이 곧 엔티티.
    """
    return title.strip()


def extract_answer_entity(answer: str) -> str:
    """
    정답 텍스트를 엔티티로.
    짧고 명확한 경우 그대로 사용.
    """
    return answer.strip()


def build_graph_for_sample(sample: dict) -> nx.Graph:
    """
    MuSiQue 샘플 1개 → NetworkX 그래프 구축.

    전략 (방법 A):
    ─────────────
    1. supporting paragraphs의 title을 노드로 등록
    2. question_decomposition을 따라 노드 간 엣지 생성
       - sub_q[i]의 answer → sub_q[i+1]의 supporting paragraph로 연결
       - 관계 레이블: sub_q[i]의 질문 텍스트 (단순화)
    3. 각 노드에 paragraph_text를 속성으로 저장

    그래프 구조 예 (2-hop):
      [Paris] --"capital of"--> [France]
      [France] --"president of"--> [Emmanuel Macron]
    """
    G = nx.Graph()

    paragraphs = {p["idx"]: p for p in sample.get("paragraphs", [])}
    decomp = sample.get("question_decomposition", [])

    # ── 노드 등록: supporting paragraphs ─────────────
    for p in sample.get("paragraphs", []):
        if p.get("is_supporting", False):
            entity = extract_entities_from_title(p["title"])
            G.add_node(
                entity,
                text=p["paragraph_text"],
                title=p["title"],
                idx=p["idx"],
            )

    # ── 엣지 생성: question_decomposition 체인 ────────
    # decomp[i].answer가 decomp[i+1]의 supporting paragraph와 연결됨
    prev_answer_entity = None
    prev_sub_q = None

    for i, sub_q in enumerate(decomp):
        sub_answer = extract_answer_entity(sub_q.get("answer", ""))
        support_idx = sub_q.get("paragraph_support_idx")

        if support_idx is None or support_idx not in paragraphs:
            prev_answer_entity = sub_answer
            prev_sub_q = sub_q
            continue

        current_entity = extract_entities_from_title(
            paragraphs[support_idx]["title"]
        )

        # 첫 번째 sub_q: 질문 엔티티 → supporting paragraph 연결
        if i == 0:
            # 질문에서 시작 엔티티 추출 (첫 번째 supporting paragraph로 대체)
            relation = _simplify_relation(sub_q.get("question", ""))
            # 노드가 없으면 추가
            if current_entity not in G:
                para = paragraphs[support_idx]
                G.add_node(
                    current_entity,
                    text=para["paragraph_text"],
                    title=para["title"],
                    idx=para["idx"],
                )

        # 이전 answer → 현재 supporting paragraph 연결
        if prev_answer_entity and current_entity:
            # answer entity 노드가 없으면 텍스트만으로 추가
            if prev_answer_entity not in G:
                G.add_node(prev_answer_entity, text=prev_answer_entity)

            relation = _simplify_relation(
                prev_sub_q.get("question", "") if prev_sub_q else ""
            )
            G.add_edge(
                prev_answer_entity,
                current_entity,
                relation=relation,
                weight=1.0,
            )

        # 현재 answer → 다음 hop 준비
        # answer entity를 현재 supporting paragraph에 연결
        if sub_answer and current_entity and sub_answer != current_entity:
            if sub_answer not in G:
                G.add_node(sub_answer, text=sub_answer)
            relation = _simplify_relation(sub_q.get("question", ""))
            G.add_edge(current_entity, sub_answer, relation=relation, weight=1.0)

        prev_answer_entity = sub_answer
        prev_sub_q = sub_q

    # ── 고아 노드 처리: supporting paragraphs 간 co-occurrence 엣지 ──
    # 노드가 1개뿐이거나 엣지가 없는 경우 보완
    supporting_nodes = [
        extract_entities_from_title(p["title"])
        for p in sample["paragraphs"]
        if p.get("is_supporting", False)
    ]
    if len(G.edges()) == 0 and len(supporting_nodes) >= 2:
        for i in range(len(supporting_nodes) - 1):
            n1, n2 = supporting_nodes[i], supporting_nodes[i+1]
            if n1 in G and n2 in G:
                G.add_edge(n1, n2, relation="related", weight=0.5)

    return G


def _simplify_relation(question_text: str) -> str:
    """
    sub-question 텍스트에서 관계 레이블 추출 (간단화).
    "What is the capital of France?" → "capital of"
    """
    # 의문사 제거
    q = re.sub(r"^(what|who|where|when|which|how)\s+(is|are|was|were|did|does|do)\s+",
               "", question_text.lower()).strip()
    # 조각이 너무 길면 앞 4단어만
    words = q.split()
    if len(words) > 5:
        q = " ".join(words[:4])
    return q if q else "related"


# ══════════════════════════════════════════════════════
# 1-3. hop type 파싱
# ══════════════════════════════════════════════════════

def get_hop_type(sample_id: str) -> int:
    """
    "2hop__xxx" → 2
    "3hop__xxx" → 3
    "4hop__xxx" → 4
    """
    m = re.match(r"(\d+)hop", sample_id)
    return int(m.group(1)) if m else -1


# ══════════════════════════════════════════════════════
# 1-4. 전체 파이프라인
# ══════════════════════════════════════════════════════

def build_all_graphs(data: list[dict]) -> tuple[dict, list[dict]]:
    """
    전체 데이터에 대해 그래프 구축.

    Returns:
        graphs: {qid: nx.Graph}
        meta:   [{qid, question, answer, hop_type, n_nodes, n_edges}]
    """
    graphs = {}
    meta = []
    skipped = 0

    for sample in tqdm(data, desc="그래프 구축"):
        qid = sample["id"]
        G = build_graph_for_sample(sample)

        # 너무 작은 그래프는 스킵 (실험 품질 유지)
        if G.number_of_nodes() < 2:
            skipped += 1
            continue

        graphs[qid] = G
        meta.append({
            "qid": qid,
            "question": sample["question"],
            "answer": sample["answer"],
            "hop_type": get_hop_type(qid),
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
        })

    print(f"\n[build] 완료: {len(graphs)}개 그래프 생성 (스킵: {skipped}개)")
    _print_stats(meta)
    return graphs, meta


def _print_stats(meta: list[dict]):
    from collections import Counter
    hop_counts = Counter(m["hop_type"] for m in meta)
    print("\n── 데이터 통계 ──────────────────────────")
    for hop in sorted(hop_counts):
        subset = [m for m in meta if m["hop_type"] == hop]
        avg_nodes = sum(m["n_nodes"] for m in subset) / len(subset)
        avg_edges = sum(m["n_edges"] for m in subset) / len(subset)
        print(f"  {hop}-hop: {hop_counts[hop]}개 | "
              f"avg nodes={avg_nodes:.1f}, avg edges={avg_edges:.1f}")
    print("─────────────────────────────────────────\n")


# ══════════════════════════════════════════════════════
# 1-5. 저장/로딩
# ══════════════════════════════════════════════════════

def save_graphs(graphs: dict, meta: list[dict], prefix: str = "musique"):
    graph_path = os.path.join(GRAPH_DIR, f"{prefix}_graphs.pkl")
    meta_path  = os.path.join(GRAPH_DIR, f"{prefix}_meta.jsonl")

    with open(graph_path, "wb") as f:
        pickle.dump(graphs, f)

    with open(meta_path, "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"[save] 그래프 저장: {graph_path}")
    print(f"[save] 메타 저장:   {meta_path}")


def load_graphs(prefix: str = "musique") -> tuple[dict, list[dict]]:
    graph_path = os.path.join(GRAPH_DIR, f"{prefix}_graphs.pkl")
    meta_path  = os.path.join(GRAPH_DIR, f"{prefix}_meta.jsonl")

    with open(graph_path, "rb") as f:
        graphs = pickle.load(f)

    meta = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line.strip()))

    print(f"[load] {len(graphs)}개 그래프 로딩 완료")
    return graphs, meta


# ══════════════════════════════════════════════════════
# 메인
# ══════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=MUSIQUE_DEV, help="데이터 경로")
    parser.add_argument("--sample", type=int, default=SAMPLE_SIZE,
                        help="샘플 수 (None=전체)")
    parser.add_argument("--prefix", default="musique", help="저장 파일 prefix")
    args = parser.parse_args()

    # 1. 데이터 로딩
    data = load_musique(args.data, n=args.sample, seed=RANDOM_SEED)

    # 2. 그래프 구축
    graphs, meta = build_all_graphs(data)

    # 3. 저장
    save_graphs(graphs, meta, prefix=args.prefix)

    # 4. 샘플 확인
    print("\n── 샘플 그래프 확인 ──────────────────────")
    sample_id = list(graphs.keys())[0]
    G = graphs[sample_id]
    m = next(m for m in meta if m["qid"] == sample_id)
    print(f"  QID: {sample_id}")
    print(f"  질문: {m['question']}")
    print(f"  정답: {m['answer']}")
    print(f"  hop: {m['hop_type']}")
    print(f"  노드 ({G.number_of_nodes()}): {list(G.nodes())}")
    print(f"  엣지 ({G.number_of_edges()}):")
    for u, v, d in G.edges(data=True):
        print(f"    {u} --[{d.get('relation', '?')}]--> {v}")