"""
Step 3: 핵심 탐색 알고리즘 구현

논문 섹션 3.2 ~ 3.5 구현:
  - Score 함수 (방향 결정)
  - LLM 충분성 판단 Suf (깊이 결정)
  - 전체 탐색 루프

실행: step4_experiment.py에서 import하여 사용
"""

import json
import time
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
from openai import OpenAI

import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    ALPHA, BETA, GAMMA, MAX_ITER,
    LLM_MODEL, LLM_MAX_TOKENS, LLM_TEMPERATURE, OPENAI_API_KEY,
)
from step2_embed import cosine_similarity, cosine_similarity_batch, EmbeddingModel


# ══════════════════════════════════════════════════════
# 3-1. 컨텍스트 임베딩 E(ctx(v))
# ══════════════════════════════════════════════════════

def compute_context_embedding(
    v: str,
    G: nx.Graph,
    node_embeddings: dict[str, np.ndarray],
    q_emb: np.ndarray,
) -> np.ndarray:
    """
    논문 수식 3.2: E(ctx(v)) = Σ_{u ∈ N(v)} w(u) · E(u)

    w(u) = sim(E(q), E(u)) / Σ_{u' ∈ N(v)} sim(E(q), E(u'))

    Parameters:
        v: 대상 노드
        G: 지식 그래프
        node_embeddings: {node: embedding}
        q_emb: 질문 임베딩

    Returns:
        ctx_emb: 가중 평균 이웃 임베딩 (D,)
        질문과 관련 없는 이웃은 자동으로 낮은 가중치 부여
    """
    neighbors = list(G.neighbors(v))

    # 이웃이 없으면 노드 자체 임베딩 반환
    if not neighbors:
        return node_embeddings.get(v, np.zeros(len(q_emb)))

    # 임베딩이 있는 이웃만 필터링
    valid_neighbors = [u for u in neighbors if u in node_embeddings]
    if not valid_neighbors:
        return node_embeddings.get(v, np.zeros(len(q_emb)))

    # 이웃 임베딩 행렬 (M, D)
    neighbor_embs = np.stack([node_embeddings[u] for u in valid_neighbors])

    # w(u) = sim(E(q), E(u)) 계산 (벡터화)
    sims = cosine_similarity_batch(q_emb, neighbor_embs)  # (M,)

    # 음수 유사도 클리핑 (softmax 대신 단순 정규화)
    sims = np.clip(sims, 0, None)

    sim_sum = sims.sum()
    if sim_sum < 1e-10:
        # 모두 0이면 균등 가중치
        weights = np.ones(len(valid_neighbors)) / len(valid_neighbors)
    else:
        weights = sims / sim_sum  # 정규화 → 합 = 1

    # 가중 평균: Σ w(u) · E(u)
    ctx_emb = (weights[:, None] * neighbor_embs).sum(axis=0)
    return ctx_emb.astype(np.float32)


# ══════════════════════════════════════════════════════
# 3-2. 노드 관련성 스코어 Score(v; q, S_t)
# ══════════════════════════════════════════════════════

def compute_score(
    v: str,
    q_emb: np.ndarray,
    S_t: set[str],
    G: nx.Graph,
    node_embeddings: dict[str, np.ndarray],
    use_ctx: bool = True,
    use_div: bool = True,
    alpha: float = ALPHA,
    beta: float = BETA,
    gamma: float = GAMMA,
) -> float:
    """
    논문 수식 3.3:
    Score(v; q, S_t) = α·sim(E(q), E(v))
                     + β·sim(E(q), E(ctx(v)))
                     − γ·Div(v, S_t)

    Parameters:
        v: 후보 노드
        q_emb: 질문 임베딩
        S_t: 현재까지 수집된 노드 집합
        G: 지식 그래프
        node_embeddings: 노드 임베딩
        use_ctx: False이면 ctx 항 제거 (Ablation M-B)
        use_div: False이면 Div 항 제거 (Ablation M-A)
        alpha, beta, gamma: 가중치

    Returns:
        score: float
    """
    if v not in node_embeddings:
        return -float('inf')

    v_emb = node_embeddings[v]

    # ── 항 1: 노드 직접 유사도 ──────────────────────
    sim_direct = cosine_similarity(q_emb, v_emb)

    # ── 항 2: 이웃 구조(ctx) 유사도 ─────────────────
    if use_ctx:
        ctx_emb = compute_context_embedding(v, G, node_embeddings, q_emb)
        sim_ctx = cosine_similarity(q_emb, ctx_emb)
    else:
        sim_ctx = 0.0

    # ── 항 3: 다양성 패널티 Div(v, S_t) ─────────────
    # Div(v, S_t) = max_{u ∈ S_t} sim(E(v), E(u))
    if use_div and S_t:
        visited_embs = np.stack([
            node_embeddings[u] for u in S_t if u in node_embeddings
        ])
        if len(visited_embs) > 0:
            sims_to_visited = cosine_similarity_batch(v_emb, visited_embs)
            div = float(sims_to_visited.max())
        else:
            div = 0.0
    else:
        div = 0.0

    score = alpha * sim_direct + beta * sim_ctx - gamma * div
    return score


# ══════════════════════════════════════════════════════
# 3-3. LLM 충분성 판단 Suf(q, S_t)
# ══════════════════════════════════════════════════════

def serialize_subgraph(S_t: set[str], G: nx.Graph) -> str:
    """
    서브그래프 S_t를 LLM이 읽을 수 있는 트리플 텍스트로 직렬화.

    출력 예:
        Tony Stark --[invented]--> Iron Man Suit
        Iron Man Suit --[powered by]--> Arc Reactor
        Arc Reactor: The Arc Reactor is a miniaturized...
    """
    lines = []

    # 엣지 트리플
    for u, v, data in G.edges(data=True):
        if u in S_t and v in S_t:
            relation = data.get("relation", "related")
            lines.append(f"{u} --[{relation}]--> {v}")

    # 노드 설명 (있는 경우)
    for node in S_t:
        if node in G.nodes:
            text = G.nodes[node].get("text", "")
            if text and text != node:
                # 설명은 앞 200자만 (토큰 절약)
                lines.append(f"{node}: {text[:200]}")

    return "\n".join(lines) if lines else "(정보 없음)"


SUFFICIENCY_SYSTEM_PROMPT = """당신은 질문-응답 시스템입니다.
주어진 정보가 질문에 답하기에 충분한지 판단하세요.
충분하면 'YES', 부족하면 'NO'만 답하세요."""

SUFFICIENCY_USER_TEMPLATE = """질문: {question}

수집된 정보:
{subgraph_text}

이 정보로 질문에 답할 수 있습니까?"""


class SufficiencyJudge:
    """
    LLM 기반 충분성 판단기.
    비용 절감을 위해 max_tokens=5 (YES/NO만 받음).
    """

    def __init__(self, model: str = LLM_MODEL):
        self._client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = model
        self.call_count = 0
        self.total_tokens = 0

    def judge(self, question: str, S_t: set[str], G: nx.Graph) -> bool:
        """
        Returns:
            True  → 충분 (탐색 중단)
            False → 부족 (탐색 계속)
        """
        subgraph_text = serialize_subgraph(S_t, G)

        user_msg = SUFFICIENCY_USER_TEMPLATE.format(
            question=question,
            subgraph_text=subgraph_text,
        )

        for attempt in range(3):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SUFFICIENCY_SYSTEM_PROMPT},
                        {"role": "user",   "content": user_msg},
                    ],
                    max_tokens=LLM_MAX_TOKENS,
                    temperature=LLM_TEMPERATURE,
                )
                answer = response.choices[0].message.content.strip().upper()
                self.call_count += 1
                self.total_tokens += response.usage.total_tokens

                return answer.startswith("YES")

            except Exception as e:
                if attempt == 2:
                    print(f"[suf] LLM 오류 (3회 실패): {e}")
                    return False  # 실패 시 탐색 계속
                time.sleep(2 ** attempt)

        return False

    def get_stats(self) -> dict:
        return {
            "llm_calls": self.call_count,
            "total_tokens": self.total_tokens,
            "avg_tokens_per_call": (
                self.total_tokens / self.call_count if self.call_count > 0 else 0
            ),
        }


# ══════════════════════════════════════════════════════
# 3-4. 전체 탐색 알고리즘 (Algorithm 3.5)
# ══════════════════════════════════════════════════════

def adaptive_graph_traversal(
    question: str,
    G: nx.Graph,
    node_embeddings: dict[str, np.ndarray],
    embed_model: EmbeddingModel,
    judge: SufficiencyJudge,
    max_iter: int = MAX_ITER,
    use_ctx: bool = True,
    use_div: bool = True,
    alpha: float = ALPHA,
    beta: float = BETA,
    gamma: float = GAMMA,
) -> tuple[set[str], dict]:
    """
    논문 Algorithm 3.5: LLM-Guided Adaptive Graph Traversal

    Input:
        question: 자연어 질문
        G: 지식 그래프 (NetworkX)
        node_embeddings: {node: embedding}
        embed_model: 질문 임베딩용
        judge: LLM 충분성 판단기
        use_ctx, use_div: Ablation 제어 플래그

    Output:
        S_star: 최종 서브그래프 노드 집합
        trace: 탐색 과정 기록 (분석용)
    """
    trace = {
        "steps": [],
        "stopped_by": None,  # "llm_yes" | "max_iter" | "no_frontier"
        "n_steps": 0,
    }

    nodes = list(G.nodes())
    if not nodes:
        trace["stopped_by"] = "empty_graph"
        return set(), trace

    # ── Step 0: 시드 노드 초기화 ─────────────────────
    q_emb = embed_model.encode_single(question)

    # argmax_{v ∈ V} sim(E(q), E(v))
    all_embs = np.stack([
        node_embeddings.get(n, np.zeros_like(q_emb)) for n in nodes
    ])
    sims = cosine_similarity_batch(q_emb, all_embs)
    seed_idx = int(np.argmax(sims))
    seed_node = nodes[seed_idx]

    S_t = {seed_node}
    trace["steps"].append({
        "step": 0,
        "action": "seed",
        "node": seed_node,
        "score": float(sims[seed_idx]),
    })

    # ── 탐색 루프 ─────────────────────────────────────
    for t in range(max_iter):

        # Step a: 서브그래프 직렬화
        # Step b: LLM 충분성 판단
        sufficient = judge.judge(question, S_t, G)

        # Step c: 충분하면 중단
        if sufficient:
            trace["stopped_by"] = "llm_yes"
            trace["n_steps"] = t + 1
            break

        # Step d: 프론티어 C(S_t) 구성
        # C(S_t) = {u ∈ V \ S_t | ∃v ∈ S_t, (v, u) ∈ E}
        frontier = set()
        for v in S_t:
            for u in G.neighbors(v):
                if u not in S_t:
                    frontier.add(u)

        if not frontier:
            trace["stopped_by"] = "no_frontier"
            trace["n_steps"] = t + 1
            break

        # Step e: 방향 결정 — argmax Score
        best_node = None
        best_score = -float('inf')
        for v in frontier:
            score = compute_score(
                v, q_emb, S_t, G, node_embeddings,
                use_ctx=use_ctx, use_div=use_div,
                alpha=alpha, beta=beta, gamma=gamma,
            )
            if score > best_score:
                best_score = score
                best_node = v

        if best_node is None:
            trace["stopped_by"] = "no_valid_candidate"
            trace["n_steps"] = t + 1
            break

        # Step f: 서브그래프 확장
        S_t = S_t | {best_node}

        trace["steps"].append({
            "step": t + 1,
            "action": "expand",
            "node": best_node,
            "score": best_score,
            "frontier_size": len(frontier),
        })

    else:
        # MAX_ITER 도달
        trace["stopped_by"] = "max_iter"
        trace["n_steps"] = max_iter

    return S_t, trace


# ══════════════════════════════════════════════════════
# 3-5. Fixed-hop Baseline
# ══════════════════════════════════════════════════════

def fixed_hop_traversal(
    question: str,
    G: nx.Graph,
    node_embeddings: dict[str, np.ndarray],
    embed_model: EmbeddingModel,
    k: int = 2,
) -> set[str]:
    """
    Fixed-hop K 베이스라인.
    시드 노드에서 BFS로 k-hop 이웃 전체 수집.
    질문 의미 반영 없음.
    """
    nodes = list(G.nodes())
    if not nodes:
        return set()

    q_emb = embed_model.encode_single(question)
    all_embs = np.stack([
        node_embeddings.get(n, np.zeros_like(q_emb)) for n in nodes
    ])
    sims = cosine_similarity_batch(q_emb, all_embs)
    seed_node = nodes[int(np.argmax(sims))]

    # BFS k-hop
    S = {seed_node}
    current_frontier = {seed_node}

    for _ in range(k):
        next_frontier = set()
        for v in current_frontier:
            for u in G.neighbors(v):
                if u not in S:
                    next_frontier.add(u)
                    S.add(u)
        current_frontier = next_frontier
        if not current_frontier:
            break

    return S