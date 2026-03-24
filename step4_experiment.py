"""
Step 4: 실험 실행 & 평가

실행:
    python step4_experiment.py --mode full      # 전체 실험
    python step4_experiment.py --mode ablation  # Ablation만
    python step4_experiment.py --mode baseline  # Baseline만
    python step4_experiment.py --mode quick     # 빠른 테스트 (10개)

출력:
    results/results_<timestamp>.json
    results/summary_<timestamp>.txt
"""

import json
import os
import time
import re
import string
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    ABLATION_CONFIGS, FIXED_HOP_K_LIST, RESULT_DIR, RANDOM_SEED,
    ALPHA, BETA, GAMMA, MAX_ITER,
)
from step1_build_graph import load_graphs
from step2_embed import EmbeddingModel, load_embeddings
from step3_traversal import (
    adaptive_graph_traversal, fixed_hop_traversal, SufficiencyJudge
)


# ══════════════════════════════════════════════════════
# 4-1. 평가 지표
# ══════════════════════════════════════════════════════

def normalize_answer(s: str) -> str:
    """
    SQuAD 스타일 정답 정규화.
    소문자, 구두점 제거, 관사 제거.
    """
    s = s.lower()
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    s = ''.join(ch for ch in s if ch not in string.punctuation)
    s = ' '.join(s.split())
    return s


def compute_f1(pred: str, gold: str) -> float:
    """Token-level F1 (SQuAD 공식 메트릭)."""
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()

    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_em(pred: str, gold: str) -> float:
    """Exact Match."""
    return float(normalize_answer(pred) == normalize_answer(gold))


def generate_answer(
    question: str,
    subgraph_nodes: set,
    G,
    judge: SufficiencyJudge,
) -> str:
    """
    수집된 서브그래프로 최종 답변 생성.
    논문 Algorithm 3.5 Step 5: answer ← LLM(q, Text(S*))
    """
    from step3_traversal import serialize_subgraph

    subgraph_text = serialize_subgraph(subgraph_nodes, G)

    system_msg = "당신은 지식 그래프 기반 질문-응답 시스템입니다. 주어진 정보에서 답을 찾아 간결하게 답하세요."
    user_msg = f"""질문: {question}

수집된 정보:
{subgraph_text}

위 정보를 바탕으로 질문에 답하세요. 답만 간결하게 출력하세요."""

    from openai import OpenAI
    from config import OPENAI_API_KEY, LLM_MODEL
    client = OpenAI(api_key=OPENAI_API_KEY)

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user",   "content": user_msg},
                ],
                max_tokens=50,
                temperature=0.0,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt == 2:
                return ""
            time.sleep(2 ** attempt)
    return ""


# ══════════════════════════════════════════════════════
# 4-2. 단일 샘플 평가
# ══════════════════════════════════════════════════════

def evaluate_sample(
    meta_item: dict,
    G,
    node_embeddings: dict,
    embed_model: EmbeddingModel,
    judge: SufficiencyJudge,
    method: str,
    method_config: dict,
    method_name: str = "",
) -> dict:
    """
    샘플 1개에 대한 평가 실행.

    method: "adaptive" | "fixed_hop_K"
    method_config:
        adaptive → {"use_ctx": bool, "use_div": bool}
        fixed_hop → {"k": int}
    """
    question = meta_item["question"]
    gold_answer = meta_item["answer"]
    hop_type = meta_item["hop_type"]

    start_time = time.time()

    if method == "adaptive":
        S_star, trace = adaptive_graph_traversal(
            question=question,
            G=G,
            node_embeddings=node_embeddings,
            embed_model=embed_model,
            judge=judge,
            max_iter=MAX_ITER,
            use_ctx=method_config.get("use_ctx", True),
            use_div=method_config.get("use_div", True),
        )
        n_steps = trace["n_steps"]
        stopped_by = trace["stopped_by"]

    else:  # fixed_hop
        k = method_config["k"]
        S_star = fixed_hop_traversal(
            question=question,
            G=G,
            node_embeddings=node_embeddings,
            embed_model=embed_model,
            k=k,
        )
        n_steps = k
        stopped_by = "fixed"

    elapsed = time.time() - start_time

    # 답변 생성
    pred_answer = generate_answer(question, S_star, G, judge)

    # 메트릭 계산
    f1 = compute_f1(pred_answer, gold_answer)
    em = compute_em(pred_answer, gold_answer)

    return {
        "qid": meta_item["qid"],
        "hop_type": hop_type,
        "method": method_name,
        "f1": f1,
        "em": em,
        "pred_answer": pred_answer,
        "gold_answer": gold_answer,
        "n_nodes_collected": len(S_star),
        "n_steps": n_steps,
        "stopped_by": stopped_by,
        "elapsed_sec": elapsed,
    }


# ══════════════════════════════════════════════════════
# 4-3. 전체 실험 실행
# ══════════════════════════════════════════════════════

def run_experiment(
    meta: list[dict],
    graphs: dict,
    embeddings: dict,
    embed_model: EmbeddingModel,
    mode: str = "full",
    n_samples: Optional[int] = None,
) -> dict:
    """
    전체 실험 실행.

    mode:
        "full"     — Ablation + Baseline 모두
        "ablation" — Ablation만
        "baseline" — Baseline만
        "quick"    — 10개 샘플 빠른 테스트
    """
    import random
    random.seed(RANDOM_SEED)

    # 샘플 선택
    valid_meta = [m for m in meta if m["qid"] in graphs and m["qid"] in embeddings]

    if mode == "quick":
        valid_meta = valid_meta[:10]
    elif n_samples:
        valid_meta = random.sample(valid_meta, min(n_samples, len(valid_meta)))

    print(f"[exp] {len(valid_meta)}개 샘플로 실험 시작 (mode={mode})")

    # 실험할 방법 목록 구성
    methods = []

    # if mode in ("full", "ablation"):
    #     for name, cfg in ABLATION_CONFIGS.items():
    #         methods.append(("adaptive", name, cfg))

    # if mode in ("full", "baseline"):
    #     for k in FIXED_HOP_K_LIST:
    #         methods.append(("fixed_hop", f"Fixed_hop_K{k}", {"k": k}))

    if mode in ("full", "ablation", "quick"):
        for name, cfg in ABLATION_CONFIGS.items():
            methods.append(("adaptive", name, cfg))

    if mode in ("full", "baseline", "quick"):
        for k in FIXED_HOP_K_LIST:
            methods.append(("fixed_hop", f"Fixed_hop_K{k}", {"k": k}))

    print(f"[exp] 실험 방법: {[m[1] for m in methods]}")

    # SufficiencyJudge 1개 공유 (비용 절감)
    judge = SufficiencyJudge()

    all_results = []

    for method_type, method_name, method_config in methods:
        print(f"\n{'='*50}")
        print(f"  방법: {method_name}")
        print(f"{'='*50}")

        method_results = []

        for m in tqdm(valid_meta, desc=method_name):
            qid = m["qid"]
            G = graphs[qid]
            node_emb = embeddings[qid]

            try:
                result = evaluate_sample(
                    meta_item=m,
                    G=G,
                    node_embeddings=node_emb,
                    embed_model=embed_model,
                    judge=judge,
                    method=method_type,
                    method_config=method_config,
                    method_name=method_name,
                )
                method_results.append(result)
                all_results.append(result)

            except Exception as e:
                print(f"[exp] 오류 ({qid}): {e}")
                continue

        # 방법별 중간 결과 출력
        _print_method_summary(method_name, method_results)

    # LLM 비용 통계
    llm_stats = judge.get_stats()
    print(f"\n[LLM 비용] 총 호출: {llm_stats['llm_calls']}회, "
          f"총 토큰: {llm_stats['total_tokens']}, "
          f"평균 토큰/호출: {llm_stats['avg_tokens_per_call']:.1f}")

    return {
        "results": all_results,
        "llm_stats": llm_stats,
        "n_samples": len(valid_meta),
        "mode": mode,
    }


def _print_method_summary(method_name: str, results: list[dict]):
    if not results:
        return

    # 전체 평균
    avg_f1 = np.mean([r["f1"] for r in results])
    avg_em = np.mean([r["em"] for r in results])

    # hop별 평균
    hop_f1 = defaultdict(list)
    for r in results:
        hop_f1[r["hop_type"]].append(r["f1"])

    print(f"\n  ── {method_name} 결과 ──")
    print(f"  전체 F1: {avg_f1:.4f} | EM: {avg_em:.4f} | N={len(results)}")
    for hop in sorted(hop_f1):
        hf1 = np.mean(hop_f1[hop])
        print(f"  {hop}-hop F1: {hf1:.4f} (N={len(hop_f1[hop])})")


# ══════════════════════════════════════════════════════
# 4-4. 결과 저장 & 요약표 출력
# ══════════════════════════════════════════════════════

def save_results(experiment_output: dict):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # JSON 저장
    json_path = os.path.join(RESULT_DIR, f"results_{ts}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(experiment_output, f, ensure_ascii=False, indent=2)
    print(f"\n[save] {json_path}")

    # 요약표 생성
    summary = build_summary_table(experiment_output["results"])
    txt_path = os.path.join(RESULT_DIR, f"summary_{ts}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"[save] {txt_path}")
    print("\n" + summary)


def build_summary_table(results: list[dict]) -> str:
    """
    논문 Table 1 형태로 요약표 생성.

    방법          전체 F1   2-hop F1   3-hop F1   4-hop F1
    ──────────────────────────────────────────────────────
    M_Full        0.xxxx    0.xxxx     0.xxxx     0.xxxx
    M_A           ...
    ...
    Fixed_hop_K2  ...
    """
    # 방법 × hop별 집계
    method_hop_f1 = defaultdict(lambda: defaultdict(list))
    methods_order = []

    for r in results:
        method = r["method"]
        hop = r["hop_type"]
        method_hop_f1[method][hop].append(r["f1"])
        if method not in methods_order:
            methods_order.append(method)

    hops = sorted({r["hop_type"] for r in results})
    hop_headers = "\t".join([f"{h}-hop F1" for h in hops])

    lines = [
        "방법\t\t전체 F1\t" + hop_headers,
        "─" * 70,
    ]

    for method in methods_order:
        all_f1 = [f1 for h in hops for f1 in method_hop_f1[method][h]]
        avg_f1 = np.mean(all_f1) if all_f1 else 0.0

        hop_f1_vals = "\t".join([
            f"{np.mean(method_hop_f1[method][h]):.4f}"
            if method_hop_f1[method][h] else "  -  "
            for h in hops
        ])

        lines.append(f"{method:<20}\t{avg_f1:.4f}\t{hop_f1_vals}")

    return "\n".join(lines)


# ══════════════════════════════════════════════════════
# 메인
# ══════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="quick",
                        choices=["full", "ablation", "baseline", "quick"])
    parser.add_argument("--prefix", default="musique")
    parser.add_argument("--n_samples", type=int, default=None)
    args = parser.parse_args()

    # 데이터 로딩
    print("=" * 50)
    print("데이터 로딩 중...")
    graphs, meta = load_graphs(prefix=args.prefix)
    embeddings = load_embeddings(prefix=args.prefix)
    embed_model = EmbeddingModel()

    # 실험 실행
    print("\n실험 시작!")
    output = run_experiment(
        meta=meta,
        graphs=graphs,
        embeddings=embeddings,
        embed_model=embed_model,
        mode=args.mode,
        n_samples=args.n_samples,
    )

    # 결과 저장
    save_results(output)