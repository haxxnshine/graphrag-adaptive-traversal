"""
LLM-Guided Adaptive Graph Traversal for GraphRAG
프로젝트 전역 설정
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── 경로 설정 ──────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
GRAPH_DIR = os.path.join(BASE_DIR, "graphs")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ── 데이터셋 설정 ──────────────────────────────────────
MUSIQUE_TRAIN = os.path.join(DATA_DIR, "musique_ans_v1.0_train.jsonl")
MUSIQUE_DEV   = os.path.join(DATA_DIR, "musique_ans_v1.0_dev.jsonl")

# 실험에는 dev set 사용 (train은 그래프 구축 참고용)
# dev: 2,417개 질문 (2-hop/3-hop/4-hop 혼재)
EVAL_PATH = MUSIQUE_DEV

# ── 임베딩 설정 ───────────────────────────────────────
# 선택 1: OpenAI API (빠르고 품질 좋음, 비용 발생)
# 선택 2: sentence-transformers (로컬, 무료)
EMBEDDING_BACKEND = "openai"          # "openai" | "sentence_transformers"
OPENAI_EMBED_MODEL = "text-embedding-3-small"   # 가성비 최고
ST_MODEL = "sentence-transformers/all-mpnet-base-v2"  # 로컬 대안

# ── LLM 설정 (충분성 판단용) ──────────────────────────
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
LLM_MODEL = "gpt-4o-mini"            # 논문에서 명시한 모델
LLM_MAX_TOKENS = 5                   # YES/NO만 받으므로 최소화
LLM_TEMPERATURE = 0.0

# ── 알고리즘 하이퍼파라미터 ───────────────────────────
ALPHA = 0.5    # 노드 직접 유사도 가중치
BETA  = 0.4    # 이웃 구조(ctx) 유사도 가중치
GAMMA = 0.2    # 다양성 패널티 가중치
MAX_ITER = 10  # 최대 탐색 스텝

# ── 실험 설정 ─────────────────────────────────────────
SAMPLE_SIZE = 50   # 빠른 테스트용 (전체: None)
RANDOM_SEED = 42

# Ablation 모델 변형
ABLATION_CONFIGS = {
    "M_Full": {"use_ctx": True,  "use_div": True},   # 제안 방법 전체
    "M_A":    {"use_ctx": True,  "use_div": False},   # Div 제거
    "M_B":    {"use_ctx": False, "use_div": True},    # ctx 제거
    "M_C":    {"use_ctx": False, "use_div": False},   # 직접유사도만
}

# Baseline
FIXED_HOP_K_LIST = [1, 2, 3]