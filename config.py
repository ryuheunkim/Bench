import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

HF_TOKEN = "API키 입력"

BENCHMARKS = {
    "kmmlu_pro": {
        "hf_id": "LGAI-EXAONE/KMMLU-Pro",
        "type": "mcqa",
        "weight": 1.0,
        "max_tokens": 512,
    },
    "kmmlu_redux": {
        "hf_id": "LGAI-EXAONE/KMMLU-Redux",
        "type": "mcqa",
        "weight": 1.0,
        "max_tokens": 512,
    },
    "ko_longrag": {
        "hf_id": "LGAI-EXAONE/Ko-LongRAG",
        "type": "qa",
        "weight": 1.0,
        "max_tokens": 256,
    },
}

THROUGHPUT_PROMPTS = [
    "대한민국의 수도는 어디인가요?",
    "What is machine learning?",
    "Python에서 리스트를 정렬하는 방법을 설명해주세요.",
    "인공지능의 장점과 단점을 설명해주세요.",
    "Write a Python function to calculate fibonacci numbers.",
    "지구온난화의 원인과 해결방안은 무엇인가요?",
    "Explain quantum computing in simple terms.",
    "한국의 전통 음식에 대해 소개해주세요.",
]
