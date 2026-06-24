# nano-vllm 평가 파이프라인

nano-vllm 서버에 올려진 모델을 **정확도**와 **처리량** 두 축으로 평가하는 스크립트입니다.

---

## 파일 구조

```
client_benchmark_sender/
├── config.py          # HF 토큰, 벤치마크 목록, 처리량 테스트 프롬프트
├── client.py          # API 클라이언트 (chat / chat_stream)
├── environment.yml          # 가상환경 목록
├── dataset.py         # HuggingFace 데이터셋 로드 및 스코어링
├── evaluator.py       # 정확도·처리량 평가 로직, 결과 출력
└── eval_nano_vllm.py  # 진입점 (CLI 인자 처리 → 평가 실행)
```

---

## 사전 준비

### 1. 콘다 가상환경 생성 및 활성화

```bash
# 가상환경 생성 (Python 3.10 권장)
conda create -n bench python=3.10 -y

# 가상환경 활성화
conda activate bench
```

### 2. 패키지 설치

```bash
pip install requests datasets
```

### 3. HuggingFace 토큰 설정

[config.py](config.py) 상단의 `HF_TOKEN` 변수에 발급받은 토큰을 직접 입력합니다.

```python
# config.py
HF_TOKEN = "hf_여기에_토큰_입력"
```

> 토큰 발급: https://huggingface.co/settings/tokens

### 4. nano-vllm 서버 실행

평가 대상 서버가 미리 실행되어 있어야 합니다. ngrok 등으로 외부에 노출된 URL도 사용 가능합니다.

---

## 기본 사용법

```bash
python eval_nano_vllm.py --api-url <서버_URL>
```

URL은 `/v1` 포함/미포함 모두 동작합니다.

```bash
# 두 형태 모두 가능
python eval_nano_vllm.py --api-url http://localhost:8000
python eval_nano_vllm.py --api-url http://localhost:8000/v1
```

`--api-url`을 생략하면 실행 시 직접 입력하는 대화형 모드로 동작합니다.

---

## 주요 옵션

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--api-url` | (대화형 입력) | 서버 URL |
| `--api-key` | 없음 | Bearer 인증 키. 환경변수 `NANO_VLLM_API_KEY`도 지원 |
| `--model` | 자동 감지 | 모델명. 미입력 시 `/v1/models`에서 자동 읽음 |
| `--bench` | 전체 | 실행할 벤치마크 선택 (`kmmlu_pro` `kmmlu_redux` `ko_longrag`) |
| `--max-samples` | 전체 | 벤치마크당 최대 샘플 수 (빠른 검증용) |
| `--concurrency` | 8 | 동시 처리량 측정 시 병렬 요청 수 |
| `--total-requests` | 40 | 처리량 측정 총 요청 수 |
| `--throughput-only` | — | 처리량 측정만 실행 (정확도 평가 생략) |
| `--accuracy-only` | — | 정확도 평가만 실행 (처리량 측정 생략) |
| `--timeout` | 120 | 요청 타임아웃 (초) |
| `--baseline` | `results/baseline.json` | 비교 기준 파일 경로 |
| `--output` | `results/nano_vllm_YYYYMMDD_HHMMSS.json` | 결과 저장 경로 |

---

## 사용 예시

### 전체 평가 (정확도 + 처리량)

```bash
python eval_nano_vllm.py --api-url http://localhost:8000
```

### 빠른 검증 — 벤치마크당 200개 샘플만

```bash
python eval_nano_vllm.py --api-url http://localhost:8000 --max-samples 200
```

### 특정 벤치마크만 선택

```bash
# KMMLU-Pro + KMMLU-Redux만
python eval_nano_vllm.py --api-url http://localhost:8000 --bench kmmlu_pro kmmlu_redux

# Ko-LongRAG만
python eval_nano_vllm.py --api-url http://localhost:8000 --bench ko_longrag
```

### 처리량만 측정 (concurrency 조정)

```bash
python eval_nano_vllm.py --api-url http://localhost:8000 --throughput-only --concurrency 16
```

### 정확도만 평가

```bash
python eval_nano_vllm.py --api-url http://localhost:8000 --accuracy-only
```

### ngrok URL + API 키 사용

```bash
python eval_nano_vllm.py \
  --api-url https://xxxx.ngrok-free.app \
  --api-key my-secret-key
```

---

## 평가 항목

### 정확도 (Accuracy)

| 벤치마크 | HuggingFace ID | 형식 | 지표 |
|----------|---------------|------|------|
| `kmmlu_pro` | LGAI-EXAONE/KMMLU-Pro | 5지선다 (MCQA) | Accuracy |
| `kmmlu_redux` | LGAI-EXAONE/KMMLU-Redux | 5지선다 (MCQA) | Accuracy |
| `ko_longrag` | LGAI-EXAONE/Ko-LongRAG | 자유형 QA | Token-level F1 |

### 처리량 (Throughput)

| 지표 | 설명 |
|------|------|
| **TTFT** | 첫 토큰 도착 시간 (ms). 스트리밍으로 측정 |
| **순차 tok/s** | 요청 1개씩 순서대로 처리할 때의 토큰 처리 속도 |
| **순차 ms/tok** | 토큰 1개 생성에 걸리는 평균 시간 |
| **동시 tok/s** | `--concurrency` 개의 요청을 동시에 보낼 때의 토큰 처리량 |
| **레이턴시 p50/p95** | 전체 요청의 50번째·95번째 백분위 응답 시간 |

---

## 결과 파일

평가가 끝나면 `results/` 폴더에 JSON이 자동 저장됩니다.

```json
{
  "api_url": "http://localhost:8000",
  "model": "Qwen3-0.6B",
  "timestamp": "2026-06-24T13:00:00",
  "benchmarks": {
    "kmmlu_pro": { "score": 0.4521, "correct": 1276, "total": 2822 },
    "kmmlu_redux": { "score": 0.4810, "total": 1630 },
    "ko_longrag": { "score": 0.3120, "total": 500 }
  },
  "throughput": {
    "sequential": { "tokens_per_sec": 42.3, "ms_per_token": 23.6 },
    "ttft": { "avg_ms": 312.1, "p50_ms": 298.4 },
    "concurrent": { "tokens_per_sec": 187.5, "latency_p95_ms": 4210.0 }
  },
  "perf_aggregate": 0.4484
}
```

`--baseline` 옵션으로 이전 결과와 점수·속도를 비교할 수 있습니다.

```bash
python eval_nano_vllm.py --api-url http://localhost:8000 \
  --baseline results/nano_vllm_20260101_120000.json
```

---

## 설정 변경

### 벤치마크 추가 / 수정

[config.py](config.py)의 `BENCHMARKS` 딕셔너리를 수정합니다.

```python
BENCHMARKS = {
    "my_bench": {
        "hf_id": "username/dataset-name",
        "type": "mcqa",   # "mcqa" 또는 "qa"
        "weight": 1.0,    # 집계 점수 가중치
        "max_tokens": 512,
    },
    ...
}
```

### 처리량 테스트 프롬프트 변경

[config.py](config.py)의 `THROUGHPUT_PROMPTS` 리스트를 원하는 문장으로 교체합니다.

### HuggingFace 토큰 변경

[config.py](config.py)의 `HF_TOKEN`을 수정합니다.
