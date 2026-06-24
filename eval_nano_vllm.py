#!/usr/bin/env python3
"""
eval_nano_vllm.py — nano-vllm 온디바이스 AI API 평가 파이프라인

Usage:
  python eval_nano_vllm.py --api-url http://localhost:8000
  python eval_nano_vllm.py --api-url http://localhost:8000 --max-samples 200
  python eval_nano_vllm.py --api-url http://localhost:8000 --throughput-only --concurrency 16
  python eval_nano_vllm.py --api-url http://localhost:8000 --bench kmmlu_pro kmmlu_redux
"""

import argparse
import getpass
import json
import os
import sys
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

from config import BENCHMARKS, THROUGHPUT_PROMPTS, ROOT
from client import NanoVLLMClient
from evaluator import eval_mcqa, eval_qa, run_throughput, print_summary


def main():
    parser = argparse.ArgumentParser(
        description="nano-vllm 온디바이스 AI API 평가 파이프라인"
    )
    parser.add_argument("--api-url", default=None,
                        help="nano-vllm API 서버 URL (미입력 시 대화형 입력)")
    parser.add_argument("--api-key", default=None,
                        help="API 인증 키 (환경변수 NANO_VLLM_API_KEY도 지원)")
    parser.add_argument("--model", default=None,
                        help="모델명 (미입력 시 /v1/models에서 자동 감지)")
    parser.add_argument("--bench", nargs="+",
                        choices=list(BENCHMARKS.keys()),
                        default=list(BENCHMARKS.keys()),
                        help="실행할 벤치마크 (기본: 전체)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="벤치마크당 최대 샘플 수 (기본: 전체)")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="동시 요청 수 (기본: 8)")
    parser.add_argument("--total-requests", type=int, default=40,
                        help="처리량 테스트 총 요청 수 (기본: 40)")
    parser.add_argument("--throughput-only", action="store_true",
                        help="처리량 측정만 실행")
    parser.add_argument("--accuracy-only", action="store_true",
                        help="정확도 평가만 실행")
    parser.add_argument("--timeout", type=int, default=120,
                        help="요청 타임아웃(초) (기본: 120)")
    parser.add_argument("--baseline", default=os.path.join(ROOT, "results", "baseline.json"),
                        help="비교용 베이스라인 JSON 경로")
    parser.add_argument("--output", default=None,
                        help="결과 저장 경로 (기본: results/nano_vllm_YYYYMMDD_HHMMSS.json)")
    args = parser.parse_args()

    if not args.api_url:
        default_url = "http://localhost:8000"
        raw = input(f"API URL [{default_url}]: ").strip()
        args.api_url = raw if raw else default_url

    api_key = args.api_key or os.environ.get("NANO_VLLM_API_KEY")
    if not api_key:
        raw = getpass.getpass("API Key (없으면 Enter 건너뜀): ").strip()
        api_key = raw if raw else None

    if args.output is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = os.path.join(ROOT, "results", f"nano_vllm_{ts}.json")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print("=" * 65)
    print("  nano-vllm 온디바이스 AI API 평가 파이프라인")
    print(f"  API URL   : {args.api_url}")
    print(f"  API Key   : {'설정됨 (' + api_key[:6] + '...)' if api_key else '없음'}")
    print(f"  벤치마크  : {', '.join(args.bench)}")
    print(f"  최대샘플  : {args.max_samples or '전체'}")
    print(f"  동시요청  : {args.concurrency}")
    print("=" * 65)

    client = NanoVLLMClient(args.api_url, model=args.model, api_key=api_key, timeout=args.timeout)
    print("\n[1/3] 서버 상태 확인 중...")
    if not client.health_check():
        print(f"[오류] 서버에 연결할 수 없습니다: {args.api_url}")
        sys.exit(1)
    print(f"  서버 정상 확인 ✓ (model={client.model})")

    results = {
        "api_url": args.api_url,
        "model": client.model,
        "timestamp": datetime.now().isoformat(),
        "args": vars(args),
        "benchmarks": {},
        "throughput": {},
        "perf_aggregate": None,
    }

    if not args.throughput_only:
        print(f"\n[2/3] 정확도 평가 ({len(args.bench)}개 벤치마크)")
        for bench_name in args.bench:
            cfg = BENCHMARKS[bench_name]
            print(f"\n  ▶ {bench_name} ({cfg['hf_id']}, type={cfg['type']})")
            try:
                if cfg["type"] == "mcqa":
                    r = eval_mcqa(client, cfg["hf_id"], args.max_samples, cfg["max_tokens"])
                elif cfg["type"] == "qa":
                    r = eval_qa(client, cfg["hf_id"], args.max_samples, cfg["max_tokens"])
                else:
                    r = {"error": f"지원하지 않는 타입: {cfg['type']}"}
            except Exception as e:
                import traceback
                traceback.print_exc()
                r = {"error": str(e)}
            results["benchmarks"][bench_name] = r

        scores = [
            r["score"] * BENCHMARKS[n]["weight"]
            for n, r in results["benchmarks"].items()
            if r.get("score") is not None
        ]
        weights = [
            BENCHMARKS[n]["weight"]
            for n, r in results["benchmarks"].items()
            if r.get("score") is not None
        ]
        if scores:
            results["perf_aggregate"] = round(sum(scores) / sum(weights), 4)
    else:
        print("\n[2/3] 정확도 평가 건너뜀 (--throughput-only)")

    if not args.accuracy_only:
        print(f"\n[3/3] 처리량 측정 (concurrency={args.concurrency}, total={args.total_requests})")
        try:
            results["throughput"] = run_throughput(
                client,
                THROUGHPUT_PROMPTS,
                concurrency=args.concurrency,
                total_requests=args.total_requests,
                max_tokens=256,
                warmup=3,
            )
        except Exception as e:
            import traceback
            traceback.print_exc()
            results["throughput"] = {"error": str(e)}
    else:
        print("\n[3/3] 처리량 측정 건너뜀 (--accuracy-only)")

    print_summary(results, baseline_path=args.baseline)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n결과 저장: {args.output}")


if __name__ == "__main__":
    main()
