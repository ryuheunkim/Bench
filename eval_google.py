#!/usr/bin/env python3
"""
eval_google.py — Google Gemini API 평가 파이프라인

Usage:
  python eval_google.py
  python eval_google.py --model gemini-2.5-flash --api-key YOUR_KEY
  python eval_google.py --model gemini-2.5-pro --max-samples 100
  python eval_google.py --bench kmmlu_pro kmmlu_redux
  GEMINI_API_KEY=your_key python eval_google.py
"""

import argparse
import getpass
import json
import os
import sys
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

from config import BENCHMARKS, ROOT
from client import GeminiClient
from evaluator import eval_mcqa, eval_qa, print_summary


def main():
    parser = argparse.ArgumentParser(
        description="Google Gemini API 평가 파이프라인"
    )
    parser.add_argument("--model", default="gemini-2.5-flash",
                        help="Gemini 모델명 (기본: gemini-2.5-flash)")
    parser.add_argument("--api-key", default=None,
                        help="Gemini API 키 (환경변수 GEMINI_API_KEY도 지원)")
    parser.add_argument("--bench", nargs="+",
                        choices=list(BENCHMARKS.keys()),
                        default=list(BENCHMARKS.keys()),
                        help="실행할 벤치마크 (기본: 전체)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="벤치마크당 최대 샘플 수 (기본: 전체)")
    parser.add_argument("--timeout", type=int, default=120,
                        help="요청 타임아웃(초) (기본: 120)")
    parser.add_argument("--baseline", default=os.path.join(ROOT, "results", "baseline.json"),
                        help="비교용 베이스라인 JSON 경로")
    parser.add_argument("--output", default=None,
                        help="결과 저장 경로 (기본: results/google_YYYYMMDD_HHMMSS.json)")
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raw = getpass.getpass("Gemini API Key: ").strip()
        if not raw:
            print("[오류] API 키가 필요합니다.")
            sys.exit(1)
        api_key = raw

    if args.output is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = os.path.join(ROOT, "results", f"google_{ts}.json")
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print("=" * 65)
    print("  Google Gemini API 평가 파이프라인")
    print(f"  모델      : {args.model}")
    print(f"  API Key   : {api_key[:8]}...")
    print(f"  벤치마크  : {', '.join(args.bench)}")
    print(f"  최대샘플  : {args.max_samples or '전체'}")
    print("=" * 65)

    client = GeminiClient(model=args.model, api_key=api_key, timeout=args.timeout)
    print("\n[1/2] API 키 확인 중...")
    if not client.health_check():
        print("[오류] API 인증 실패. API 키를 확인하세요.")
        sys.exit(1)
    print("  API 연결 확인 ✓")

    results = {
        "provider": "google",
        "model": args.model,
        "timestamp": datetime.now().isoformat(),
        "args": vars(args),
        "benchmarks": {},
        "perf_aggregate": None,
    }

    print(f"\n[2/2] 정확도 평가 ({len(args.bench)}개 벤치마크)")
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

    print_summary(results, baseline_path=args.baseline)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n결과 저장: {args.output}")


if __name__ == "__main__":
    main()
