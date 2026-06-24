import json
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from client import NanoVLLMClient
from dataset import (
    load_mcqa_benchmark, format_mcqa_messages, parse_mcqa_answer, score_mcqa,
    load_qa_benchmark, format_qa_messages, compute_f1, score_qa, _strip_thinking,
)

MAX_CONSECUTIVE_ERRORS = 5


def eval_mcqa(client: NanoVLLMClient, hf_id: str, max_samples: int, max_tokens: int) -> dict:
    samples = load_mcqa_benchmark(hf_id, max_samples)
    if not samples:
        return {"error": "데이터 로드 실패"}

    predictions, references, raw_outputs = [], [], []
    gen_tokens_total = 0
    consecutive_errors = 0
    t0 = time.perf_counter()

    for i, sample in enumerate(samples):
        messages = format_mcqa_messages(sample)
        try:
            result = client.chat(messages, max_tokens=max_tokens)
            text = result["text"]
            gen_tokens_total += result["completion_tokens"]
            parsed = parse_mcqa_answer(text)
            consecutive_errors = 0
        except Exception as e:
            text, parsed = "", ""
            consecutive_errors += 1
            print(f"    [오류] 샘플 {i}: {e}")
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"    [중단] 연속 오류 {MAX_CONSECUTIVE_ERRORS}회 — 서버 문제로 평가 중단")
                break

        predictions.append(parsed)
        references.append(sample["answer"])
        raw_outputs.append(text)

        if (i + 1) % 50 == 0 or i < 5:
            acc_so_far = score_mcqa(predictions, references)
            print(f"    [{i+1}/{len(samples)}] 현재 정확도={acc_so_far:.4f}")

    elapsed = time.perf_counter() - t0
    accuracy = score_mcqa(predictions, references)
    correct = sum(p == r for p, r in zip(predictions, references))

    print(f"\n  정확도: {accuracy:.4f} ({correct}/{len(samples)})")
    print(f"  소요시간: {elapsed:.1f}s | 생성토큰: {gen_tokens_total} | "
          f"{gen_tokens_total/elapsed:.1f} tok/s")
    print("  --- 예시 (처음 5개) ---")
    for i in range(min(5, len(samples))):
        mark = "✓" if predictions[i] == references[i] else "✗"
        print(f"  [{mark}] pred={predictions[i]} ref={references[i]} | '{raw_outputs[i][:60].strip()}'")

    return {
        "score": round(accuracy, 4),
        "correct": correct,
        "total": len(samples),
        "gen_tokens": gen_tokens_total,
        "elapsed_s": round(elapsed, 2),
        "tokens_per_sec": round(gen_tokens_total / elapsed, 2) if elapsed > 0 else 0,
    }


def eval_qa(client: NanoVLLMClient, hf_id: str, max_samples: int, max_tokens: int) -> dict:
    samples = load_qa_benchmark(hf_id, max_samples)
    if not samples:
        return {"error": "데이터 로드 실패"}

    predictions, references = [], []
    gen_tokens_total = 0
    consecutive_errors = 0
    t0 = time.perf_counter()

    for i, sample in enumerate(samples):
        messages = format_qa_messages(sample)
        try:
            result = client.chat(messages, max_tokens=max_tokens)
            text = _strip_thinking(result["text"]).strip()
            first_line = text.split("\n")[0].strip()
            gen_tokens_total += result["completion_tokens"]
            consecutive_errors = 0
        except Exception as e:
            first_line = ""
            consecutive_errors += 1
            print(f"    [오류] 샘플 {i}: {e}")
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"    [중단] 연속 오류 {MAX_CONSECUTIVE_ERRORS}회 — 서버 문제로 평가 중단")
                break

        predictions.append(first_line)
        references.append(sample["answer"])

        if (i + 1) % 20 == 0 or i < 3:
            f1_so_far = score_qa(predictions, references)
            print(f"    [{i+1}/{len(samples)}] 현재 F1={f1_so_far:.4f}")

    elapsed = time.perf_counter() - t0
    f1 = score_qa(predictions, references)

    print(f"\n  F1: {f1:.4f}")
    print(f"  소요시간: {elapsed:.1f}s | 생성토큰: {gen_tokens_total}")
    print("  --- 예시 (처음 3개) ---")
    for i in range(min(3, len(samples))):
        score_i = compute_f1(predictions[i], references[i])
        print(f"  [F1={score_i:.3f}] pred='{predictions[i][:70]}' | ref='{references[i][:70]}'")

    return {
        "score": round(f1, 4),
        "total": len(samples),
        "gen_tokens": gen_tokens_total,
        "elapsed_s": round(elapsed, 2),
        "tokens_per_sec": round(gen_tokens_total / elapsed, 2) if elapsed > 0 else 0,
    }


def run_throughput(
    client: NanoVLLMClient,
    prompts: list,
    concurrency: int,
    total_requests: int,
    max_tokens: int = 256,
    warmup: int = 3,
) -> dict:
    messages_list = [[{"role": "user", "content": p}] for p in prompts]

    def _request(idx):
        msg = messages_list[idx % len(messages_list)]
        t0 = time.perf_counter()
        result = client.chat(msg, max_tokens=max_tokens)
        elapsed = time.perf_counter() - t0
        return result["completion_tokens"], elapsed

    print(f"  [워밍업] {warmup}개 요청...")
    for i in range(warmup):
        _request(i)

    print(f"  [순차 레이턴시] {len(prompts)}개 요청...")
    seq_times, seq_tokens = [], []
    for prompt in prompts:
        msg = [{"role": "user", "content": prompt}]
        t0 = time.perf_counter()
        result = client.chat(msg, max_tokens=max_tokens)
        elapsed = time.perf_counter() - t0
        seq_times.append(elapsed)
        seq_tokens.append(result["completion_tokens"])

    seq_total_toks = sum(seq_tokens)
    seq_total_time = sum(seq_times)
    seq_avg_ms_per_tok = (seq_total_time / seq_total_toks * 1000) if seq_total_toks > 0 else 0
    seq_tps = seq_total_toks / seq_total_time if seq_total_time > 0 else 0

    print(f"    순차: {seq_total_toks}tok / {seq_total_time:.2f}s "
          f"= {seq_tps:.1f} tok/s ({seq_avg_ms_per_tok:.2f} ms/tok)")

    print(f"  [TTFT 측정] 스트리밍 {len(prompts)}개...")
    ttft_values = []
    for prompt in prompts:
        msg = [{"role": "user", "content": prompt}]
        try:
            result = client.chat_stream(msg, max_tokens=max_tokens)
            if result["ttft_s"] is not None:
                ttft_values.append(result["ttft_s"])
        except Exception as e:
            print(f"    [TTFT 오류] {e}")

    ttft_avg = sum(ttft_values) / len(ttft_values) if ttft_values else None
    ttft_p50 = sorted(ttft_values)[len(ttft_values) // 2] if ttft_values else None
    if ttft_values:
        print(f"    TTFT avg={ttft_avg*1000:.1f}ms, p50={ttft_p50*1000:.1f}ms")

    print(f"  [동시 처리량] concurrency={concurrency}, total={total_requests}개 요청...")
    all_latencies, all_tokens = [], []
    lock = threading.Lock()

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(_request, i) for i in range(total_requests)]
        for fut in as_completed(futures):
            try:
                toks, lat = fut.result()
                with lock:
                    all_latencies.append(lat)
                    all_tokens.append(toks)
            except Exception as e:
                print(f"    [오류] {e}")
    wall_end = time.perf_counter()

    wall_time = wall_end - wall_start
    total_toks = sum(all_tokens)
    concurrent_tps = total_toks / wall_time if wall_time > 0 else 0

    lat_sorted = sorted(all_latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0
    p95 = lat_sorted[int(len(lat_sorted) * 0.95)] if lat_sorted else 0
    p99 = lat_sorted[int(len(lat_sorted) * 0.99)] if lat_sorted else 0
    avg_lat = sum(all_latencies) / len(all_latencies) if all_latencies else 0

    print(f"    동시: {total_toks}tok / {wall_time:.2f}s = {concurrent_tps:.1f} tok/s")
    print(f"    레이턴시 avg={avg_lat*1000:.0f}ms "
          f"p50={p50*1000:.0f}ms p95={p95*1000:.0f}ms p99={p99*1000:.0f}ms")

    return {
        "sequential": {
            "tokens_per_sec": round(seq_tps, 2),
            "ms_per_token": round(seq_avg_ms_per_tok, 3),
            "total_tokens": seq_total_toks,
            "total_time_s": round(seq_total_time, 3),
        },
        "ttft": {
            "avg_ms": round(ttft_avg * 1000, 2) if ttft_avg else None,
            "p50_ms": round(ttft_p50 * 1000, 2) if ttft_p50 else None,
            "samples": len(ttft_values),
        },
        "concurrent": {
            "concurrency": concurrency,
            "total_requests": total_requests,
            "tokens_per_sec": round(concurrent_tps, 2),
            "wall_time_s": round(wall_time, 3),
            "total_tokens": total_toks,
            "latency_avg_ms": round(avg_lat * 1000, 1),
            "latency_p50_ms": round(p50 * 1000, 1),
            "latency_p95_ms": round(p95 * 1000, 1),
            "latency_p99_ms": round(p99 * 1000, 1),
        },
    }


def print_summary(results: dict, baseline_path: str = None):
    baseline = None
    if baseline_path and os.path.exists(baseline_path):
        with open(baseline_path) as f:
            baseline = json.load(f)

    print("\n" + "=" * 65)
    print("  평가 결과 요약")
    print("=" * 65)

    bench_results = results.get("benchmarks", {})
    if bench_results:
        scores = []
        print(f"\n{'벤치마크':<20} {'점수':>8} {'tok/s':>8} {'샘플':>6}")
        print(f"{'-'*20} {'-'*8} {'-'*8} {'-'*6}")
        for name, r in bench_results.items():
            score = r.get("score")
            tps = r.get("tokens_per_sec", 0)
            total = r.get("total", 0)
            err = r.get("error", "")
            if err:
                print(f"{name:<20} {'ERROR':>8}")
            else:
                score_str = f"{score:.4f}" if score is not None else "N/A"
                print(f"{name:<20} {score_str:>8} {tps:>8.1f} {total:>6}")
                if score is not None:
                    scores.append(score)

        if scores:
            agg = sum(scores) / len(scores)
            print(f"\n  집계 점수 (단순 평균): {agg:.4f}")
            if baseline:
                base_agg = baseline.get("perf_aggregate") or 0
                delta = agg - base_agg
                sign = "+" if delta >= 0 else ""
                print(f"  베이스라인 대비: {sign}{delta:.4f} (baseline={base_agg:.4f})")

    tput = results.get("throughput", {})
    if tput:
        seq = tput.get("sequential", {})
        con = tput.get("concurrent", {})
        ttft = tput.get("ttft", {})
        print(f"\n{'처리량 지표':<30} {'값':>12}")
        print(f"{'-'*30} {'-'*12}")
        print(f"{'순차 tok/s':<30} {seq.get('tokens_per_sec', 0):>12.1f}")
        print(f"{'순차 ms/tok':<30} {seq.get('ms_per_token', 0):>12.3f}")
        if ttft.get("avg_ms"):
            print(f"{'TTFT avg (ms)':<30} {ttft['avg_ms']:>12.1f}")
            print(f"{'TTFT p50  (ms)':<30} {ttft.get('p50_ms', 0):>12.1f}")
        con_label = f"동시 tok/s (c={con.get('concurrency', 0)})"
        print(f"{con_label:<30} {con.get('tokens_per_sec', 0):>12.1f}")
        print(f"{'동시 레이턴시 avg (ms)':<30} {con.get('latency_avg_ms', 0):>12.1f}")
        print(f"{'동시 레이턴시 p95 (ms)':<30} {con.get('latency_p95_ms', 0):>12.1f}")

        if baseline:
            base_tps = baseline.get("speed", {}).get("tokens_per_sec", 0)
            cur_tps = seq.get("tokens_per_sec", 0)
            if base_tps > 0 and cur_tps > 0:
                ratio = cur_tps / base_tps
                print(f"\n  속도 비율 vs 베이스라인: {ratio:.3f}x ({base_tps:.1f} → {cur_tps:.1f} tok/s)")

    print("=" * 65)
