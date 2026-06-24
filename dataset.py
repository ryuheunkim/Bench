import re
from collections import Counter

from config import HF_TOKEN


def _detect_col(ds, candidates):
    cols = ds.column_names
    for c in candidates:
        if c in cols:
            return c
    return None


def _load_dataset(hf_id):
    from datasets import load_dataset, get_dataset_config_names, concatenate_datasets

    tok = HF_TOKEN or None

    for split in ["test", "validation", "train"]:
        try:
            return load_dataset(hf_id, split=split, token=tok)
        except Exception:
            continue

    try:
        info = load_dataset(hf_id, token=tok)
        return info[list(info.keys())[0]]
    except Exception:
        pass

    try:
        configs = get_dataset_config_names(hf_id, token=tok)
        if configs:
            parts = []
            for cfg in configs:
                for split in ["test", "validation", "train"]:
                    try:
                        part = load_dataset(hf_id, cfg, split=split, token=tok)
                        parts.append(part)
                        break
                    except Exception:
                        continue
            if parts:
                print(f"  [데이터셋] config {len(configs)}개 병합: {configs[:3]}{'...' if len(configs)>3 else ''}")
                return concatenate_datasets(parts)
    except Exception:
        pass

    for cfg in ["default", "ko", "korean"]:
        for split in ["test", "validation", "train"]:
            try:
                return load_dataset(hf_id, cfg, split=split, token=tok)
            except Exception:
                continue

    raise RuntimeError(f"데이터셋 로드 실패: {hf_id}")


# ── MCQA ──────────────────────────────────────────────────────────────────────

def load_mcqa_benchmark(hf_id: str, max_samples: int = None) -> list:
    ds = _load_dataset(hf_id)
    if max_samples and len(ds) > max_samples:
        ds = ds.select(range(max_samples))

    q_col = _detect_col(ds, ["question", "query", "input", "prompt", "problem"])
    c_col = _detect_col(ds, ["choices", "options", "candidates", "choice"])
    a_col = _detect_col(ds, ["answer", "label", "correct", "answer_key", "gold", "solution"])

    print(f"  [MCQA] 컬럼: q={q_col}, c={c_col}, a={a_col} | 샘플={len(ds)}")

    samples = []
    for row in ds:
        question = str(row.get(q_col, "")) if q_col else ""
        choices = row.get(c_col, []) if c_col else []
        answer_raw = row.get(a_col, "") if a_col else ""

        if isinstance(choices, dict):
            choices = list(choices.values())
        elif isinstance(choices, str):
            choices = [c.strip() for c in choices.split("\n") if c.strip()]

        answer = ""
        if isinstance(answer_raw, int):
            answer = chr(ord("A") + answer_raw)
        elif isinstance(answer_raw, str):
            s = answer_raw.strip()
            if s.isdigit():
                idx = int(s)
                if 1 <= idx <= len(choices):
                    answer = chr(ord("A") + idx - 1)
                else:
                    answer = chr(ord("A") + min(max(idx, 0), len(choices) - 1))
            elif s and s[0].upper() in "ABCDE":
                answer = s[0].upper()
            else:
                answer = s.upper()

        samples.append({"question": question, "choices": choices, "answer": answer})

    dist = Counter(s["answer"] for s in samples)
    print(f"  [MCQA] 정답 분포: {dict(dist)}")
    return samples


def format_mcqa_messages(sample: dict) -> list:
    labels = "ABCDE"
    choice_text = "\n".join(
        f"{labels[i]}. {c}" for i, c in enumerate(sample["choices"])
    ) if sample["choices"] else ""
    content = f"{sample['question']}\n{choice_text}\n정답:"
    return [{"role": "user", "content": content}]


def _strip_thinking(text: str) -> str:
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if stripped.startswith("</think>"):
        stripped = stripped[len("</think>"):].strip()
    return stripped


def parse_mcqa_answer(text: str) -> str:
    text = _strip_thinking(text).strip()
    text_upper = text.upper()

    m = re.search(r"정답[은:]?\s*\**\s*([A-Ea-e])", text)
    if m:
        return m.group(1).upper()
    m = re.search(r"[Aa]nswer[:\s]+\**\s*([A-Ea-e])", text)
    if m:
        return m.group(1).upper()

    first_line = text_upper.split("\n")[0].strip()
    if first_line and first_line[0] in "ABCDE":
        return first_line[0]

    m = re.search(r"[(\s]([A-E])[)\s.,]", text_upper)
    if m:
        return m.group(1)

    for ch in first_line:
        if ch in "ABCDE":
            return ch

    all_m = re.findall(r"(?:정답|답)[^A-E]*([A-E])", text_upper)
    if all_m:
        return all_m[-1]

    for ch in text_upper:
        if ch in "ABCDE":
            return ch
    return ""


def score_mcqa(predictions: list, references: list) -> float:
    if not predictions:
        return 0.0
    correct = sum(p.strip().upper() == r.strip().upper() for p, r in zip(predictions, references))
    return correct / len(predictions)


# ── QA ────────────────────────────────────────────────────────────────────────

def load_qa_benchmark(hf_id: str, max_samples: int = None) -> list:
    ds = _load_dataset(hf_id)
    if max_samples and len(ds) > max_samples:
        ds = ds.select(range(max_samples))

    has_prompt = "prompt" in ds.column_names
    ctx_col = _detect_col(ds, ["context", "passage", "document", "text", "input"])
    q_col = _detect_col(ds, ["question", "query", "problem"])
    a_col = _detect_col(ds, ["answer", "answers", "response", "output", "gold", "reference"])

    print(f"  [QA] 컬럼: ctx={ctx_col}, q={q_col}, a={a_col} | 샘플={len(ds)}")

    samples = []
    for row in ds:
        context = str(row.get(ctx_col, "")) if ctx_col else ""
        question = str(row.get(q_col, "")) if q_col else ""
        answer = row.get(a_col, "") if a_col else ""
        if isinstance(answer, list):
            answer = answer[0] if answer else ""
        answer = str(answer)
        raw_prompt = str(row.get("prompt", "")) if has_prompt else ""
        titles_raw = row.get("titles", "")
        titles = ", ".join(str(t) for t in titles_raw) if isinstance(titles_raw, list) else str(titles_raw)
        samples.append({
            "context": context, "question": question,
            "answer": answer, "raw_prompt": raw_prompt, "titles": titles,
        })
    return samples


def format_qa_messages(sample: dict, max_context_chars: int = 8000) -> list:
    ctx = sample["context"][:max_context_chars] if sample["context"] else ""
    if sample.get("raw_prompt") and sample["context"]:
        content = (sample["raw_prompt"]
                   .replace("{titles}", sample.get("titles", ""))
                   .replace("{context}", ctx)
                   .replace("{question}", sample.get("question", "")))
    elif ctx:
        content = (
            f"다음 문서를 읽고 질문에 답하세요.\n\n"
            f"문서:\n{ctx}\n\n"
            f"질문: {sample['question']}\n\n"
            f"답변:"
        )
    else:
        content = f"질문: {sample['question']}\n답변:"
    return [{"role": "user", "content": content}]


def compute_f1(prediction: str, reference: str) -> float:
    pred_clean = re.sub(r"[^\w\s가-힣]", " ", prediction.lower()).strip()
    ref_clean = re.sub(r"[^\w\s가-힣]", " ", reference.lower()).strip()
    pred_tokens = pred_clean.split()
    ref_tokens = ref_clean.split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = set(pred_tokens) & set(ref_tokens)
    if not common:
        pred_chars = list(pred_clean.replace(" ", ""))
        ref_chars = list(ref_clean.replace(" ", ""))
        common_c = set(pred_chars) & set(ref_chars)
        if not common_c or not pred_chars or not ref_chars:
            return 0.0
        p = len(common_c) / len(pred_chars)
        r = len(common_c) / len(ref_chars)
        return 2 * p * r / (p + r)
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def score_qa(predictions: list, references: list) -> float:
    if not predictions:
        return 0.0
    return sum(compute_f1(p, r) for p, r in zip(predictions, references)) / len(predictions)
