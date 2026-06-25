import json
import time

import requests


class GeminiClient:
    """Google Gemini API 클라이언트."""

    _BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str = None, timeout: int = 120):
        self.model = model
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({
            "x-goog-api-key": api_key or "",
            "Content-Type": "application/json",
        })

    def health_check(self) -> bool:
        """API 키 유효성 간단 확인."""
        url = f"{self._BASE_URL}/{self.model}"
        try:
            resp = self._session.get(url, timeout=10)
            # 200(정상) 또는 404(모델 없음)면 API 자체는 연결됨
            return resp.status_code != 401
        except Exception:
            return False

    def chat(
        self,
        messages: list,
        max_tokens: int = 256,
        temperature: float = 0.1,
    ) -> dict:
        system_parts = []
        contents = []
        for msg in messages:
            role, content = msg["role"], msg["content"]
            if role == "system":
                system_parts.append({"text": content})
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": content}]})
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": content}]})

        payload = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        url = f"{self._BASE_URL}/{self.model}:generateContent"
        t0 = time.perf_counter()
        resp = self._session.post(url, json=payload, timeout=self.timeout)
        elapsed = time.perf_counter() - t0

        if not resp.ok:
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text[:500]
            raise RuntimeError(f"HTTP {resp.status_code}: {detail}")

        body = resp.json()
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        usage = body.get("usageMetadata", {})
        return {
            "text": text,
            "prompt_tokens": usage.get("promptTokenCount", 0),
            "completion_tokens": usage.get("candidatesTokenCount", len(text.split())),
            "elapsed_s": elapsed,
        }


class NanoVLLMClient:
    """nano-vllm OpenAI 호환 API 클라이언트."""

    def __init__(self, api_url: str, model: str = None, api_key: str = None, timeout: int = 120):
        self.api_url = api_url.rstrip("/").removesuffix("/v1")
        self.model = model
        self.timeout = timeout
        self._session = requests.Session()
        if api_key:
            self._session.headers.update({"Authorization": f"Bearer {api_key}"})

    def health_check(self) -> bool:
        """서버 상태 확인. 모델명 자동 감지."""
        for path in ["/health", "/v1/models"]:
            try:
                resp = self._session.get(f"{self.api_url}{path}", timeout=10)
                if resp.status_code == 200:
                    if path == "/v1/models" and self.model is None:
                        data = resp.json()
                        models = data.get("data", [])
                        if models:
                            self.model = models[0]["id"]
                            print(f"[API] 모델 자동 감지: {self.model}")
                    return True
            except Exception:
                continue
        return False

    def chat(
        self,
        messages: list,
        max_tokens: int = 256,
        temperature: float = 0.1,
    ) -> dict:
        payload = {
            "model": self.model or "default",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        t0 = time.perf_counter()
        resp = self._session.post(
            f"{self.api_url}/v1/chat/completions",
            json=payload,
            timeout=self.timeout,
        )
        elapsed = time.perf_counter() - t0
        if not resp.ok:
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text[:500]
            raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
        body = resp.json()
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        return {
            "text": text,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", len(text.split())),
            "elapsed_s": elapsed,
        }

    def chat_stream(
        self,
        messages: list,
        max_tokens: int = 256,
        temperature: float = 0.1,
    ) -> dict:
        payload = {
            "model": self.model or "default",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        t0 = time.perf_counter()
        ttft = None
        chunks = []
        completion_tokens = 0

        with self._session.post(
            f"{self.api_url}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=self.timeout,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                if line == "data: [DONE]":
                    break
                if not line.startswith("data: "):
                    continue
                data = json.loads(line[6:])
                delta = data["choices"][0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(content)
                    completion_tokens += 1
                if data["choices"][0].get("finish_reason") == "stop":
                    usage = data.get("usage") or {}
                    if usage.get("completion_tokens"):
                        completion_tokens = usage["completion_tokens"]

        elapsed = time.perf_counter() - t0
        text = "".join(chunks)
        return {
            "text": text,
            "ttft_s": ttft,
            "completion_tokens": completion_tokens or max(1, len(text.split())),
            "elapsed_s": elapsed,
        }
