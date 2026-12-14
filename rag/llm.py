"""Gọi Gemini để sinh câu trả lời.

Tối ưu tốc độ:
* Giảm mức "thinking": Gemini 3+ dùng `thinking_level`, Gemini 2.5 dùng `thinking_budget`
  (cấu hình LLM_THINKING_LEVEL trong .env). Model nào không nhận tham số này thì tự bỏ đi.
* Streaming: `stream()` trả từng đoạn chữ ngay khi model sinh ra.
* Nhớ model chạy được: sau lần gọi thành công đầu tiên, model đó được thử trước ở các lần sau;
  model báo "không tồn tại" bị loại khỏi danh sách -> không tốn thêm lượt gọi hỏng.
"""
from __future__ import annotations

import time
from typing import Iterator

from .embeddings import _is_retryable

THINKING_LEVELS = {"minimal", "low", "medium", "high"}


def _is_model_unavailable(err: Exception) -> bool:
    code = getattr(err, "code", None)
    msg = str(err).upper()
    return code == 404 or "NOT_FOUND" in msg or "IS NOT FOUND" in msg or "NOT SUPPORTED FOR GENERATECONTENT" in msg


def _is_thinking_rejected(err: Exception) -> bool:
    """Model / SDK không hỗ trợ cấu hình thinking đã gửi."""
    msg = str(err).lower()
    return "thinking" in msg and (getattr(err, "code", None) in (400, None) or "invalid" in msg)


class GeminiLLM:
    def __init__(self, api_key: str, model: str, fallbacks: list[str] | None = None,
                 temperature: float = 0.2, max_output_tokens: int = 2048, max_retries: int = 4,
                 thinking_level: str = "low"):
        if not api_key:
            raise ValueError("Thiếu GEMINI_API_KEY (đặt trong file .env hoặc biến môi trường).")
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.models = [model] + [m for m in (fallbacks or []) if m != model]
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.thinking_level = (thinking_level or "").strip().lower()
        self._no_thinking: set[str] = set()  # model không nhận cấu hình thinking
        self.last_model: str | None = None
        self.last_usage: dict = {}

    # ------------------------------------------------------------------ config
    def _thinking_config(self, model: str):
        from google.genai import types

        level = self.thinking_level
        if not level or level in ("default", "auto") or model in self._no_thinking:
            return None
        if model.startswith("gemini-2"):
            # Gemini 2.x: thinking_budget = 0 tắt thinking (Flash / Flash-Lite)
            budget = 0 if level in ("off", "minimal", "low") else -1
            return types.ThinkingConfig(thinking_budget=budget)
        if level == "off":
            level = "minimal"  # Gemini 3+ không tắt hẳn được, MINIMAL là thấp nhất
        if level not in THINKING_LEVELS:
            return None
        return types.ThinkingConfig(thinking_level=level.upper())

    def _config(self, model: str, system: str | None, temperature: float | None):
        from google.genai import types

        kwargs = dict(
            system_instruction=system,
            temperature=self.temperature if temperature is None else temperature,
            max_output_tokens=self.max_output_tokens,
        )
        try:
            tc = self._thinking_config(model)
        except Exception:  # SDK cũ chưa có thinking_level
            self._no_thinking.add(model)
            tc = None
        if tc is not None:
            kwargs["thinking_config"] = tc
        return types.GenerateContentConfig(**kwargs)

    def _remember(self, model: str, usage) -> None:
        self.last_model = model
        if self.models[0] != model:  # đưa model chạy được lên đầu danh sách
            self.models.remove(model)
            self.models.insert(0, model)
        self.last_usage = {
            "prompt_tokens": getattr(usage, "prompt_token_count", None),
            "output_tokens": getattr(usage, "candidates_token_count", None),
            "thinking_tokens": getattr(usage, "thoughts_token_count", None),
        }

    # ------------------------------------------------------------------- calls
    def _run(self, call, temperature=None, system=None, streaming=False):
        """Thử lần lượt các model; `call(model, config)` trả về kết quả hoặc generator."""
        last_err: Exception | None = None
        for model in list(self.models):
            delay, attempt = 2.0, 0
            while attempt < self.max_retries:
                started = [False]
                try:
                    cfg = self._config(model, system, temperature)
                    result = call(model, cfg, started)
                    if streaming:
                        yield from result
                    else:
                        yield result
                    return
                except Exception as err:  # noqa: BLE001
                    last_err = err
                    if started[0]:
                        raise  # lỗi giữa chừng khi đã stream chữ ra -> không thử lại
                    if _is_thinking_rejected(err) and model not in self._no_thinking:
                        self._no_thinking.add(model)  # thử lại ngay, không gửi thinking_config
                        continue
                    if _is_model_unavailable(err):
                        if model in self.models and len(self.models) > 1:
                            self.models.remove(model)  # lần sau không thử model này nữa
                        break
                    if _is_retryable(err):
                        attempt += 1
                        if attempt < self.max_retries:
                            time.sleep(delay)
                            delay = min(delay * 2, 30)
                            continue
                        break  # hết lượt retry (thường do hết quota) -> model kế tiếp
                    raise
        raise RuntimeError(f"Không gọi được Gemini với các model {self.models}: {last_err}")

    def generate(self, prompt: str, system: str | None = None, temperature: float | None = None) -> str:
        def call(model, cfg, started):
            resp = self.client.models.generate_content(model=model, contents=prompt, config=cfg)
            self._remember(model, getattr(resp, "usage_metadata", None))
            return (resp.text or "").strip()

        return next(self._run(call, temperature, system))

    def stream(self, prompt: str, system: str | None = None, temperature: float | None = None) -> Iterator[str]:
        """Sinh câu trả lời dạng streaming: yield từng đoạn chữ."""

        def call(model, cfg, started):
            usage = None
            for chunk in self.client.models.generate_content_stream(model=model, contents=prompt, config=cfg):
                usage = getattr(chunk, "usage_metadata", None) or usage
                text = getattr(chunk, "text", None)
                if text:
                    started[0] = True
                    yield text
            self._remember(model, usage)

        return self._run(call, temperature, system, streaming=True)
