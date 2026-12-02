"""Генератор ответов: Ollama qwen3:4b-instruct с окном 4096 или локальная модель, если она явно разрешена."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from .config import (
    ANSWER_LIMIT, CHARS_PER_TOKEN, LOCAL_GENERATOR, NUM_CTX, PROJECT_GENERATOR, PROMPT_LIMIT,
    TEMPERATURE,
)

TEMPLATE_OVERHEAD = 40


class ContextOverflow(RuntimeError):
    """Запрос вместе с ответом не помещается в окно num_ctx. Ollama молча обрезала бы его."""


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    truncated: bool = False

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens


def estimate_tokens(text) -> int:
    """Осторожная оценка длины: на тестовых вопросах реально выходит около 3 символов на токен."""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


class Generator:
    name = PROJECT_GENERATOR
    answer_limit = ANSWER_LIMIT
    context = NUM_CTX

    def complete(self, messages, *, temperature=TEMPERATURE, limit=None, seed=42) -> Generation:
        raise NotImplementedError

    def count(self, text) -> int:
        return estimate_tokens(text)


class OllamaGenerator(Generator):
    def __init__(self, url=None, model=PROJECT_GENERATOR, context=None):
        import httpx

        # Окно всегда 4096: qwen3:4b-instruct целиком на GPU, больше окно тормозит ПК.
        # Переменная OLLAMA_NUM_CTX и аргумент могут только уменьшить окно.
        requested = int(os.getenv("OLLAMA_NUM_CTX", str(NUM_CTX))) if context is None else int(context)
        self.context = min(NUM_CTX, requested)
        self.answer_limit = min(ANSWER_LIMIT, int(os.getenv("HW12_ANSWER_LIMIT", str(ANSWER_LIMIT))))
        self.name = model
        self.url = (url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.http = httpx.Client(timeout=httpx.Timeout(600, connect=5))

    def available(self):
        try:
            response = self.http.get(f"{self.url}/api/tags")
            response.raise_for_status()
        except Exception:
            return False
        names = {row.get("name") for row in response.json().get("models", [])}
        return self.name in names

    def _check_fits(self, messages, limit):
        estimate = sum(estimate_tokens(item["content"]) for item in messages) + TEMPLATE_OVERHEAD
        if estimate + limit > self.context:
            raise ContextOverflow(
                f"Запрос около {estimate} токенов и ответ до {limit} не помещаются в num_ctx = {self.context}."
            )

    def complete(self, messages, *, temperature=TEMPERATURE, limit=None, seed=42) -> Generation:
        limit = min(limit or self.answer_limit, self.answer_limit)
        self._check_fits(messages, limit)
        response = self.http.post(f"{self.url}/api/chat", json={
            "model": self.name,
            "stream": False,
            "think": False,
            "messages": messages,
            "options": {
                "temperature": temperature,
                "num_ctx": self.context,
                "num_predict": limit,
                "top_p": 0.8,
                "top_k": 50,
                "seed": seed,
            },
        })
        response.raise_for_status()
        data = response.json()
        text = (data.get("message") or {}).get("content", "").strip()
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        if prompt_tokens > self.context - limit:
            raise ContextOverflow(
                f"Ollama приняла {prompt_tokens} токенов запроса при num_ctx = {self.context} и ответе до {limit}."
            )
        return Generation(
            text,
            prompt_tokens,
            int(data.get("eval_count") or 0),
            data.get("done_reason") == "length",
        )

    def close(self):
        self.http.close()


class TransformersGenerator(Generator):
    def __init__(self, model_name=LOCAL_GENERATOR, answer_limit=None):
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TQDM_DISABLE", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name
        self.answer_limit = answer_limit or int(os.getenv("HW12_ANSWER_LIMIT", str(ANSWER_LIMIT)))
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()
        threads = max(1, (os.cpu_count() or 4) - 1)
        torch.set_num_threads(threads)

    def complete(self, messages, *, temperature=TEMPERATURE, limit=None, seed=42) -> Generation:
        torch = self.torch
        limit = limit or self.answer_limit
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        if prompt_tokens > PROMPT_LIMIT:
            raise ContextOverflow(f"Запрос {prompt_tokens} токенов длиннее {PROMPT_LIMIT}.")
        torch.manual_seed(seed)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=True,
                temperature=max(temperature, 0.05),
                top_p=0.8,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        finished = bool((new_tokens == self.tokenizer.eos_token_id).any())
        return Generation(text, prompt_tokens, int(new_tokens.shape[0]), not finished)

    def count(self, text) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))


def open_generator():
    """Сначала Ollama с моделью проекта. Локальная модель — только если она явно разрешена."""
    forced = os.getenv("HW12_GENERATOR", "auto").strip().lower()
    if forced in {"", "auto", "ollama"}:
        try:
            ollama = OllamaGenerator()
            if ollama.available():
                return ollama
            ollama.close()
        except Exception:
            pass
        if forced == "ollama":
            raise RuntimeError("Ollama с моделью qwen3:4b-instruct недоступна.")
    return TransformersGenerator(os.getenv("HW12_LOCAL_MODEL", LOCAL_GENERATOR))
