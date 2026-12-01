"""Генератор ответов: Ollama qwen3:4b-instruct или локальная модель, если Ollama недоступна."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .config import ANSWER_LIMIT, LOCAL_GENERATOR, PROJECT_GENERATOR, TEMPERATURE


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self):
        return self.prompt_tokens + self.completion_tokens


class Generator:
    name = PROJECT_GENERATOR
    answer_limit = ANSWER_LIMIT

    def complete(self, messages, *, temperature=TEMPERATURE, limit=None, seed=42) -> Generation:
        raise NotImplementedError

    def count(self, text) -> int:
        return max(1, len(text) // 3)


class OllamaGenerator(Generator):
    def __init__(self, url=None, model=PROJECT_GENERATOR, context=None):
        import httpx

        # Окно 4096 по умолчанию: qwen3:4b-instruct целиком на GPU (16384 занимал ~5 ГиБ VRAM и тормозил ПК).
        if context is None:
            context = min(4096, int(os.getenv("OLLAMA_NUM_CTX", "4096")))

        self.name = model
        self.url = (url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").rstrip("/")
        self.context = context
        self.http = httpx.Client(timeout=httpx.Timeout(300, connect=5))

    def available(self):
        try:
            response = self.http.get(f"{self.url}/api/tags")
            response.raise_for_status()
        except Exception:
            return False
        names = {row.get("name") for row in response.json().get("models", [])}
        return self.name in names

    def complete(self, messages, *, temperature=TEMPERATURE, limit=None, seed=42) -> Generation:
        response = self.http.post(f"{self.url}/api/chat", json={
            "model": self.name,
            "stream": False,
            "think": False,
            "messages": messages,
            "options": {
                "temperature": temperature,
                "num_ctx": self.context,
                "num_predict": limit or self.answer_limit,
                "top_p": 0.8,
                "top_k": 50,
                "seed": seed,
            },
        })
        response.raise_for_status()
        data = response.json()
        text = (data.get("message") or {}).get("content", "").strip()
        return Generation(
            text,
            int(data.get("prompt_eval_count") or 0),
            int(data.get("eval_count") or 0),
        )

    def count(self, text) -> int:
        return max(1, len(text) // 3)

    def close(self):
        self.http.close()


class TransformersGenerator(Generator):
    def __init__(self, model_name=LOCAL_GENERATOR, answer_limit=None):
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TQDM_DISABLE", "1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_name
        self.answer_limit = answer_limit or int(os.getenv("HW12_ANSWER_LIMIT", "192"))
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()
        threads = max(1, (os.cpu_count() or 4) - 1)
        torch.set_num_threads(threads)

    def complete(self, messages, *, temperature=TEMPERATURE, limit=None, seed=42) -> Generation:
        torch = self.torch
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        prompt_tokens = int(inputs["input_ids"].shape[1])
        torch.manual_seed(seed)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=limit or self.answer_limit,
                do_sample=True,
                temperature=max(temperature, 0.05),
                top_p=0.8,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][prompt_tokens:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return Generation(text, prompt_tokens, int(new_tokens.shape[0]))

    def count(self, text) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))


def open_generator():
    """Сначала Ollama с моделью проекта. Иначе локальная модель, если она явно разрешена или Ollama недоступна."""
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
