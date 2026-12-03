"""Step 3: Pluggable local model inference backends.

Supports:
- transformers: Direct local loading on GPU servers (4-bit bitsandbytes or fp16/bf16).
- openai_compat: Local vLLM / Ollama / SGLang server (OpenAI-compatible endpoint).
- mlx: Native 4-bit inference on Apple Silicon via mlx-lm.
- mock: Offline deterministic backend for unit tests and UI smoke checks.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from .config import DEFAULT_MLX_MODEL_ID, DEFAULT_MODEL_ID


class ModelBackend(ABC):
    """Abstract interface for local LLM chat completion."""

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        """Return raw assistant text response for the given chat messages."""


class TransformersBackend(ModelBackend):
    """Local Hugging Face Transformers backend (recommended for CUDA servers)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        load_in_4bit: bool = True,
        device_map: str = "auto",
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:
            raise ImportError(
                "Transformers backend requires CUDA dependencies. "
                "Install with: uv sync --extra cuda"
            ) from exc

        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        model_kwargs: dict[str, Any] = {"device_map": device_map}
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["torch_dtype"] = (
                torch.bfloat16
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else torch.float16
            )

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        self.model.eval()
        self._torch = torch

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with self._torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        generated = output_ids[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


class OpenAICompatBackend(ModelBackend):
    """Local OpenAI-compatible server backend (vLLM, Ollama, SGLang, llama.cpp server)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        timeout: float = 120.0,
    ) -> None:
        from openai import OpenAI

        self.model_id = model_id
        self.base_url = base_url
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model_id,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        content = response.choices[0].message.content
        return (content or "").strip()


class MLXBackend(ModelBackend):
    """Local 4-bit inference on Apple Silicon via mlx-lm."""

    def __init__(self, model_id: str = DEFAULT_MLX_MODEL_ID) -> None:
        try:
            from mlx_lm import generate as mlx_generate
            from mlx_lm import load as mlx_load
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise ImportError(
                "MLX backend requires mlx-lm. Install with: uv sync --extra mlx"
            ) from exc

        self.model_id = model_id
        self.model, self.tokenizer = mlx_load(model_id)
        self._mlx_generate = mlx_generate
        self._make_sampler = make_sampler

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        sampler = self._make_sampler(temp=temperature)
        return self._mlx_generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_new_tokens,
            sampler=sampler,
            verbose=False,
        ).strip()


class MockBackend(ModelBackend):
    """Deterministic offline backend for automated testing and UI smoke checks."""

    def __init__(self, scripted_response: str | None = None) -> None:
        self.scripted_response = scripted_response

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 384,
        temperature: float = 0.0,
    ) -> str:
        if self.scripted_response is not None:
            return self.scripted_response

        user_text = messages[-1]["content"].lower()
        is_context_mode = "detected language:" in user_text

        # Simple deterministic stub solely for pipeline/UI testing (never used for real eval).
        has_quote_or_counter = any(
            cue in user_text
            for cue in [
                "不应该",
                "反对",
                "quot",
                "“",
                "\"",
                "no debemos",
                "nicht",
                "wir sollten nicht",
                "falsch",
            ]
        )
        has_hostile_cue = any(
            cue in user_text
            for cue in ["滚出去", "讨厌", "垃圾", "odio", "basura", "hasse", "abschaum", "kill"]
        )

        if has_hostile_cue and has_quote_or_counter and is_context_mode:
            payload = {
                "label": "non-hateful",
                "explanation": (
                    "[Mock] The comment references or negates a hostile statement "
                    "rather than endorsing hatred toward a protected group."
                ),
                "cultural_or_linguistic_context": "Negation or counterspeech framing detected.",
                "contextual_ambiguity": "Verify surrounding thread context if unsure.",
                "ambiguity_level": "low",
                "confidence": 0.84,
            }
        elif has_hostile_cue:
            payload = {
                "label": "hateful",
                "explanation": "[Mock] The comment expresses hostility toward a group.",
                "cultural_or_linguistic_context": "Direct negative/hostile phrasing.",
                "contextual_ambiguity": "None",
                "ambiguity_level": "low",
                "confidence": 0.88,
            }
        else:
            payload = {
                "label": "non-hateful",
                "explanation": "[Mock] No targeted hostility toward a protected group was detected.",
                "cultural_or_linguistic_context": "Neutral or non-targeted expression.",
                "contextual_ambiguity": "None",
                "ambiguity_level": "low",
                "confidence": 0.82,
            }
        return json.dumps(payload, ensure_ascii=False)


def create_backend(
    backend_name: str,
    model_id: str | None = None,
    load_in_4bit: bool = True,
    base_url: str = "http://localhost:8000/v1",
    api_key: str = "EMPTY",
) -> ModelBackend:
    """Factory to instantiate a configured local inference backend."""
    name = backend_name.lower().strip()
    if name == "transformers":
        return TransformersBackend(
            model_id=model_id or DEFAULT_MODEL_ID,
            load_in_4bit=load_in_4bit,
        )
    if name in ("openai_compat", "vllm", "ollama"):
        return OpenAICompatBackend(
            model_id=model_id or DEFAULT_MODEL_ID,
            base_url=base_url,
            api_key=api_key,
        )
    if name == "mlx":
        return MLXBackend(model_id=model_id or DEFAULT_MLX_MODEL_ID)
    if name == "mock":
        return MockBackend()
    raise ValueError(
        f"Unknown backend '{backend_name}'. Choose from: transformers, openai_compat, mlx, mock."
    )
