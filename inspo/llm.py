"""LLM backend for instruction optimization.

Supports two backends:
  - vertex: Google Cloud Vertex AI (Gemini models)
  - openai: Any OpenAI-compatible API (OpenAI, vLLM, Ollama, Together, etc.)

Set via environment variables:
  INSPO_LLM_BACKEND=openai          (default: vertex)
  INSPO_LLM_MODEL=gpt-4o            (default: gemini-2.5-pro for vertex, gpt-4o for openai)
  OPENAI_API_KEY=sk-...             (required for openai backend)
  OPENAI_BASE_URL=http://...        (optional, for custom endpoints)
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def _get_backend():
    return os.environ.get("INSPO_LLM_BACKEND", "vertex")


def _get_model():
    backend = _get_backend()
    default = "gemini-2.5-pro" if backend == "vertex" else "gpt-4o"
    return os.environ.get("INSPO_LLM_MODEL", default)


def _vertex_completion(text, model, max_output_tokens, temperature, verbose, index):
    from vertexai.generative_models import GenerativeModel, GenerationConfig

    gen_config = GenerationConfig(
        max_output_tokens=max_output_tokens,
        temperature=temperature,
    )
    generative_model = GenerativeModel(model)

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = generative_model.generate_content(
                text, generation_config=gen_config
            )
            return index, response.text
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                if verbose:
                    print(f"[vertex] Retry {attempt + 1}/{max_retries} for index {index} after {wait}s: {e}")
                time.sleep(wait)
            else:
                if verbose:
                    print(f"[vertex] Failed index {index} after {max_retries} retries: {e}")
                return index, ""


def _openai_completion(text, model, max_output_tokens, temperature, verbose, index):
    from openai import OpenAI

    base_url = os.environ.get("OPENAI_BASE_URL", None)
    client = OpenAI(base_url=base_url)

    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": text}],
                max_tokens=max_output_tokens,
                temperature=temperature,
            )
            return index, response.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                if verbose:
                    print(f"[openai] Retry {attempt + 1}/{max_retries} for index {index} after {wait}s: {e}")
                time.sleep(wait)
            else:
                if verbose:
                    print(f"[openai] Failed index {index} after {max_retries} retries: {e}")
                return index, ""


def batch_completion(
    input_texts,
    model=None,
    batch_size=8,
    verbose=True,
    max_output_tokens=30000,
    temperature=0.7,
):
    """Run batch completions against the configured LLM backend.

    Args:
        input_texts: List of input prompts.
        model: Model ID. If None, uses INSPO_LLM_MODEL env var or backend default.
        batch_size: Number of concurrent requests.
        verbose: Whether to print progress.
        max_output_tokens: Maximum output tokens per completion.
        temperature: Sampling temperature.

    Returns:
        List of completion strings, in the same order as input_texts.
    """
    backend = _get_backend()
    if model is None:
        model = _get_model()

    if backend == "vertex":
        generate_fn = _vertex_completion
    elif backend == "openai":
        generate_fn = _openai_completion
    else:
        raise ValueError(f"Unknown INSPO_LLM_BACKEND: {backend!r}. Use 'vertex' or 'openai'.")

    if verbose:
        print(f"[inspo] LLM backend={backend}, model={model}, n={len(input_texts)}")

    results = [None] * len(input_texts)

    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        futures = [
            executor.submit(generate_fn, text, model, max_output_tokens, temperature, verbose, i)
            for i, text in enumerate(input_texts)
        ]
        for future in as_completed(futures):
            index, result = future.result()
            results[index] = result

    return results
