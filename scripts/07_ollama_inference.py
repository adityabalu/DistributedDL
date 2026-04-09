"""
07 — LLM Inference with Ollama
================================
Ollama is a lightweight runtime that serves open-weight LLMs (Llama 3,
Mistral, Phi-3, Gemma, etc.) via a local REST API, with no Python SDK
dependency and automatic GPU acceleration.

Workflow on Nova
----------------
1. Pull a model to Nova's scratch space:
       ollama pull llama3.2        # 2 B params — good default
       ollama pull mistral         # 7 B params

2. Start the Ollama server on a GPU node (in a separate terminal or via Slurm):
       OLLAMA_MODELS=/scratch/<netid>/ollama_models ollama serve

3. Run this script:
       python scripts/07_ollama_inference.py --model llama3.2

REST API endpoints used
------------------------
    POST /api/generate    — single-turn completion (non-streaming)
    POST /api/chat        — multi-turn chat (non-streaming)
    GET  /api/tags        — list locally available models
    POST /api/embeddings  — dense text embeddings

Run
---
    python scripts/07_ollama_inference.py
    python scripts/07_ollama_inference.py --model mistral --host localhost --port 11434
    python scripts/07_ollama_inference.py --benchmark --n-requests 20
"""

import argparse
import json
import sys
import time
from typing import List, Dict, Any, Optional

try:
    import requests
except ImportError:
    sys.exit("requests is not installed. Run: pip install requests")


# ---------------------------------------------------------------------------
# Ollama client helpers
# ---------------------------------------------------------------------------

class OllamaClient:
    """Thin wrapper around the Ollama REST API."""

    def __init__(self, host: str = "localhost", port: int = 11434):
        self.base_url = f"http://{host}:{port}"

    # -- Health / discovery --------------------------------------------------

    def is_alive(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/", timeout=3)
            return r.status_code == 200
        except requests.ConnectionError:
            return False

    def list_models(self) -> List[str]:
        r = requests.get(f"{self.base_url}/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    # -- Generation ----------------------------------------------------------

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Single-turn text completion (non-streaming)."""
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system:
            payload["system"] = system

        t0 = time.perf_counter()
        r = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=120)
        elapsed = time.perf_counter() - t0
        r.raise_for_status()

        data = r.json()
        data["_client_latency_s"] = elapsed
        return data

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Multi-turn chat completion (non-streaming)."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        t0 = time.perf_counter()
        r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        elapsed = time.perf_counter() - t0
        r.raise_for_status()

        data = r.json()
        data["_client_latency_s"] = elapsed
        return data

    def embed(self, model: str, text: str) -> List[float]:
        """Get a dense embedding vector for the given text."""
        r = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": model, "prompt": text},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["embedding"]


# ---------------------------------------------------------------------------
# Demo functions
# ---------------------------------------------------------------------------

def demo_generate(client: OllamaClient, model: str):
    """Show basic text generation."""
    print("\n" + "=" * 60)
    print("DEMO 1: Basic Text Generation")
    print("=" * 60)

    prompt = "Explain distributed deep learning in 3 bullet points."
    print(f"Prompt : {prompt}\n")

    result = client.generate(model, prompt, temperature=0.7, max_tokens=256)

    print(f"Response:\n{result['response']}")
    print(f"\n[Latency: {result['_client_latency_s']:.2f}s | "
          f"Tokens generated: {result.get('eval_count', '?')} | "
          f"Speed: {result.get('eval_count', 0) / result['_client_latency_s']:.1f} tok/s]")


def demo_chat(client: OllamaClient, model: str):
    """Show multi-turn chat."""
    print("\n" + "=" * 60)
    print("DEMO 2: Multi-turn Chat")
    print("=" * 60)

    conversation = [
        {"role": "system", "content": "You are a helpful HPC expert at Iowa State University."},
        {"role": "user",   "content": "What is FSDP and when should I use it?"},
    ]

    for turn in conversation:
        if turn["role"] != "system":
            print(f"User : {turn['content']}")

    result = client.chat(model, conversation, temperature=0.5, max_tokens=200)
    reply = result["message"]["content"]
    print(f"\nAssistant: {reply}")

    # Second turn
    conversation.append({"role": "assistant", "content": reply})
    conversation.append({"role": "user", "content": "How does it compare to DDP?"})

    print(f"\nUser : {conversation[-1]['content']}")
    result2 = client.chat(model, conversation, temperature=0.5, max_tokens=200)
    print(f"\nAssistant: {result2['message']['content']}")
    print(f"\n[Total client latency: {result['_client_latency_s'] + result2['_client_latency_s']:.2f}s]")


def demo_embeddings(client: OllamaClient, model: str):
    """Show embedding generation and cosine similarity."""
    print("\n" + "=" * 60)
    print("DEMO 3: Text Embeddings")
    print("=" * 60)

    texts = [
        "Fully Sharded Data Parallel splits model parameters across GPUs.",
        "FSDP reduces per-GPU memory by sharding weights and optimizer states.",
        "The Eiffel Tower is located in Paris, France.",
    ]

    import math

    def cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x * x for x in a))
        mag_b = math.sqrt(sum(x * x for x in b))
        return dot / (mag_a * mag_b + 1e-9)

    print("Computing embeddings...")
    embeddings = []
    for text in texts:
        emb = client.embed(model, text)
        embeddings.append(emb)
        print(f"  '{text[:50]}...' → dim={len(emb)}")

    print("\nCosine similarities:")
    print(f"  [0] vs [1] (both about FSDP): {cosine(embeddings[0], embeddings[1]):.4f}")
    print(f"  [0] vs [2] (different topic): {cosine(embeddings[0], embeddings[2]):.4f}")


def demo_benchmark(client: OllamaClient, model: str, n_requests: int):
    """Throughput benchmark: N sequential requests."""
    print("\n" + "=" * 60)
    print(f"DEMO 4: Throughput Benchmark ({n_requests} requests)")
    print("=" * 60)

    prompts = [
        "In one sentence, what is gradient descent?",
        "Name one advantage of tensor parallelism.",
        "What does NCCL stand for?",
        "What is the purpose of a learning rate scheduler?",
        "Describe pipeline parallelism in one sentence.",
    ]

    latencies = []
    token_counts = []

    for i in range(n_requests):
        prompt = prompts[i % len(prompts)]
        result = client.generate(model, prompt, temperature=0.0, max_tokens=64)
        latencies.append(result["_client_latency_s"])
        token_counts.append(result.get("eval_count", 0))

        if (i + 1) % 5 == 0:
            print(f"  Completed {i+1}/{n_requests} requests...")

    total_time = sum(latencies)
    total_tokens = sum(token_counts)
    avg_latency = total_time / n_requests
    throughput = total_tokens / total_time

    print(f"\nResults:")
    print(f"  Requests    : {n_requests}")
    print(f"  Total time  : {total_time:.2f}s")
    print(f"  Avg latency : {avg_latency:.3f}s/request")
    print(f"  Throughput  : {throughput:.1f} tok/s")
    print(f"  Total tokens: {total_tokens}")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Ollama LLM inference demo")
    p.add_argument("--model", default="llama3.2",
                   help="Model name (must be pulled via 'ollama pull <name>')")
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=11434)
    p.add_argument("--demo", choices=["generate", "chat", "embed", "all"], default="all")
    p.add_argument("--benchmark", action="store_true",
                   help="Run throughput benchmark")
    p.add_argument("--n-requests", type=int, default=10,
                   help="Number of requests for the benchmark")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    client = OllamaClient(host=args.host, port=args.port)

    # --- Check server -------------------------------------------------------
    print(f"Connecting to Ollama at {client.base_url}...")
    if not client.is_alive():
        print(
            "\nERROR: Cannot reach Ollama server.\n"
            "Start it with:\n"
            "    OLLAMA_MODELS=/scratch/<netid>/ollama_models ollama serve\n"
            "Then re-run this script."
        )
        sys.exit(1)

    print("Ollama server is running.")

    # --- List available models ---------------------------------------------
    available = client.list_models()
    print(f"Available models: {available or '(none pulled yet)'}")

    if not available:
        print(f"\nNo models found. Pull one first:\n    ollama pull {args.model}")
        sys.exit(1)

    if args.model not in available:
        print(
            f"\nModel '{args.model}' not found locally.\n"
            f"Available: {available}\n"
            f"Pull it with: ollama pull {args.model}"
        )
        # Fall back to first available model
        args.model = available[0]
        print(f"Using '{args.model}' instead.\n")

    print(f"\nUsing model: {args.model}")

    # --- Run demos ---------------------------------------------------------
    if args.demo in ("generate", "all"):
        demo_generate(client, args.model)

    if args.demo in ("chat", "all"):
        demo_chat(client, args.model)

    if args.demo in ("embed", "all"):
        try:
            demo_embeddings(client, args.model)
        except Exception as e:
            print(f"\nEmbeddings demo skipped: {e}")
            print("(Not all models support /api/embeddings — try 'nomic-embed-text')")

    if args.benchmark:
        demo_benchmark(client, args.model, args.n_requests)

    print("\n--- Ollama Summary ---")
    print(f"  Server        : {client.base_url}")
    print(f"  Model used    : {args.model}")
    print(f"  GPU backend   : Automatic (CUDA if available, else CPU)")
    print(f"  Useful models : llama3.2, mistral, phi3, gemma2, deepseek-r1")
    print(f"  Pull command  : ollama pull <model-name>")


if __name__ == "__main__":
    main()
