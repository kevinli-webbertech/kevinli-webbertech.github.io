# LLMOps Caching

## What is LLM caching?

Caching reuses a generated response, a processed prompt prefix, or intermediate model computations. If 1,000 users ask “What is the difference between VOO and QQQ?” an application response cache can use one model call and serve the other 999 requests from cache when their context, permissions, and freshness requirements match.

| Cache type | What is cached | Skips a model call on a hit? | Example technology |
| --- | --- | --- | --- |
| Exact-match response cache | Complete response for the same request | Yes | Redis |
| Semantic response cache | Complete response for a sufficiently similar request | Yes | Redis vector search, GPTCache |
| Provider prompt cache | Processing associated with a reusable prompt prefix | No | LLM provider prompt caching |
| Key-value (KV) cache | Transformer attention keys and values reused during generation | No | vLLM and other inference engines |

An application can use these layers together.

### Exact-match caching with Redis

<figure style="margin: 1.25rem 0; max-width: 520px; break-inside: avoid;">
  <img src="../../../images/llmops/redis-cache-flow.png" alt="Hash the rendered request with SHA-256 and check Redis. A hit returns the cached response. A miss calls the LLM, adds the response to the cache, and returns it." width="1040" height="780" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Exact-match cache lookup and response flow.</figcaption>
</figure>

#### Step 1. Start Redis in Docker

```bash
docker run -d --name llm-redis -p 127.0.0.1:6379:6379 redis:7-alpine
docker exec -it llm-redis redis-cli ping
```

The expected reply is `PONG`. The port binding makes Redis reachable from the local machine for this lab. [Redis installation guide](https://redis.io/docs/latest/operate/oss_and_stack/install/install-stack/docker/)

#### Step 2. Create the caching application

Save the following as `llm_service.py` alongside `prompt_loader.py`. The cache key includes the active prompt version, rendered messages, model settings, and the lab's tenant and permission scope. The response expires after one hour.

```python
from hashlib import sha256
import json
from time import perf_counter

from openai import OpenAI
import redis

from prompt_loader import load_config, load_prompt

PROMPT_NAME = "stock_analysis"
CACHE_TTL_SECONDS = 3600


def analyze_stock(cache, client, symbol, financial_data):
    version = load_config()["prompts"][PROMPT_NAME]
    prompt = load_prompt(PROMPT_NAME, version)
    model = prompt["model"]
    temperature = prompt["temperature"]
    messages = [
        {"role": "system", "content": prompt["system_prompt"]},
        {
            "role": "user",
            "content": prompt["user_prompt"].format(
                symbol=symbol, financial_data=financial_data
            ),
        },
    ]
    cache_identity = {
        "tenant_id": "demo-tenant",
        "permission_scope": "stock-analysis-demo",
        "prompt_name": PROMPT_NAME,
        "prompt_version": version,
        "model": model,
        "temperature": temperature,
        "messages": messages,
    }
    serialized = json.dumps(cache_identity, sort_keys=True, separators=(",", ":"))
    digest = sha256(serialized.encode("utf-8")).hexdigest()
    cache_key = f"llm:response:{digest}"

    cached_text = cache.get(cache_key)
    if cached_text is not None:
        return cached_text, "HIT"

    response = client.chat.completions.create(
        model=model, temperature=temperature, messages=messages
    )
    if not response.choices or response.choices[0].finish_reason != "stop":
        raise RuntimeError("The model did not return a complete response.")
    text = response.choices[0].message.content
    if not text or not text.strip():
        raise RuntimeError("The model returned no analysis text.")

    cache.set(cache_key, text, ex=CACHE_TTL_SECONDS)
    return text, "MISS"


if __name__ == "__main__":
    cache = redis.Redis(host="127.0.0.1", port=6379, decode_responses=True)
    client = OpenAI()
    financial_data = "Synthetic example. Revenue grew 8%. Price history is unavailable."
    for request_number in range(1, 4):
        started = perf_counter()
        answer, status = analyze_stock(cache, client, "AAPL", financial_data)
        elapsed_ms = (perf_counter() - started) * 1000
        print(f"Request {request_number}: {status} ({elapsed_ms:.1f} ms)")
    print(answer)
```

#### Step 3. Run the application

Set `OPENAI_API_KEY` in your shell and run the script. A cache miss makes a provider API call.

```bash
export OPENAI_API_KEY="your-api-key"
python llm_service.py
```

The original example uses `gpt-4.1-mini`. If that model is unavailable to your project, use a new prompt version with a model that supports Chat Completions and the generation parameters in the lab. [OpenAI model documentation](https://developers.openai.com/api/docs/models/gpt-4.1-mini) · [OpenAI API deprecations](https://developers.openai.com/api/docs/deprecations)

With an empty cache, the first call generates the answer and the next two reuse it. A repeat run within the same hour can start with a hit. The timings below are illustrative. The script reports the elapsed time in your environment.

| Request | Cache status | Model API call | Illustrative latency |
| --- | --- | --- | ---: |
| First | MISS | Yes | 2,500 ms |
| Second | HIT | No | 5 ms |
| Third | HIT | No | 5 ms |
| After expiration | MISS | Yes | 2,500 ms |
| After switching to an uncached prompt version | MISS | Yes | 2,500 ms |

#### Step 4. Inspect Redis

```bash
docker exec -it llm-redis redis-cli
```

```text
SCAN 0 MATCH llm:response:*
TTL llm:response:<digest>
```

If `SCAN` returns a nonzero cursor, use it in the next `SCAN` call. For `TTL`, replace `<digest>` with the hash from a key you found. The command reports the remaining lifetime in seconds for an expiring entry. [Redis SCAN](https://redis.io/docs/latest/commands/scan/) · [Redis TTL](https://redis.io/docs/latest/commands/ttl/)

### Why prompt versioning and caching work together

| Prompt version | Request | Cache behavior |
| --- | --- | --- |
| `v1.0.0` | Analyze AAPL | Generate response A |
| `v1.0.0` | Analyze AAPL | Reuse response A |
| `v2.0.0` | Analyze AAPL | Generate response B |
| `v2.0.0` | Analyze AAPL | Reuse response B |

A cache indexed only by the question can return response A after a prompt upgrade. Serialize the request fields that affect whether an answer can be reused, then hash the serialized value. The Redis lab uses deterministic JSON encoding for this purpose.

```text
SHA-256(canonical JSON containing:
    tenant ID and permission scope,
    prompt name and version,
    model version and generation parameters,
    rendered system and user messages,
    knowledge-base version and output-schema version, when used)
```

In a shared service, derive tenant and permission scope from the authenticated request. In a retrieval-augmented generation (RAG) application, a knowledge-base update changes the cache key, so requests use responses based on the current documents.

### Semantic caching

Semantic caching embeds the incoming question and searches for nearby cached question vectors. Check whether matches are eligible for reuse before returning the cached response. If no match qualifies, generate a new response.

<figure style="margin: 1.25rem 0; max-width: 660px; break-inside: avoid;">
  <img src="../../../images/llmops/semantic-similarity.png" alt="Illustrative similarity scores for a cached VOO and QQQ comparison. Two paraphrases score 0.97 and 0.95, the VOO dividend yield question scores 0.71, and a Kubernetes question scores 0.12." width="1276" height="624" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Illustrative cosine similarity to the cached question “What is the difference between VOO and QQQ?”</figcaption>
</figure>

Cosine similarity is `(A · B) / (‖A‖ × ‖B‖)`. When both embeddings have unit length, their dot product gives the cosine similarity. [Sentence Transformers similarity documentation](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html)

#### Python example

```bash
python -m pip install sentence-transformers numpy
```

```python
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
semantic_cache = []
THRESHOLD = 0.95


def get_embedding(question):
    return model.encode(question, normalize_embeddings=True)


def cache_response(question, answer):
    semantic_cache.append((get_embedding(question), answer))


def find_cached_response(question):
    if not semantic_cache:
        return None

    query = get_embedding(question)
    scores = [float(np.dot(query, vector)) for vector, _ in semantic_cache]
    best = int(np.argmax(scores))
    if scores[best] >= THRESHOLD:
        return semantic_cache[best][1]
    return None


original = "What is the difference between VOO and QQQ?"
cache_response(original, "Example cached fund comparison.")

for question in (original, "Compare VOO with QQQ"):
    answer = find_cached_response(question)
    print(f"{question} -> {answer if answer is not None else 'MISS'}")
```

The example keeps vectors in memory and uses `0.95` as a demonstration threshold. The model may download weights on its first run, and the score for the paraphrase can differ from the table. [Sentence Transformers model API](https://sbert.net/docs/package_reference/sentence_transformer/model.html)

Use a similarity score to find candidates, then check the intent, entities, permissions, numerical parameters, and freshness before reusing a response. For example, “Should I buy AAPL?” and “Should I sell AAPL?” may have similar embeddings while asking for different actions.

| Vector search option | Deployment | Example use |
| --- | --- | --- |
| Redis vector search | Local or cloud | Semantic caches |
| ChromaDB | Local or server | Prototypes and RAG |
| PostgreSQL with pgvector | Local or cloud | Existing PostgreSQL applications |
| Qdrant | Local or cloud | Vector search |
| Milvus | Distributed deployment available | Large vector collections |
| FAISS | In-process library | In-memory similarity search |

## Provider-level prompt caching

Provider prompt caching reuses processing for the identical beginning of a request. The model still processes any new suffix and generates a fresh response. In this illustrative RAG example, the two requests can share a 7,000-token prefix. Actual eligibility depends on the provider, model, and request configuration. [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)

<figure style="margin: 1.25rem 0; max-width: 660px; break-inside: avoid;">
  <img src="../../../images/llmops/provider-prompt-prefix.png" alt="Two requests each have 7,500 input tokens. The 2,000-token system prompt and 5,000 tokens of shared documents form a reusable prefix. Each question contributes 500 distinct tokens." width="1320" height="524" style="display: block; max-width: 100%; height: auto;">
  <figcaption>A 7,000-token shared prefix followed by a different 500-token question in each request.</figcaption>
</figure>

### Optimize the shared prefix

Place stable instructions and shared reference material before the variable question. Keep timestamps, request IDs, and user-specific information after the reusable prefix when the application needs to include them. [OpenAI guide to keeping the prefix unchanged](https://developers.openai.com/api/docs/guides/keep-prefix-unchanged)

```python
def build_messages(system_prompt, shared_reference_documents, user_question):
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Reference material:\n{shared_reference_documents}"},
        {"role": "user", "content": user_question},
    ]
```

On supported OpenAI Chat Completions models, inspect token usage on the `response` object returned by `client.chat.completions.create()`. [OpenAI Chat Completions usage example](https://developers.openai.com/cookbook/examples/prompt_caching101)

```python
usage = response.usage
if usage is not None:
    details = usage.prompt_tokens_details
    cached_tokens = (details.cached_tokens or 0) if details else 0
    print("Input tokens:", usage.prompt_tokens)
    print("Output tokens:", usage.completion_tokens)
    print("Cached input tokens:", cached_tokens)
```

The provider manages this cache. Activation, minimum prefix length, retention, and rates vary by model and API configuration. Supported models can charge a reduced rate for cached input, and some configurations have separate pricing for cache writes. [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching) · [OpenAI API pricing](https://developers.openai.com/api/docs/pricing)
