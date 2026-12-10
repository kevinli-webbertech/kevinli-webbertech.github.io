# LLMOps

LLMOps (Large Language Model Operations) applies DevOps and MLOps practices to developing, deploying, monitoring, and maintaining LLM-powered applications. Operating these applications involves tracking prompts, model versions, token usage, response quality, and inference costs alongside application code.

| LLMOps practice | Purpose | Example tools |
| --- | --- | --- |
| Prompt versioning | Track, test, and roll back prompt changes | Git, Langfuse, MLflow |
| Caching | Reduce repeated model calls, latency, and cost | Redis, GPTCache, provider prompt caching |
| Observability | Monitor requests, responses, errors, and performance | OpenTelemetry, Langfuse, Grafana |
| Cost tracking | Monitor token usage and API expenses | LiteLLM, Langfuse, Prometheus |
| Evaluation | Measure response accuracy and quality | Ragas, DeepEval, promptfoo |
| Deployment | Automate testing and production releases | Jenkins, Docker, Kubernetes |

## LLMOps system architecture

<figure style="margin: 1.25rem 0; max-width: 520px; break-inside: avoid;">
  <img src="../../../images/llmops/system-architecture.png" alt="The client calls the API, which selects a prompt and checks Redis. A cache hit returns the stored answer. A miss calls the LLM gateway and stores the result before returning." width="1040" height="1148" style="display: block; max-width: 100%; height: auto;">
  <figcaption>LLMOps request flow with observability across cache hits, model calls, and failures.</figcaption>
</figure>

The application API selects a prompt version and checks the cache. On a hit, it returns the stored response. On a miss, the gateway calls the configured model, such as an OpenAI model, Claude, or a local LLM. The application stores the result in Redis and returns the generated response.

Collect telemetry throughout the request, including cache hits and failures. Trace events show which steps ran, latency indicates where the request spent time, and token usage and cost describe the LLM calls that occurred.

## What is prompt versioning?

Prompt versioning treats prompts as version-controlled software assets. A stock-analysis application might develop its prompt in stages:

| Version | Change | Example prompt |
| --- | --- | --- |
| `v1.0.0` | Initial prompt | Analyze the following stock. |
| `v1.1.0` | Specify analysis criteria | Analyze the following stock based on revenue growth, profitability, valuation, and technical indicators. |
| `v2.0.0` | Define the role and response sections | Act as a financial research assistant. Analyze the supplied data and include fundamentals, technical analysis, risk factors, and a summary. |

Different versions may produce different results, consume different numbers of tokens, or differ in accuracy. With versioning, teams can:

- Review who changed a prompt, when it changed, and why.
- Roll back to a previously tested version.
- Run A/B tests and compare response quality, latency, and cost.
- Reconstruct the prompt configuration used for a historical response.
- Choose which versions run in development, staging, and production.

### Implement prompt versioning with Git

Store each version in its own file and commit it alongside the application code and tests. For example:

```text
llmops-project/
├── prompts/
│   ├── stock_analysis/
│   │   ├── v1.0.0.yaml
│   │   ├── v1.1.0.yaml
│   │   └── v2.0.0.yaml
│   └── customer_support/
│       └── v1.0.0.yaml
├── tests/
├── services/
├── app.py
├── prompt_loader.py
├── llm_service.py
├── config.yaml
├── requirements.txt
├── Jenkinsfile
└── Dockerfile
```

#### Step 1. Define a versioned prompt

`prompts/stock_analysis/v2.0.0.yaml`

```yaml
name: stock_analysis
version: "2.0.0"
description: Structured financial analysis

model: gpt-4.1-mini
temperature: 0.2

system_prompt: |
  You are a financial research assistant.
  Analyze the supplied financial data.
  Do not fabricate financial information.

  Include:
  - Fundamental analysis
  - Technical analysis
  - Risk factors
  - Summary

user_prompt: |
  Analyze the following stock: {symbol}

  Financial data:
  {financial_data}
```

The application fills in `{symbol}` and `{financial_data}` when it renders the user prompt. The YAML asks for four analysis sections. A production prompt can also define a JSON response schema and require explicit labeling of facts and estimates when those distinctions are part of the application’s output contract.

#### Step 2. Load the prompt dynamically in Python

Install PyYAML for loading the prompt and the OpenAI and Redis clients for the caching lab.

```bash
python -m pip install openai pyyaml redis
```

Save this loader as `prompt_loader.py` at the project root. It resolves the files relative to the script, so the paths work from any working directory.

```python
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent


def load_config():
    with (PROJECT_ROOT / "config.yaml").open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_prompt(name, version):
    path = PROJECT_ROOT / "prompts" / name / f"v{version}.yaml"
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)
```

Save the following as `app.py`. After creating `config.yaml` in the next step, run `python app.py` to print the rendered prompt without making a model call. The revenue figure is sample input.

```python
from prompt_loader import load_config, load_prompt

name = "stock_analysis"
version = load_config()["prompts"][name]
prompt = load_prompt(name, version)
message = prompt["user_prompt"].format(
    symbol="AAPL",
    financial_data="Revenue growth: 8%",
)
print(message)
```

#### Step 3. Configure the production version

Save the active versions in `config.yaml`. The loader adds the `v` prefix when it builds the filename.

```yaml
environment: production

prompts:
  stock_analysis: "2.0.0"
  customer_support: "1.0.0"
```

To roll back, set `stock_analysis` to `"1.1.0"` once that version's YAML file is in place and validated. Redeploy or reload the configuration so the service picks up the change.

#### Step 4. Commit prompt changes to Git

These example commands record the change and publish the release tag from the `llmops-project` Git repository.

```bash
git add prompts/ config.yaml prompt_loader.py app.py
git commit -m "Upgrade stock analysis prompt to v2.0.0"
git tag stock-analysis-v2.0.0
git push origin main stock-analysis-v2.0.0
```

### Prompt versioning with CI/CD

1. **Create a version.** Add a new YAML file and submit the change for review.
2. **Trigger the pipeline.** Configure Jenkins to run after a GitHub event.
3. **Evaluate the candidate.** Use representative inputs to test accuracy, output format, latency, and cost.
4. **Compare in staging.** Run the candidate and current production prompt against the same inputs.
5. **Approve and release.** Promote the candidate by updating the production version pin and deploying it.
6. **Monitor production.** Track evaluation results and request metrics. Roll back to the previous prompt version if the release regresses.

Teams with many prompts can manage versions and evaluations in a registry such as Langfuse or MLflow.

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

## LLM observability

Use the same traces, metrics, and logs that support other microservices. Add LLM-specific signals such as the prompt version, response-cache status, provider token usage, and estimated API cost. A trace can show when the service skipped generation, called the model, or encountered an error.

| Dashboard metric | Simulated value | What it measures |
| --- | ---: | --- |
| Daily requests | 12,450 | Application traffic |
| Response cache hit rate | 72.4% | Requests served from the response cache |
| P95 latency | 1.82 s | The 95th percentile of response time |
| Daily LLM cost | $18.42 | Estimated model API charges |

### Daily token consumption

<figure style="margin: 1.25rem 0; max-width: 660px; break-inside: avoid;">
  <img src="../../../images/llmops/daily-token-consumption.png" alt="Grouped bar chart of daily input and output tokens. Both series peak on Thursday and are lowest on Sunday. Daily values are in the table below." width="1276" height="704" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Illustrative daily input and output token volumes, approximated from the supplied chart.</figcaption>
</figure>

| Day | Input tokens | Output tokens |
| --- | ---: | ---: |
| Mon | 830K | 220K |
| Tue | 960K | 270K |
| Wed | 790K | 230K |
| Thu | 1,120K | 320K |
| Fri | 940K | 260K |
| Sat | 490K | 130K |
| Sun | 400K | 110K |

### Implement monitoring with Prometheus

```bash
python -m pip install prometheus-client
```

Save the following as `llm_metrics.py` and run `python llm_metrics.py` to expose sample measurements at `http://127.0.0.1:8000/metrics`. The demo keeps the process running so Prometheus can scrape it. [Prometheus Python client HTTP exporter](https://prometheus.github.io/client_python/exporting/http/)

```python
from threading import Event

from prometheus_client import Counter, Histogram, start_http_server

LLM_REQUESTS = Counter(
    "llm_requests_total",
    "Application requests",
    ["model", "prompt_version", "cache_status"],
)
LLM_TOKENS = Counter(
    "llm_tokens_total",
    "Tokens reported by the model provider",
    ["model", "token_type"],
)
LLM_LATENCY = Histogram(
    "llm_latency_seconds",
    "Application response time in seconds",
)
LLM_COST = Counter(
    "llm_cost_dollars_total",
    "Estimated model API cost in USD",
    ["model"],
)


def record_request(
    *, model, prompt_version, cache_status, elapsed_seconds,
    input_tokens=0, output_tokens=0, cost_dollars=0.0,
):
    LLM_REQUESTS.labels(
        model=model, prompt_version=prompt_version, cache_status=cache_status.lower()
    ).inc()
    LLM_LATENCY.observe(elapsed_seconds)
    LLM_TOKENS.labels(model=model, token_type="input").inc(input_tokens)
    LLM_TOKENS.labels(model=model, token_type="output").inc(output_tokens)
    LLM_COST.labels(model=model).inc(cost_dollars)


if __name__ == "__main__":
    start_http_server(8000, addr="127.0.0.1")
    record_request(
        model="gpt-4.1-mini", prompt_version="2.0.0", cache_status="miss",
        elapsed_seconds=1.25, input_tokens=1500, output_tokens=300,
        cost_dollars=0.002,
    )
    record_request(
        model="gpt-4.1-mini", prompt_version="2.0.0", cache_status="hit",
        elapsed_seconds=0.005,
    )
    Event().wait()
```

In the Redis lab, call `start_http_server` once at startup. Measure elapsed time from entry to `analyze_stock`, then call `record_request` before returning each `HIT` or `MISS`. A hit adds zero model tokens and zero model API cost. On a miss, read the input and output token counts from `response.usage` while the API response is in scope, and apply your configured provider rates to estimate the cost. Keep metric labels bounded by using fields such as model and version. [Prometheus instrumentation practices](https://prometheus.io/docs/practices/instrumentation/)

If Prometheus runs directly on the same machine, add this job to its `prometheus.yml` scrape configuration.

```yaml
scrape_configs:
  - job_name: llmops-lab
    static_configs:
      - targets: ["127.0.0.1:8000"]
```

#### Useful Prometheus queries

Run these queries while Prometheus is scraping a service with ongoing traffic. The two observations in `llm_metrics.py` are sample values for inspecting the endpoint.

| Metric | PromQL |
| --- | --- |
| Request rate per second | `sum(rate(llm_requests_total[5m]))` |
| Token consumption over 24 hours | `sum(increase(llm_tokens_total[24h]))` |
| Estimated API cost over 24 hours | `sum(increase(llm_cost_dollars_total[24h]))` |
| P95 latency in seconds | `histogram_quantile(0.95, sum by (le) (rate(llm_latency_seconds_bucket[5m])))` |

Compute the response-cache hit rate as a percentage of all application requests. [Prometheus query functions](https://prometheus.io/docs/prometheus/latest/querying/functions/)

```promql
100 * sum(rate(llm_requests_total{cache_status="hit"}[5m]))
    / sum(rate(llm_requests_total[5m]))
```

## LLM cost tracking

Track usage per request and aggregate estimates by application, model, and prompt version. For a provider with three token prices quoted per million, estimate the token cost with this formula.

```text
C = (Tu × Pu + Tc × Pc + To × Po) / 1,000,000
```

| Variable | Meaning |
| --- | --- |
| `C` | Estimated token cost |
| `Tu` | Uncached input tokens |
| `Tc` | Cached input tokens |
| `To` | Output tokens |
| `Pu` | Price per million uncached input tokens |
| `Pc` | Price per million cached input tokens |
| `Po` | Price per million output tokens |

When the provider reports cached tokens as a subset of total input and has no other input billing categories, subtract the cached tokens to get the uncached total. If the service bills cache writes separately, use the provider's billing categories to count each token once. Track tool charges and infrastructure costs separately where applicable. [OpenAI prompt caching usage and billing](https://developers.openai.com/api/docs/guides/prompt-caching) · [OpenAI API pricing](https://developers.openai.com/api/docs/pricing)
