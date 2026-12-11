# LLMOps Cost Tracking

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

## Implement cost tracking in Python

Pass the total input tokens, the cached subset of those tokens, and the output tokens for one request. The example uses the same hypothetical prices as the calculator, in US dollars per million tokens.

```python
def calculate_llm_cost(
    input_tokens,
    output_tokens,
    cached_tokens=0,
    input_price=2.0,
    cached_price=0.2,
    output_price=8.0
):
    uncached_tokens = input_tokens - cached_tokens

    input_cost = (
        uncached_tokens * input_price
    ) / 1_000_000

    cache_cost = (
        cached_tokens * cached_price
    ) / 1_000_000

    output_cost = (
        output_tokens * output_price
    ) / 1_000_000

    return input_cost + cache_cost + output_cost


cost = calculate_llm_cost(
    input_tokens=2000,
    output_tokens=500,
    cached_tokens=1000
)

print(f"Request cost: ${cost:.6f}")
```

The example prints the estimated cost of one request.

```text
Request cost: $0.006200
```

In production, keep prices in a versioned configuration for each model. Record the pricing version with each estimate so you can reproduce the calculation after rates change.

## Recommended enterprise LLMOps technology stack

This reference architecture fits a DevOps environment built around Java, Spring Boot, Python, Jenkins, Docker, and Kubernetes. React calls the Spring Boot API Gateway. The Python service resolves prompts and checks caches, then sends requests that need inference to LiteLLM. Choose hosted models or local inference according to the workload.

<figure style="margin: 1.25rem 0; max-width: 520px; break-inside: avoid;">
  <img src="../../../images/llmops/enterprise-stack.png" alt="React calls a Python LLM service through Spring Boot. The service uses Git or Langfuse, Redis, and pgvector, and sends model calls to LiteLLM for hosted or local inference." width="1040" height="1078" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Application, cache, and model gateway components. OpenTelemetry, Prometheus, Grafana, and Langfuse support observability across the request path.</figcaption>
</figure>

| Layer | Recommended technology |
| --- | --- |
| Frontend | React and TypeScript |
| Backend API | Java and Spring Boot |
| LLM orchestration | Python and FastAPI |
| Prompt versioning | Git and YAML, with Langfuse for a shared prompt registry |
| Exact response caching | Redis |
| Semantic caching | Redis vector search or pgvector |
| RAG knowledge base | PostgreSQL with pgvector |
| LLM gateway | LiteLLM |
| Distributed tracing | OpenTelemetry |
| LLM observability | Langfuse |
| Metrics | Prometheus |
| Dashboards | Grafana |
| CI/CD | Jenkins and GitHub |
| Containerization | Docker |
| Orchestration | Kubernetes, with Minikube for local development |
| Local LLM inference | Ollama or vLLM |
| Automated evaluation | DeepEval or Ragas |

## Production implementation roadmap

| Phase | Implementation | Priority |
| ---: | --- | --- |
| 1 | Git-based prompt versioning | Essential |
| 2 | Redis exact-match response caching | Essential |
| 3 | Token usage and cost tracking | Essential |
| 4 | Prometheus and Grafana monitoring | High |
| 5 | Automated prompt regression testing | High |
| 6 | Langfuse prompt registry and tracing | High |
| 7 | LiteLLM multi-model gateway | Medium |
| 8 | Semantic caching | Medium |
| 9 | Kubernetes autoscaling | Advanced |
| 10 | A/B testing and canary deployment | Advanced |

Require Redis authentication and TLS, and isolate cache entries by tenant and permission scope. Set request timeouts and define how the service handles cache failures. Prevent simultaneous misses from triggering repeated model calls for the same key, redact sensitive data from telemetry, and automate cache invalidation. [Redis security documentation](https://redis.io/docs/latest/operate/oss_and_stack/management/security/)

For financial applications, set cache expiration according to the freshness requirements of the underlying data. For example, a market price needs an expiration that reflects its update frequency. Keep personalized portfolio analysis scoped to the authorized user.

Treat the Python, Redis, YAML, and Prometheus examples as reference implementations. Validate and harden them in your own environment before deploying them to production.

## Official documentation

| Technology | Documentation |
| --- | --- |
| Langfuse | [Langfuse documentation](https://langfuse.com/docs) |
| Redis | [Redis documentation](https://redis.io/docs/latest/) |
| OpenAI | [API pricing](https://developers.openai.com/api/docs/pricing) |
| LiteLLM | [LiteLLM documentation](https://docs.litellm.ai/docs/) |
| OpenTelemetry | [OpenTelemetry documentation](https://opentelemetry.io/docs/) |
| Prometheus | [Prometheus documentation](https://prometheus.io/docs/introduction/overview/) |
| Grafana | [Grafana documentation](https://grafana.com/docs/grafana/latest/) |
| vLLM | [vLLM documentation](https://docs.vllm.ai/en/latest/) |
| Spring AI | [Spring AI reference](https://docs.spring.io/spring-ai/reference/index.html) |

Start with Git-based prompt versioning, Redis exact-match caching, and Prometheus metrics for token usage and cost. Add Langfuse, semantic caching, and a multi-model gateway as the application's monitoring and routing needs grow.
