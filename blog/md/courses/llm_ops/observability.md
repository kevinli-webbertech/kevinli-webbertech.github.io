# LLMOps Observability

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
