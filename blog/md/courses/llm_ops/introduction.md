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

This course breaks LLMOps down into focused topics: this introduction covers the system architecture and prompt versioning, followed by separate pages for [caching](caching.html), [observability](observability.html), and [cost tracking](cost_tracking.html).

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
