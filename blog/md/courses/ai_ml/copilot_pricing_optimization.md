The chart below is a static fallback showing 10M input tokens, 2M output tokens, 50% cache hits, and zero additional cache-write tokens — the same default scenario as the interactive calculator above. Costs exclude subscription allowances and long-context surcharges. Cache writes are separate from the input total in this model; unavailable write rates are not charged in the estimate.

<figure style="margin: 1.25rem 0; max-width: 648px; break-inside: avoid;">
  <img src="../../../images/copilot_pricing/calculator-default.svg" alt="Bar chart of estimated monthly cost by model for the default scenario of 10M input tokens, 2M output tokens, and a 50% cache hit rate, ranked from cheapest to most expensive." width="648" height="432" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Default calculator scenario: 10M input tokens, 2M output tokens, 50% cache hit rate.</figcaption>
</figure>

## 4. Long-context pricing

| Model | Threshold | Input | Output |
|---|---:|---:|---:|
| Claude Haiku 5.5 | 100K | $0.50 | $2.50 |
| Grok 4.7 | 200K | $4.00 | $12.00 |
| GPT-6 Luna | 272K | $0.20 | $0.75 |
| GPT-6.1 Terra | 272K | $2.00 | $7.50 |
| GPT-6.2 Sol | 272K | $4.00 | $15.00 |
| GPT-6.2 Astra | 272K | $16.00 | $60.00 |

Large repository requests may incur higher rates once the context window crosses these thresholds.

## 5. Model selection for software engineering

| Model | Suggested use | Cost level |
|---|---|---|
| MAI Code 2 Flash | Documentation, simple scripts, minor edits | Very low |
| GPT-6 Luna | Routine coding, SQL, explanations | Very low |
| Claude Haiku 5.5 | Small code changes, unit tests | Very low |
| MAI Code 2 | Daily development, multi-file changes | Low |
| GPT-6.1 Terra | General programming and debugging | Low |
| Gemini 4 Hydrogen | General development | Low–medium |
| GPT-6.2 Sol | Complex implementation and debugging | Medium |
| Claude Sonnet 5.5 | Full-stack development, refactoring | Medium |
| Claude Sonnet 5 | General agent-mode development | Medium |
| Grok 4.7 | General programming | Medium |
| Gemini 4 Neon | Complex code analysis | Medium–high |
| Claude Opus 5.5 | Architecture, difficult debugging | High |
| Gemini 4 Carbon | Advanced repository analysis | High |
| GPT-6.2 Astra | Advanced reasoning, system design | Very high |
| Claude Fable 5.2 | Long-horizon, complex agent tasks | Very high |

Suggested use cases for Java, Spring Boot, Python, React, Docker, and Kubernetes work — not independently benchmarked rankings.

## 6. Recommended cost-optimization strategy

<figure style="margin: 1.25rem 0; max-width: 520px; break-inside: avoid;">
  <img src="../../../images/copilot_pricing/model-selection.svg" alt="Flowchart: software development task leads to a task-complexity decision. Simple tasks route to MAI Flash or GPT-6 Luna. Moderate tasks route to MAI Code 2 or GPT-6.1 Terra. Complex tasks route to Sonnet 5.5 or GPT-6.2 Sol. Unresolved tasks escalate to Opus, Astra, or Fable." width="720" height="370" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Escalate from cheaper models to more expensive ones only when a task proves too hard for the cheaper tier.</figcaption>
</figure>

Start with MAI Code 2 for everyday coding, Sonnet 5.5 or GPT-6.2 Sol for harder tasks, and reserve Astra or Fable for problems cheaper models cannot solve.

## 7. Promotional discounts

| Model | Discount | Expiration (unverified) |
|---|---:|---|
| Copilot Fusion | 30% | Not verified |
| MAI Code 2 | 50% | May 17, 2027 |
| MAI Code 2 Flash | 50% | May 17, 2027 |

After the stated promotion ends, MAI Code 2 would cost $1 input and $5 output; Flash would cost $0.10 input and $0.50 output. Fusion is a routing option and is excluded from the fixed-rate calculator above.

## 8. Why switching models increases cost

> Switching models mid-session resets the prompt cache and may increase cost.

<figure style="margin: 1.25rem 0; max-width: 648px; break-inside: avoid;">
  <img src="../../../images/copilot_pricing/cache-savings.svg" alt="Bar comparison showing 100,000 Sonnet 5.5 input tokens costing $0.20 uncached versus $0.01 cached, a 95% reduction." width="648" height="173" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Cache-read savings for 100,000 Claude Sonnet 5.5 input tokens.</figcaption>
</figure>

100,000 Sonnet 5.5 input tokens cost $0.20 uncached versus $0.01 cached: a 95% cache-read saving, excluding initial cache-write costs. Switching models may require reprocessing system prompts, source files, tool definitions, and conversation history.

- Avoid unnecessary model switching during long sessions.
- Start a new session for unrelated tasks.
- Limit repository context to relevant files.
- Use cheaper models for documentation, Markdown, and HTML.
- Reserve expensive reasoning models for difficult architecture and debugging.

MAI Code 2, GPT-6.1 Terra, and Claude Sonnet 5.5 are suggested candidates to try first. Cheapest per token is not necessarily cheapest per completed task, because retries, reasoning, and tool calls matter.
