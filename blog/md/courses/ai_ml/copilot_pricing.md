# GitHub Copilot: Model Token Price Comparison

<figure style="margin: 1.25rem 0; max-width: 327px; break-inside: avoid;">
  <img src="../../../images/copilot_pricing/copilot-menu.webp" alt="VS Code Copilot model picker menu listing Copilot Fusion, MAI Code 2, MAI Code 2 Flash, Claude Fable 5.2, Claude Opus 5.5, Claude Sonnet 5.5, Claude Sonnet 5, Claude Haiku 5.5, Gemini 4 Carbon, Gemini 4 Neon, Gemini 4 Hydrogen, GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna, and Grok 4.7, with a banner warning that switching models mid-session resets the prompt cache." width="327" height="522" style="display: block; max-width: 100%; height: auto;">
  <figcaption>The VS Code Copilot model picker.</figcaption>
</figure>

Export of a December 11, 2026 conversation. **Verification note:** the rates and promotion dates below are reproduced from that conversation; the underlying official source was not independently verified for this export. Treat them as illustrative until checked against the [GitHub Copilot documentation](https://docs.github.com/en/copilot).

Four pricing metrics matter here: input tokens (prompts, code, files, and context), output tokens (generated code and reasoning), cached input tokens (reused context), and Copilot billing rates (which may differ from direct API pricing). Cache pricing is particularly important in agent mode.

## 1. Token pricing comparison

USD per million tokens, standard context; promotional MAI rates as stated below in [section 7](#7-promotional-discounts).

| Model | Input | Cached input | Cache write | Output |
|---|---:|---:|---:|---:|
| MAI Code 2 Flash | $0.05 | $0.005 | — | $0.25 |
| GPT-6 Luna | $0.1 | $0.01 | $0.125 | $0.5 |
| Claude Haiku 5.5 | $0.1 | $0.01 | $0.125 | $0.5 |
| MAI Code 2 | $0.5 | $0.025 | — | $2.5 |
| GPT-6.1 Terra | $1 | $0.05 | $1.25 | $5 |
| Gemini 4 Hydrogen | $1.5 | $0.075 | — | $7.5 |
| GPT-6.2 Sol | $2 | $0.1 | $2.5 | $10 |
| Claude Sonnet 5.5 | $2 | $0.1 | $2.5 | $10 |
| Claude Sonnet 5 | $2 | $0.2 | $2.5 | $10 |
| Grok 4.7 | $2 | $0.5 | — | $6 |
| Gemini 4 Neon | $3 | $0.15 | — | $15 |
| Claude Opus 5.5 | $4 | $0.2 | $5 | $20 |
| Gemini 4 Carbon | $4 | $0.2 | — | $20 |
| GPT-6.2 Astra | $8 | $0.4 | $10 | $40 |
| Claude Fable 5.2 | $8 | $0.2 | $10 | $40 |

## 2. Output token price comparison

<figure style="margin: 1.25rem 0; max-width: 648px; break-inside: avoid;">
  <img src="../../../images/copilot_pricing/output-prices.svg" alt="Bar chart of output token prices per million tokens, ranging from $0.25 for MAI Code 2 Flash up to $40 for GPT-6.2 Astra and Claude Fable 5.2." width="648" height="432" style="display: block; max-width: 100%; height: auto;">
  <figcaption>Output token prices across the compared models.</figcaption>
</figure>

Astra and Fable are 160 times more expensive per output token than MAI Code 2 Flash under these rates.

## 3. Interactive token cost calculator

Adjust monthly input tokens, output tokens, cache hit rate, and additional cache writes to estimate and rank the monthly cost across every model in the table above.
