### Implement cost tracking in Python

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
