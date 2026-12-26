# The Rule of 72 — How Long for Money to Double?

*Split and polished from `Rule40_72.odt`, 2026-12-25. Hidden test page — educational only, not investment advice.*

The **Rule of 72** is a mental shortcut for compound growth. It estimates how many years money takes to **double** at a fixed annual return, or what return is needed to double in a given number of years.

## The formula

> **Years to double ≈ 72 ÷ annual return (%)**
>
> **Return needed to double ≈ 72 ÷ years (%)**

Use the return as a whole percent: for 8%, divide 72 by 8, not by 0.08.

## Easy examples

| Situation | Calculation | Answer |
| --- | --- | --- |
| $10,000 grows at 6% a year | 72 ÷ 6 | Doubles to about $20,000 in **12 years** |
| $10,000 grows at 8% a year | 72 ÷ 8 | Doubles in about **9 years** |
| $10,000 grows at 12% a year | 72 ÷ 12 | Doubles in about **6 years** |
| Inflation is 3% a year | 72 ÷ 3 | Prices double — purchasing power halves — in about **24 years** |
| A debt charges 18% a year and is left unpaid | 72 ÷ 18 | The balance doubles in about **4 years** |
| You want to double in 10 years | 72 ÷ 10 | You need about **7.2% a year** (exact answer: 7.18%) |

The same shortcut works in reverse for anything growing at a steady percentage rate: savings, prices, debt, population, or a company's revenue.

## Mathematical proof

Start with principal $P$ compounding once a year at rate $r$ (as a decimal, so 8% means $r = 0.08$). After $t$ years the value is

$$P(1+r)^t$$

Doubling means this equals $2P$:

$$(1+r)^t = 2$$

Take natural logarithms of both sides:

$$t \ln(1+r) = \ln 2 \qquad\Longrightarrow\qquad t = \frac{\ln 2}{\ln(1+r)}$$

That is the **exact** doubling time. The Rule of 72 comes from approximating the denominator. For small $r$,

$$\ln(1+r) \approx r - \frac{r^2}{2} + \frac{r^3}{3} - \cdots \approx r$$

and $\ln 2 \approx 0.693$. So

$$t \approx \frac{0.693}{r} = \frac{69.3}{R}$$

where $R$ is the return in percent ($R = 100r$). That gives a "Rule of 69.3", which is exact for **continuous** compounding.

For **annual** compounding, $\ln(1+r)$ is a little smaller than $r$, so the true doubling time is a little longer than $69.3/R$ — and the correction grows with $r$. Around the most common return range (roughly 6–10%), the best numerator is almost exactly 72:

| Annual return | Exact years to double, $\ln 2 / \ln(1+r)$ | Rule of 72 | Effective numerator $R \times t$ |
| --- | --- | --- | --- |
| 2% | 35.00 | 36.0 | 70.0 |
| 4% | 17.67 | 18.0 | 70.7 |
| 6% | 11.90 | 12.0 | 71.4 |
| 8% | 9.01 | 9.0 | 72.1 |
| 10% | 7.27 | 7.2 | 72.7 |
| 12% | 6.12 | 6.0 | 73.4 |
| 20% | 3.80 | 3.6 | 76.0 |

At 8% the rule is nearly perfect: $\ln 2 / \ln 1.08 = 9.01$ years, and $72/8 = 9$. The number 72 is also convenient because it divides evenly by 2, 3, 4, 6, 8, 9, and 12, which makes mental arithmetic easy. That combination — accuracy near typical returns plus easy division — is why 72 won over 69.3.

## How accurate is it?

- **Best range:** about 4–12% a year, where the error is roughly 2% or less.
- **Low rates (1–3%):** the rule slightly overestimates the time; 70 is a better numerator.
- **High rates (above ~15%):** the rule underestimates; the effective numerator rises toward 76 at 20% and beyond.

## Caveats

- The rule assumes a **steady** return every year. Real investments fluctuate, and volatility lowers compound growth below the average return.
- It ignores **taxes, fees, and inflation** unless you first convert to a net, after-inflation (real) return.
- Doubling time is not a promise: a past or hoped-for return may not repeat.

## See also

- [The Rule of 40](rule-40.html) — growth plus profit margin for SaaS companies
- [Back to index](../static_docs_test_hidden.html)
