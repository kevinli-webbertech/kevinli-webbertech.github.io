# Why Choose an ETF Portfolio (Combining Multiple ETFs)

![Why choose an ETF portfolio](../../images/investment/why_choose_etf_portfolio_thumb.png)

> Companion graphic: `为什么要选择ETF组合.png`
> Backtest figures below come from third-party historical backtests over specific periods; past results do not predict future performance. Educational material only, not investment advice.

## Definition

An **ETF portfolio (or ETF combo)** means holding several ETFs at once — for example across asset classes, regions, or style factors — to achieve broader diversification than a single ETF, and to adjust the stock/bond mix to match your own risk tolerance.

The classic example is the Bogleheads community's **Three-Fund Portfolio**: U.S. total-market stocks + international stocks + bonds.

## Common ETF portfolio examples

| Portfolio | Typical allocation | Equity share |
|---|---|---|
| Classic 60/40 | 60% U.S. total-market stocks (VTI) + 40% bonds (BND) | 60% |
| Three-Fund Portfolio | 60% U.S. stocks (VTI) + 20% international stocks (VXUS) + 20% bonds (BND), with variants such as 42/18/40 | 60–80% depending on variant |
| Golden Butterfly (five assets) | 20% large-cap growth, 20% small-cap value, 20% cash equivalents, 20% long-term Treasuries, 20% short-term Treasuries | ~60% |

## Historical backtest comparisons (third-party, different periods — reference only)

**Example 1 (15-year backtest, riskharvest.com):**

| Portfolio | Annualized return | Annualized volatility | Sharpe ratio | Max drawdown |
|---|---|---|---|---|
| Three-Fund (60/20/20) | 10.30% | 13.81% | 0.78 | −28.7% |
| 60/40 baseline | 9.45% | 10.81% | 0.89 | −22.7% |
| Golden Butterfly (five assets) | 9.43% | 10.69% | 0.90 | −22.2% |

**Example 2 (portfoliobacktest.io, a different period — reference only):**

| Portfolio | Ending value | Annualized return | Max drawdown |
|---|---|---|---|
| 60% VTI / 40% BND | $24,642 | 9.44% | −21.76% |
| 42% VTI / 18% VXUS / 40% BND (three-fund variant) | $22,723 | 8.56% | −22.10% |

*These two backtests use different historical windows, starting amounts, and rebalancing rules, so the figures should not be mixed across tables — they only illustrate that a more diversified combination does not necessarily raise returns, but it can change the volatility and drawdown profile.*

## Why combine ETFs instead of holding just one

```mermaid
flowchart TD
    A["Single ETF\ne.g., only VOO"] -->|"concentrated in U.S. large caps"| Risk1["Sector/region concentration risk"]
    B["ETF portfolio\nU.S. + intl stocks + bonds"] -->|"diversified across assets/regions"| Risk2["Reduces single-market shock\nsmooths volatility"]
```

1. **Geographic diversification**: holding only U.S. stock ETFs misses international market cycles; adding an international ETF (e.g., VXUS) reduces regional concentration risk.
2. **Stock/bond balance**: adding a bond ETF (e.g., BND) typically reduces overall volatility and max drawdown, at the cost of potentially lower long-run expected return.
3. **Risk-adjusted return**: the backtests above show more diversified combinations sometimes achieve a higher Sharpe ratio — similar or even better return for less volatility is possible, though not guaranteed.

## Sources

- [Risk Harvest: Three-Fund vs Golden Butterfly vs HFEA](https://riskharvest.com/research/three-fund-vs-golden-butterfly-vs-hfea-what-15-years-of-backtesting-actually-shows)
- [PortfolioBacktest.io: Three-Fund vs 60/40 Portfolio Backtest](https://portfoliobacktest.io/explore/three-fund-vs-60-40)
