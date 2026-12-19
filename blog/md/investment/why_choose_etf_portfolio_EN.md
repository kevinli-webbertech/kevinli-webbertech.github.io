# Why Choose an ETF Portfolio (Combining Multiple ETFs)

> Backtest figures below come from third-party historical backtests over specific periods; past results do not predict future performance. Educational material only, not investment advice.

## Definition

An **ETF portfolio (or ETF combo)** means holding several ETFs at once — for example across asset classes, regions, or style factors — to achieve broader diversification than a single ETF, and to adjust the stock/bond mix to match your own risk tolerance.

The classic example is the [Bogleheads community](https://www.bogleheads.org/wiki/Three_fund_portfolio)'s **Three-Fund Portfolio**: U.S. total-market stocks + international stocks + bonds.

## Common ETF portfolio examples

| Portfolio | Typical allocation | Equity share |
|---|---|---|
| Classic 60/40 | 60% U.S. total-market stocks ([VTI](https://investor.vanguard.com/investment-products/etfs/profile/vti)) + 40% bonds ([BND](https://investor.vanguard.com/investment-products/etfs/profile/bnd)) | 60% |
| Three-Fund Portfolio | 60% U.S. stocks ([VTI](https://investor.vanguard.com/investment-products/etfs/profile/vti)) + 20% international stocks ([VXUS](https://investor.vanguard.com/investment-products/etfs/profile/vxus)) + 20% bonds ([BND](https://investor.vanguard.com/investment-products/etfs/profile/bnd)), with variants such as 42/18/40 | 60–80% depending on variant |
| Golden Butterfly (five assets) | 20% each: [Vanguard S&P 500 ETF (VOO)](https://investor.vanguard.com/investment-products/etfs/profile/voo), [Vanguard Morningstar Small-Cap Value ETF (VBR)](https://investor.vanguard.com/investment-products/etfs/profile/vbr), [Vanguard Long-Term Treasury ETF (VGLT)](https://investor.vanguard.com/investment-products/etfs/profile/vglt), [Vanguard Short-Term Treasury ETF (VGSH)](https://investor.vanguard.com/investment-products/etfs/profile/vgsh), and [SPDR Gold MiniShares Trust (GLDM)](https://www.spdrgoldshares.com/usa/gldm/) | 40% |

**Golden Butterfly fund examples (20% each)**

- [Vanguard S&P 500 ETF (VOO)](https://investor.vanguard.com/investment-products/etfs/profile/voo) (U.S. large-cap blend)
- [Vanguard Morningstar Small-Cap Value ETF (VBR)](https://investor.vanguard.com/investment-products/etfs/profile/vbr) (U.S. small-cap value)
- [Vanguard Long-Term Treasury ETF (VGLT)](https://investor.vanguard.com/investment-products/etfs/profile/vglt) (Long-term Treasuries)
- [Vanguard Short-Term Treasury ETF (VGSH)](https://investor.vanguard.com/investment-products/etfs/profile/vgsh) (Short-term Treasuries)
- [SPDR Gold MiniShares Trust (GLDM)](https://www.spdrgoldshares.com/usa/gldm/) (Physical gold)

The five allocations follow the [original Portfolio Charts strategy](https://portfoliocharts.com/portfolios/golden-butterfly-portfolio/?home=usa).

### Asset allocations for the example portfolios

#### Classic 60/40

![U.S. total-market stocks (VTI) 60%; Bonds (BND) 40%](../../images/investment/etf_portfolio_60_40_EN.png)

#### Three-Fund Portfolio (60/20/20)

![U.S. total-market stocks (VTI) 60%; International stocks (VXUS) 20%; Bonds (BND) 20%](../../images/investment/etf_portfolio_three_fund_EN.png)

#### Three-Fund Variant (42/18/40)

![U.S. total-market stocks (VTI) 42%; International stocks (VXUS) 18%; Bonds (BND) 40%](../../images/investment/etf_portfolio_three_fund_variant_EN.png)

#### Golden Butterfly

![VOO large-cap stocks 20%; VBR small-cap value 20%; VGLT long-term Treasuries 20%; VGSH short-term Treasuries 20%; GLDM gold 20%](../../images/investment/etf_portfolio_golden_butterfly_EN.png)

## Historical backtest comparisons (third-party, different periods — reference only)

**Example 1 (15-year backtest, riskharvest.com):** Risk Harvest’s Golden Butterfly variant used a third equity holding in place of the original strategy’s gold allocation.

| Portfolio | Annualized return | Annualized volatility | Sharpe ratio | Max drawdown |
|---|---|---|---|---|
| Three-Fund (60/20/20) | 10.30% | 13.81% | 0.78 | −28.7% |
| 60/40 baseline | 9.45% | 10.81% | 0.89 | −22.7% |
| Golden Butterfly (Risk Harvest variant) | 9.43% | 10.69% | 0.90 | −22.2% |

**Example 2 (portfoliobacktest.io, a different period — reference only):**

| Portfolio | Ending value | Annualized return | Max drawdown |
|---|---|---|---|
| 60% VTI / 40% BND | $24,642 | 9.44% | −21.76% |
| 42% VTI / 18% VXUS / 40% BND (three-fund variant) | $22,723 | 8.56% | −22.10% |

**Performance Comparison (100% QQQ, 100% VOO, and 60% VOO / 40% BND):** Each portfolio started with $10,000 at the December 2021 close and ran through the September 2026 close. Dividends were reinvested, the 60/40 mix was rebalanced each December, and drawdowns were measured using month-end values.

| Portfolio | Ending value | Annualized return | Max drawdown (month-end) |
|---|---|---|---|
| 100% QQQ (Invesco Nasdaq-100 ETF) | ≈$19,131 | 14.6% | −32.6% |
| 100% VOO (Vanguard S&P 500 ETF) | $17,158 | 12.0% | −23.9% |
| 60% VOO / 40% BND | $13,817 | 7.0% | −20.1% |

QQQ had the highest annualized return and the deepest month-end drawdown in this period. The QQQ figures were calculated from published month-end total-return values, normalized to $10,000 at the start. The VOO and 60/40 figures come from FinClaro. [QQQ monthly data](https://www.mutualfund.com/etf/qqq/performance) · [FinClaro backtest](https://finclaro.app/en/etf/backtester?a=VOO%3A100&b=VOO%3A60%2CBND%3A40&dca=0&from=2021-12&inv=10000&reb=annual&to=2026-09)

*Compare rows within each table. The backtests use different historical windows and methods.*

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
