# 散户投资系列：为什么要选择 ETF 组合

> 本文数据来自第三方历史回测（Backtest），回测结果取决于所选历史区间，不代表未来表现，仅作科普参考，不构成投资建议。

## 定义

**ETF 组合（ETF Portfolio / Combo）**指同时持有多只 ETF（例如覆盖不同资产类别、地区、风格因子），通过组合配置获得比单一 ETF 更全面的分散效果，并根据自身风险承受能力调整股债比例。

最经典的例子是 [Bogleheads](https://www.bogleheads.org/wiki/Three_fund_portfolio) 社区推广的**三基金组合（Three-Fund Portfolio）**：美国全市场股票 + 国际股票 + 债券。

## 常见 ETF 组合示例

| 组合 | 典型配置 | 股票占比 |
|---|---|---|
| 60/40 经典组合 | 60% 美国全市场股票 ([VTI](https://investor.vanguard.com/investment-products/etfs/profile/vti)) + 40% 债券 ([BND](https://investor.vanguard.com/investment-products/etfs/profile/bnd)) | 60% |
| 三基金组合（Three-Fund） | 60% 美股 ([VTI](https://investor.vanguard.com/investment-products/etfs/profile/vti)) + 20% 国际股票 ([VXUS](https://investor.vanguard.com/investment-products/etfs/profile/vxus)) + 20% 债券 ([BND](https://investor.vanguard.com/investment-products/etfs/profile/bnd))，也有 42/18/40 等变体 | 60–80%（视变体而定） |
| 黄金蝴蝶（Golden Butterfly，五资产） | 各占 20%：[先锋标普 500 ETF（VOO）](https://investor.vanguard.com/investment-products/etfs/profile/voo)、[先锋晨星小盘价值 ETF（VBR）](https://investor.vanguard.com/investment-products/etfs/profile/vbr)、[先锋长期美国国债 ETF（VGLT）](https://investor.vanguard.com/investment-products/etfs/profile/vglt)、[先锋短期美国国债 ETF（VGSH）](https://investor.vanguard.com/investment-products/etfs/profile/vgsh)、[SPDR Gold MiniShares Trust（GLDM）](https://www.spdrgoldshares.com/usa/gldm/) | 40% |

**黄金蝴蝶基金示例（各占 20%）**

- [先锋标普 500 ETF（VOO）](https://investor.vanguard.com/investment-products/etfs/profile/voo) (美国大盘股)
- [先锋晨星小盘价值 ETF（VBR）](https://investor.vanguard.com/investment-products/etfs/profile/vbr) (美国小盘价值股)
- [先锋长期美国国债 ETF（VGLT）](https://investor.vanguard.com/investment-products/etfs/profile/vglt) (美国长期国债)
- [先锋短期美国国债 ETF（VGSH）](https://investor.vanguard.com/investment-products/etfs/profile/vgsh) (美国短期国债)
- [SPDR Gold MiniShares Trust（GLDM）](https://www.spdrgoldshares.com/usa/gldm/) (实物黄金)

五项配置依据 [Portfolio Charts 的原版策略](https://portfoliocharts.com/portfolios/golden-butterfly-portfolio/?home=usa)。

### 示例组合的资产配置

#### 经典 60/40 组合

![美国全市场股票 (VTI) 60%；债券 (BND) 40%](../../images/investment/etf_portfolio_60_40_CN.png)

#### 三基金组合（60/20/20）

![美国全市场股票 (VTI) 60%；国际股票 (VXUS) 20%；债券 (BND) 20%](../../images/investment/etf_portfolio_three_fund_CN.png)

#### 三基金组合变体（42/18/40）

![美国全市场股票 (VTI) 42%；国际股票 (VXUS) 18%；债券 (BND) 40%](../../images/investment/etf_portfolio_three_fund_variant_CN.png)

#### 黄金蝴蝶组合

![VOO 美国大盘股 20%；VBR 美国小盘价值股 20%；VGLT 美国长期国债 20%；VGSH 美国短期国债 20%；GLDM 黄金 20%](../../images/investment/etf_portfolio_golden_butterfly_CN.png)

## 历史回测数据对比（第三方回测，区间不同，仅供参考）

**示例 1（15 年回测，riskharvest.com）：** Risk Harvest 回测的黄金蝴蝶变体以第三项股票配置取代了原版策略中的黄金。

| 组合 | 年化回报 | 年化波动率 | 夏普比率 | 最大回撤 |
|---|---|---|---|---|
| 三基金组合（60/20/20） | 10.30% | 13.81% | 0.78 | −28.7% |
| 60/40 基准组合 | 9.45% | 10.81% | 0.89 | −22.7% |
| 黄金蝴蝶（Risk Harvest 变体） | 9.43% | 10.69% | 0.90 | −22.2% |

**示例 2（portfoliobacktest.io 回测，不同区间，仅供横向对比参考）：**

| 组合 | 期末价值 | 年化回报 | 最大回撤 |
|---|---|---|---|
| 60% VTI / 40% BND | $24,642 | 9.44% | −21.76% |
| 42% VTI / 18% VXUS / 40% BND（三基金变体） | $22,723 | 8.56% | −22.10% |

**表现对比（100% QQQ、100% VOO 与 60% VOO / 40% BND）：** 三种配置均在 2021 年 12 月末投入 10,000 美元，持有至 2026 年 9 月末。股息再投资，60/40 组合每年 12 月再平衡，回撤以月末市值计算。

| 组合 | 期末价值 | 年化回报 | 最大回撤（按月末计算） |
|---|---|---|---|
| 100% QQQ（景顺纳斯达克 100 ETF） | 约 $19,131 | 14.6% | −32.6% |
| 100% VOO（Vanguard 标普 500 ETF） | $17,158 | 12.0% | −23.9% |
| 60% VOO / 40% BND | $13,817 | 7.0% | −20.1% |

在这段区间内，QQQ 的年化回报最高，月末最大回撤也最大。QQQ 数据根据已公布的月末总回报序列计算，期初金额统一为 10,000 美元。VOO 和 60/40 组合的数据来自 FinClaro。[QQQ 月度数据](https://www.mutualfund.com/etf/qqq/performance) · [FinClaro 回测](https://finclaro.app/en/etf/backtester?a=VOO%3A100&b=VOO%3A60%2CBND%3A40&dca=0&from=2021-12&inv=10000&reb=annual&to=2026-09)

*各表的回测区间和计算方法不同，请在同一张表内比较。*

## 为什么要用"组合"而不是单一 ETF

```mermaid
flowchart TD
    A["单一 ETF\n例如只买 VOO"] -->|"集中于美国大盘股"| Risk1["行业/地区集中风险"]
    B["ETF 组合\n美股+国际股+债券"] -->|"跨资产/跨地区分散"| Risk2["降低单一市场冲击\n平滑波动"]
```

1. **跨地区分散**：只买美股 ETF 会错过国际市场的表现周期；加入国际股票 ETF（如 VXUS）可以分散地域集中风险。
2. **股债平衡**：加入债券 ETF（如 BND）通常能降低整体组合的波动率和最大回撤，代价是长期预期收益可能略低。
3. **风险调整后收益**：从上面回测数据看，更分散的组合（三基金、黄金蝴蝶）夏普比率有时反而更高，说明"获得同样甚至更高的收益，但承受更小的波动"是可能的，但并非必然规律。

## 参考来源

- [Risk Harvest：Three-Fund vs Golden Butterfly vs HFEA](https://riskharvest.com/research/three-fund-vs-golden-butterfly-vs-hfea-what-15-years-of-backtesting-actually-shows)
- [PortfolioBacktest.io：Three-Fund vs 60/40 Portfolio Backtest](https://portfoliobacktest.io/explore/three-fund-vs-60-40)
