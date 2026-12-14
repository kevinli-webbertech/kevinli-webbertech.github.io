# 什么是 AUM（管理资产规模）

![什么是AUM](../../images/investment/what_is_aum_thumb.png)

> 配套素材：`什么是AUM_v1.png`、`什么是AUM_v2.png`
> 本文数据为公开资料整理，截至 2026年12月，仅作科普参考，不构成投资建议。资产管理规模会随市场波动和资金进出每日变化。

## 定义

**AUM（Assets Under Management，管理资产规模）**是指一家资产管理公司、基金公司或金融机构代表客户所管理的全部资产的市场价值总和，通常包括现金、股票、债券、另类资产等。

AUM 是衡量一家资产管理机构规模、客户信任度、以及收费基础的核心指标——大多数基金和投顾的管理费都是按 AUM 的一定百分比（如 0.03%–1% 不等）收取的。

## AUM 是怎么变化的

```mermaid
flowchart LR
    A["期初 AUM"] --> B["+ 净申购资金\n(Net New Inflows)"]
    B --> C["+/- 市场涨跌\n(Market Appreciation / Depreciation)"]
    C --> D["- 赎回/提款\n(Outflows)"]
    D --> E["期末 AUM"]
```

AUM 的变化来自两个来源：**资金流**（投资者净申购或赎回）和**市场表现**（持仓资产价格涨跌）。即使没有新增资金，牛市也会让 AUM 自然增长；熊市即使没有赎回，AUM 也会下降。

**举例**：期初 AUM 为 1 亿美元，客户净流入 500 万美元，投资增值 300 万美元。若无其他变动，期末 AUM 为 1.08 亿美元。比较不同机构时，应核对估值日期、币种及纳入的产品或账户范围，并确认采用的是机构自行披露口径还是监管申报口径（两者定义可能不同）。

## 主要机构披露的管理资产（AUM）

| 机构或业务分部 | 披露口径 | 规模（万亿美元） | 统计日期 | 机构或母公司总部 |
|---|---|---|---|---|
| BlackRock | 管理资产规模 | 14.0 | 2025-12-31 | 美国纽约州纽约市 |
| Vanguard | 管理资产规模 | 11.9 | 2026-03-31 | 美国宾州马尔文 |
| Fidelity Investments | 管理资产 | 7.1 | 2025-12-31 | 美国马萨诸塞州波士顿 |
| State Street Investment Management | 管理资产规模 | 5.67 | 2025-12-31 | 美国马萨诸塞州波士顿 |
| JPMorgan Chase Asset & Wealth Management | 分部管理资产规模 | 4.791 | 2025-12-31 | 美国纽约州纽约市 |

## 主要平台披露的其他资产指标（非严格意义的 AUM，仅供对比）

| 机构或业务分部 | 披露口径 | 规模（万亿美元） | 统计日期 | 机构或母公司总部 |
|---|---|---|---|---|
| Charles Schwab | 客户总资产 | 11.903 | 2025-12-31 | 美国得州韦斯特莱克 |
| Morgan Stanley Wealth Management | 客户总资产 | 7.381 | 2025-12-31 | 美国纽约州纽约市 |
| UBS Group | 投资资产总额 | 7.005 | 2025-12-31 | 瑞士苏黎世 |
| Goldman Sachs Asset & Wealth Management | 监督管理资产（AUS） | 3.606 | 2025-12-31 | 美国纽约州纽约市 |
| Edward Jones | 服务范围内的客户资产 | 2.481 | 2025-12-31 | 美国密苏里州德佩雷斯 |

*表中为代表性机构实例，金额对应所列机构或业务分部；不同公司披露口径不同（AUM、监管资产、客户总资产、监督管理资产等定义有别），数字不能逐一直接对比，仅作数量级参考。UBS 集团披露的总额含部分重复计算的资产。*

**为什么口径重要**：摩根大通资产与财富管理分部在 2025 年末披露的 AUM 为 4.791 万亿美元，而客户总资产为 7.118 万亿美元——后者还包含托管、经纪、行政管理及存款，口径明显更宽。

## AUM 与交易角色的关系

AUM 衡量的是资产管理人管理的资产价值，这和"谁来执行交易"是两回事：**券商（Broker）**处理客户委托，**做市商（Market Maker）**报出买卖价格并可能成为交易对手。同一金融集团常常同时经营多类业务（见下表），具体某笔交易中谁扮演什么角色，取决于参与的法律实体和提供的服务。

| 机构 | 业务分工 |
|---|---|
| Vanguard（先锋领航） | 管理基金，并通过 Vanguard Brokerage Services 提供零售证券经纪服务 |
| Fidelity Investments（富达投资） | 管理投资，并通过 Fidelity Brokerage Services LLC 处理客户委托 |
| Charles Schwab（嘉信理财） | Schwab Asset Management 管理嘉信的基金和 ETF；Charles Schwab & Co. 提供证券经纪服务 |
| J.P. Morgan（摩根大通） | 管理投资，通过 J.P. Morgan Securities LLC 提供证券经纪服务，并在股票和固定收益等市场参与做市 |
| Goldman Sachs（高盛） | 管理客户资产；Goldman Sachs & Co. LLC 还为客户执行证券经纪交易，并开展做市业务 |

延伸阅读：[什么是做市商](market_makers_CN.md) · [什么是 Broker（券商/经纪商）](brokerages_broker_dealers_CN.md)

## ETF 行业的 AUM 规模（作为对比）

- 全球 ETF 总资产规模约 **$23.2 万亿美元**（截至 2026年9月，ETFGI 数据，较 2025年底 $19.1 万亿增长约 21.3%）。
- 全球 ETF/ETP 数量约 **16,355 支**（2026年9月，ETFGI）。
- 美国本土股票类 ETF 资产约 **$10,394.8 亿美元**，占美国 ETF 总资产的 **64.3%**（2026年10月，ICI 美国投资公司协会数据）。

## 为什么 AUM 对普通投资者重要

1. **费用基础**：基金/ETF 的管理费（expense ratio）通常按 AUM 百分比收取，AUM 越大，规模效应下费率往往越低。
2. **流动性与稳定性**：AUM 较大的基金通常交易更活跃、买卖价差更小。
3. **信任指标**：AUM 增长可能反映市场对该机构策略的信心，但 AUM 大不等于业绩好，需结合历史回报、费率、风险水平综合判断。

## 参考来源

- NEBULA BUSINESS 视频脚本：《资产管理规模（AUM）》，美国市场实例及瑞银，2025–2026 年披露数据
- BlackRock 10-K 申报；Vanguard/Fidelity SEC Form ADV 数据，经 [Bebop AI 资产管理公司排名整理](https://bebop.ai/companies/largest-asset-management-firms)
- [Wikipedia：全球资产管理公司列表](https://en.wikipedia.org/wiki/List_of_asset_management_firms)
- ETFGI 全球 ETF 行业数据，经 [Axis Intelligence ETF 统计整理](https://axis-intelligence.com/etf-statistics/)
- 美国投资公司协会（ICI）ETF 资产数据
- SEC Form ADV（Regulatory AUM）；Vanguard Form ADV（Principal office）
