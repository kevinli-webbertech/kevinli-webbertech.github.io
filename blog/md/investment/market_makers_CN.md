# 什么是做市商（Market Maker）

> 本文数据为公开资料整理，截至 2026年12月，仅作科普参考，不构成投资建议。买卖价差示例为示意性数字，非实时报价。

## 定义

**做市商（Market Maker）**是持续在交易所或场外市场报出买价（Bid）和卖价（Ask）的机构，承担为市场提供流动性的角色。它们通过买卖价差（Bid-Ask Spread）赚取利润，同时承担持有库存（Inventory）的风险。

在现代美股市场，绝大多数做市业务由高频交易（HFT）公司完成，例如 **Citadel Securities、Virtu Financial、Jane Street** 等。据行业估算，**Citadel Securities 约占美股总成交量的 25%，并执行约 50% 的散户股票订单**（第三方行业资料估算，非官方披露数字，仅供数量级参考）。

## 市场结构概览

![简化版美股市场结构：散户交易者向券商提交买卖委托，券商将订单路由至做市商或证券交易所；做市商自身也在交易所进行交易](../../images/investment/market_structure_overview.png)

散户（个人）交易者向券商下达买卖委托，例如 Fidelity、Schwab 或 Interactive Brokers（IBKR），券商负责订单路由和账户管理，并返回成交确认。券商会将该订单路由至**做市商**（例如 Citadel Securities 或 Virtu），由做市商报出买卖价格提供流动性；或者直接路由至**证券交易所**（例如 NYSE 或 NASDAQ），由交易所通过电子订单簿撮合买卖双方。做市商本身也会在交易所中进行交易，因此这两条路径并非互斥。

## 如何读懂双边报价（真实场景示例）

| 报价 | 每股价格 | 对投资者的含义 |
|---|---|---|
| 买价 Bid | $9.98 | 做市商愿意买入的价格，投资者可以按此价卖出 |
| 卖价 Ask | $10.02 | 做市商愿意卖出的价格，投资者可以按此价买入 |

买卖价差为每股 **$0.04**。如果 $10.02 的卖价仍然有效且至少有 1,000 股可成交，按此价买入 1,000 股需支付 **$10,020**（费用另计）。报价会随市场实时变化，显示价格也只适用于当时的可成交数量。

### 补充示例：多档盘口（Level 2）

| 报价类型 | 价格 | 数量（股） |
|---|---|---|
| 买价 Bid | $101.28 | 2,500 |
| 买价 Bid | $101.27 | 4,000 |
| 买价 Bid | $101.26 | 6,200 |
| 卖价 Ask | $101.29 | 2,800 |
| 卖价 Ask | $101.30 | 4,500 |
| 卖价 Ask | $101.31 | 5,600 |

*示例表格为示意性盘口数据，用于说明买卖价差的概念，非真实市场报价。*

```mermaid
flowchart LR
    I1["投资者 A（买方）"] -- "按Ask价买入" --> MM["做市商\nMarket Maker"]
    I2["投资者 B（卖方）"] -- "按Bid价卖出" --> MM
    MM -- "赚取 Bid-Ask 价差" --> Profit["做市利润"]
```

## 做市商如何赚钱、又承担什么风险

买卖价差是做市商潜在的收入来源。一个简化的量化例子：做市商报价 Bid $50.00 / Ask $50.01，如果它在 $50.00 买入、在 $50.01 卖出，每股赚 $0.01 价差；假设每天成交 100 万股，粗略毛利约为 **$10,000**（尚未扣除技术成本、交易所费用、人工成本）。

![做市商收益示例：做市商报出买价 $99.98、卖价 $100.02，按买价从散户卖方买入股票，又按卖价卖给散户买方，从中赚取 $0.04 的买卖价差](../../images/investment/market_maker_spread_example.png)

另一个示意性例子：做市商报价 Bid $99.98 / Ask $100.02，买卖价差为 **$0.04**。散户卖方的股票（通过券商）以 $99.98 的买价被买走，散户买方的委托（同样通过券商）则以 $100.02 的卖价成交。以 1,000 股计算，这笔价差的潜在毛收入为 **$40**（假设双边均按报价成交，尚未扣除对冲成本、手续费和库存损失）。

但如果做市商买入股票后，价格在其卖出或对冲之前下跌，这笔头寸的亏损可能超过已经赚取的价差——对冲成本和交易成本也会影响最终的实际损益。

## 美国市场实例

**Citadel Securities** 为美国股票提供流动性，并在纽约证券交易所担任指定做市商（Designated Market Maker）。**Virtu Financial** 在包括美国在内的多个市场为不同证券提供做市服务。据第三方行业资料估算，**Citadel Securities 约占美股总成交量的 25%，并执行约 50% 的散户股票订单**（非官方披露数字，仅供数量级参考）。

## 资产管理、证券经纪与做市如何并存

多家知名机构同时经营不止一类业务；同一品牌下，具体由哪个法律实体扮演什么角色，取决于交易中提供的是哪项服务：

| 机构 | 业务分工 | 披露/角色 |
|---|---|---|
| Vanguard（先锋领航） | 管理基金，并通过 Vanguard Brokerage Services 提供零售证券经纪服务 | 证券经纪 |
| Fidelity Investments（富达投资） | 管理投资，并通过 Fidelity Brokerage Services LLC 处理客户委托 | 证券经纪 |
| Charles Schwab（嘉信理财） | Schwab Asset Management 管理嘉信的基金和 ETF；Charles Schwab & Co. 提供证券经纪服务 | 经纪与投资顾问 |
| J.P. Morgan（摩根大通） | 管理投资，通过 J.P. Morgan Securities LLC 提供证券经纪服务，并在股票和固定收益等市场参与做市 | 证券经纪 + 做市 |
| Goldman Sachs（高盛） | 管理客户资产；Goldman Sachs & Co. LLC 还为客户执行证券经纪交易，并开展做市业务 | SEC 备案 |

例如：通过 Fidelity（富达）买入 Vanguard（先锋领航）的 ETF 时，Vanguard 管理该基金，Fidelity 处理你的买入委托，而做市商则可能作为交易对手、把 ETF 份额卖给你。

## 做市商 vs 券商（Broker）

| 角色 | 主要职责 | 美国市场实例 |
|---|---|---|
| 客户经纪商（Broker） | 接收客户委托，将订单发送至执行渠道或以其他方式安排成交 | Charles Schwab、Fidelity Brokerage Services、Vanguard Brokerage Services、Interactive Brokers LLC、Robinhood Financial LLC、E\*TRADE（摩根士丹利）、Merrill Edge（美国银行） |
| 做市商（Market Maker） | 报出买卖价格和可成交数量，可能作为买方或卖方成交，并承担相应的头寸风险 | Citadel Securities、Virtu Financial、Jane Street、Susquehanna (SIG)、Optiver、IMC Trading |
| 兼有两类业务的机构 | Goldman Sachs & Co. LLC 提供证券经纪服务并参与做市；J.P. Morgan 也开展两类业务；GTS 旗下 GTS Securities 负责做市，GTS Execution Services 提供代理执行服务 | Goldman Sachs & Co. LLC、J.P. Morgan 证券经纪/做市、GTS |

### 职责与业务模式一览

![对比散户交易者、券商、做市商三者职责与业务模式的表格](../../images/investment/responsibilities_business_models.png)

| | 散户交易者 | 券商 | 做市商 |
|---|---|---|---|
| 主要角色 | 投资或交易 | 提供市场准入 | 提供流动性 |
| 代表机构 | 个人投资者 | Fidelity、IBKR、Schwab | Citadel Securities、Virtu |
| 收入来源 | 资本利得、股息 | 利息、佣金、手续费，适用时包括 PFOF（订单流付款） | 买卖价差、交易收入 |
| 主要风险 | 投资亏损 | 运营与信用风险 | 库存与市场风险 |
| 是否持有股票 | 通常持有 | 有时持有 | 经常持有，作为库存 |
| 是否报出买卖价格 | 可提交限价委托 | 不一定 | 是 |

### 做市商 vs 机构交易者（Institutional Trader）

做市商**并不等同于**机构交易者。做市商的核心职能是持续报出双边（买/卖）价格，并随时准备作为交易对手方完成买卖，借此赚取买卖价差，同时承担库存风险。机构交易者则泛指任何大型机构——例如共同基金、养老基金、对冲基金或银行自营交易部门——它们以大额委托买卖证券，通常是在**吃掉**做市商挂出的报价（即提取流动性），而不是提供流动性。有些机构（例如银行的交易部门）可能在某些产品上扮演做市商的角色，又在其他产品上作为机构交易者参与市场，但这是两种不同的角色，并非同一类参与者的别称。

一个有公开披露的实例：**Charles Schwab（嘉信理财）2026 年第一季度订单路由报告**将 Citadel Securities 和 Virtu Americas 列为部分美国股票订单的执行渠道。

延伸阅读：[什么是 AUM](what_is_aum_CN.md) · [什么是 Broker（券商/经纪商）](brokerages_broker_dealers_CN.md)

## 订单流付款（Payment for Order Flow，PFOF）

部分做市商会向零售券商支付费用，以换取券商将客户订单路由给它们。

![订单流付款（PFOF）示意图：散户交易者的订单流向券商，券商将订单流路由给做市商，做市商向券商支付费用](../../images/investment/pfof_flow.png)

并非所有券商都接受股票订单的 PFOF。无论采用何种报酬安排，券商都需承担最佳执行（best-execution）义务。

### 用简单的语言理解这层关系

![总结散户交易者、券商、做市商与证券交易所之间关系的示意图](../../images/investment/market_structure_relationship_summary.png)

- **散户交易者（散户）**：希望通过价格波动和股息获取投资回报。
- **券商**：作为连接投资者与交易场所的中介。
- **做市商**：作为流动性提供者，促成交易并寻求交易利润。
- **证券交易所**：提供一个有组织的市场，用于撮合买卖订单。

可以这样类比：券商就像房产中介，做市商就像买卖库存的经销商，交易所则像一个集市。

对散户投资者而言，零佣金交易并不等于零交易成本——买卖价差、滑点和成交质量同样重要。

## 做市商的角色与风险

- **提供流动性**：让投资者可以随时以合理价格买卖，减少"找不到对手方"的等待时间。
- **承担库存风险**：在买入和卖出之间的时间差里，价格可能向不利方向移动。
- **逆向选择风险**：当有信息优势的交易对手（如知情交易者）与做市商成交时，做市商可能持续亏损。
- **集中度风险**：如果极少数做市商占据了大部分成交量（如上文 Citadel Securities 的市占率），一旦其系统或资金出现问题，可能对市场流动性造成系统性影响。

## 参考来源

- NEBULA BUSINESS 视频脚本：《做市商》，美国证券市场
- SEC：Trade execution and quote size
- Citadel Securities：Equities market making
- Virtu Financial：Form 10-K
- Charles Schwab 2026 年第一季度订单路由报告
- [fffinstill：Market Makers & Liquidity Providers](https://fffinstill.com/learning/concepts/market-makers-liquidity-providers)（行业市占率与价差机制的科普说明，第三方估算）
- [The Ethics Reporter：Market Maker Profit / Bid-Ask Spread](https://www.theethicsreporter.com/kevin-nutter/market-maker-spread-economics)
