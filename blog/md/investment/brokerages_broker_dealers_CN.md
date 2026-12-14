# 什么是 Broker（券商/经纪商）

![什么是broker](../../images/investment/brokerages_broker_dealers_thumb.png)

> 配套素材：`什么是broker.png`
> 本文为科普整理，截至 2026年12月，不构成投资建议。具体佣金、费用请以各券商官网最新披露为准。

## 定义

**Broker（券商/经纪商）**是受监管的中介机构或个人，代表投资者在交易所或场外市场买卖股票、ETF、债券等证券，并从中收取费用或佣金。简单说：散户通常无法直接到交易所下单，必须通过 Broker 转发订单。

在美国证券市场术语中，**broker（经纪商）**代表他人交易，**dealer（自营交易商）**以自身账户开展证券买卖业务；注册的 **broker-dealer（经纪交易商）**在不同交易中可以承担两种角色。

```mermaid
flowchart LR
    Investor["投资者"] -- "下单交易" --> Broker["Broker\n券商"]
    Broker -- "资金托管" --> Custody["客户资金/证券托管"]
    Broker -- "资金结算" --> Clearing["资金结算 (清算所)"]
    Broker -- "路由订单" --> Market["交易市场/交易所"]
    Broker -- "提供服务" --> Service["研究报告/客服/工具"]
```

## 一笔 ETF 委托是如何执行的

客户提交买入 1,000 份 ETF 的委托，限价为每份 **$10.02**（即客户愿意支付的最高单价）。券商可将委托路由至交易所、做市商或其他执行渠道。如果全部按每份 $10.02 成交，成交金额为 **$10,020**（费用另计）。限价委托也可能以更低价格成交、只成交一部分，或完全没有成交。

一个有公开披露的实例：**Charles Schwab（嘉信理财）2026 年第一季度订单路由报告**将 Citadel Securities 和 Virtu Americas 列为部分美国股票订单的执行渠道。

## 美国证券市场的关键角色

| 角色 | 说明 |
|---|---|
| Charles Schwab、Fidelity Investments | 提供零售证券经纪服务 |
| NYSE、Nasdaq | 运营交易所 |
| SEC（美国证券交易委员会） | 联邦证券监管机构 |
| FINRA | 监管会员经纪交易商的自律组织（SRO） |
| NSCC（DTCC 旗下） | 在成交后为符合条件的证券交易提供清算服务 |

## 两种主要类型

| 类型 | 特点 | 典型费用模式 | 例子 |
|---|---|---|---|
| **全服务券商（Full-Service Broker）** | 提供一对一投资建议、财务规划，建立长期客户关系 | 按交易收取较高佣金，常搭配有申购费的基金（load fund）及 12b-1 营销费，或收取 wrap fee（打包费） | 传统私人银行/财富管理顾问 |
| **折扣/网络券商（Discount / Online Broker）** | 自助交易为主，不提供个性化建议 | 多数美股、ETF 交易已免佣金（commission-free） | Charles Schwab、Fidelity、Interactive Brokers (IBKR) |

### 免佣金券商如何盈利？

许多"零佣金"券商通过以下方式获得收入：

- **订单流付费（Payment for Order Flow, PFOF）**：将客户订单路由给做市商执行，做市商为获得订单流向券商付费。
- **账户现金利息**：客户现金余额产生的利息收入。
- **融资融券利息**：margin 账户的利息收入。
- **增值服务订阅费**：如高级数据、研究工具。

## 选择 Broker 时需要关注的点

1. 是否免佣金、是否有账户最低资金要求。
2. 订单执行质量（Payment for Order Flow 可能影响成交价格优劣，需关注"价格改善"数据）。
3. 平台工具（图表、扫描器、API）是否满足自己的交易风格。
4. 资金/证券是否受 SIPC 等保护机制覆盖，以及监管资质。

## Broker vs. 做市商（Market Maker）

Broker 接收客户委托并安排成交；做市商报出买卖价格，并可能用自身账户作为交易对手。一个金融集团可以同时开展两类业务，也可以由不同的关联公司分别开展。

| 角色 | 主要职责 | 美国市场实例 |
|---|---|---|
| 客户经纪商（Broker） | 接收客户委托，将订单发送至执行渠道或以其他方式安排成交 | Charles Schwab、Fidelity Brokerage Services、Vanguard Brokerage Services、Interactive Brokers LLC、Robinhood Financial LLC、E\*TRADE（摩根士丹利）、Merrill Edge（美国银行） |
| 做市商（Market Maker） | 报出买卖价格和可成交数量，可能作为买方或卖方成交，并承担相应的头寸风险 | Citadel Securities、Virtu Financial、Jane Street、Susquehanna (SIG)、Optiver、IMC Trading |
| 兼有两类业务的机构 | Goldman Sachs & Co. LLC 提供证券经纪服务并参与做市；J.P. Morgan 也开展两类业务；GTS 旗下 GTS Securities 负责做市，GTS Execution Services 提供代理执行服务 | Goldman Sachs & Co. LLC、J.P. Morgan 证券经纪/做市、GTS |

假设你通过 Fidelity（富达）提交 ETF 买入委托：Fidelity 就是你的券商；如果委托与做市商每份 $10.02 的卖价成交，该做市商就是卖方。订单也可能在交易所与其他投资者直接成交。

延伸阅读：[什么是 AUM](what_is_aum_CN.md) · [什么是做市商](market_makers_CN.md)

## 参考来源

- NEBULA BUSINESS 视频脚本：《券商与经纪交易商》，美国证券市场
- SEC：Guide to Broker-Dealer Registration
- SEC：Trade execution and order routing
- Charles Schwab：Brokerage；2026 年第一季度订单路由报告
- Fidelity Investments：Investing and trading
- NYSE：Trading markets；Nasdaq：The Nasdaq Stock Market
- FINRA：About FINRA
- DTCC：National Securities Clearing Corporation
- [NerdWallet：What Is a Stockbroker?](https://www.nerdwallet.com/investing/learn/what-is-a-broker)
- [Bogleheads Wiki：Broker](https://www.bogleheads.org/wiki/Broker)
