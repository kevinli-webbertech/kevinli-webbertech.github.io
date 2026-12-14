# Brokerages and Broker-Dealers

![What is a broker](../../images/investment/brokerages_broker_dealers_thumb.png)

> Companion graphic: `什么是broker.png`
> Educational material as of December 2026, not investment advice. Check each broker's website for current commissions and fees.

## Definition

A **broker** (or brokerage) accepts customer orders, arranges execution, and reports what was filled. In U.S. securities terminology, a **broker** acts on behalf of others, while a **dealer** buys and sells securities for its own account as a business. A registered **broker-dealer** may act in either capacity depending on the trade — plain retail investors generally cannot place orders directly on an exchange and must route them through a broker.

```mermaid
flowchart LR
    Investor["Investor"] -- "places order" --> Broker["Broker"]
    Broker -- "custody" --> Custody["Client funds/securities custody"]
    Broker -- "settlement" --> Clearing["Settlement (clearinghouse)"]
    Broker -- "routes order" --> Market["Exchange / trading venue"]
    Broker -- "services" --> Service["Research, support, tools"]
```

## What happens to an ETF order

A customer submits an order to buy 1,000 ETF shares with a **$10.02 limit** — the maximum the customer will pay per share. The broker may route the order to an exchange, a market maker, or another execution venue. If all shares fill at $10.02, the trade value is **$10,020** before fees. A limit order can also fill at a lower price, fill partially, or go unfilled.

For a documented example, **Charles Schwab's first-quarter 2026 order routing report** lists Citadel Securities and Virtu Americas as destinations for some U.S. stock orders.

## Where familiar U.S. names fit

| Role | Who |
|---|---|
| Retail brokerage services | Charles Schwab, Fidelity Investments |
| Exchanges | NYSE, Nasdaq |
| Federal securities regulator | SEC |
| Self-regulatory organization overseeing member broker-dealers | FINRA |
| Post-trade clearing for eligible securities trades | NSCC (a DTCC subsidiary) |

## Two main broker types

| Type | Characteristics | Typical fee model | Examples |
|---|---|---|---|
| **Full-service broker** | One-on-one investment advice and financial planning; builds a long-term client relationship | Higher per-trade commissions, often paired with load mutual funds and 12b-1 marketing fees, or a wrap fee | Traditional private-bank / wealth-management advisors |
| **Discount / online broker** | Primarily self-directed trading, no personalized advice | Most U.S. stock and ETF trades are now commission-free | Charles Schwab, Fidelity, Interactive Brokers (IBKR) |

### How do commission-free brokers make money?

Many "zero-commission" brokers earn revenue through:

- **Payment for Order Flow (PFOF)**: routing customer orders to market makers, who pay the broker for that order flow.
- **Interest on cash balances**: interest earned on uninvested customer cash.
- **Margin interest**: interest charged on margin-account balances.
- **Premium subscriptions**: advanced data and research tools.

## What to look for when choosing a broker

1. Whether trades are commission-free and whether there's a minimum account balance.
2. Execution quality — Payment for Order Flow can affect price improvement, so check published execution-quality data.
3. Whether the platform's tools (charting, scanners, APIs) fit your trading style.
4. Regulatory standing and whether funds/securities are covered by protections such as SIPC.

## Broker vs. market maker

A broker takes your order and arranges execution. A market maker quotes prices and may take the other side of a trade using its own account. A financial group can do both, sometimes through separate affiliates.

| Role | What it does | U.S. examples |
|---|---|---|
| Customer broker | Accepts customer orders and routes or otherwise arranges their execution | Charles Schwab, Fidelity Brokerage Services, Vanguard Brokerage Services, Interactive Brokers LLC, Robinhood Financial LLC, E\*TRADE from Morgan Stanley, Merrill Edge (Bank of America) |
| Market maker | Quotes prices and quantities; may trade as the buyer or seller and take on the resulting position risk | Citadel Securities, Virtu Financial, Jane Street, Susquehanna (SIG), Optiver, IMC Trading |
| Businesses with both roles | Goldman Sachs & Co. LLC offers brokerage and makes markets; J.P. Morgan has brokerage and market-making businesses; at GTS, GTS Securities makes markets and GTS Execution Services offers agency execution | Goldman Sachs & Co. LLC, J.P. Morgan brokerage, J.P. Morgan market making, GTS |

Suppose you enter an ETF buy order through Fidelity: Fidelity is your broker. If your order fills against a market maker's $10.02 ask, that market maker is the seller. An order can also match with another investor directly on an exchange.

Further reading: [What Is AUM](what_is_aum_EN.md) · [Market Makers](market_makers_EN.md)

## Sources

- NEBULA BUSINESS video script: "Brokerages and Broker-Dealers," U.S. securities market
- SEC: Guide to Broker-Dealer Registration
- SEC: Trade execution and order routing
- Charles Schwab: Brokerage; Q1 2026 order routing report
- Fidelity Investments: Investing and trading
- NYSE: Trading markets; Nasdaq: The Nasdaq Stock Market
- FINRA: About FINRA
- DTCC: National Securities Clearing Corporation
- [NerdWallet: What Is a Stockbroker?](https://www.nerdwallet.com/investing/learn/what-is-a-broker)
- [Bogleheads Wiki: Broker](https://www.bogleheads.org/wiki/Broker)
