# Market Makers

> Compiled from public disclosures as of December 2026. Educational material only, not investment advice. Quote examples are illustrative, not live prices.

## Definition

A **market maker** provides liquidity by quoting prices and quantities at which it is willing to buy and sell a security. It may trade for its own account and manage the position that results, earning a potential profit from the bid-ask spread while bearing inventory risk.

In modern U.S. equity markets, most market making is done by high-frequency trading (HFT) firms such as **Citadel Securities**, **Virtu Financial**, and **Jane Street**. Third-party industry estimates suggest **Citadel Securities handles roughly 25% of total U.S. equity volume and executes about 50% of retail equity orders** (not an official disclosure figure — treat as an order-of-magnitude estimate).

## Reading a two-sided quote (real-world example)

| Quote | Price per share | What it means for an investor |
|---|---|---|
| Bid | $9.98 | Price at which the market maker is willing to buy |
| Ask | $10.02 | Price at which the market maker is willing to sell |

The bid-ask spread is **$0.04** per share. If the ask remains available for at least 1,000 shares, buying them at $10.02 costs **$10,020** before fees. Quotes can change, and the displayed price only applies to the available quantity.

### A deeper look: multi-level (Level 2) quotes

| Quote type | Price | Quantity (shares) |
|---|---|---|
| Bid | $101.28 | 2,500 |
| Bid | $101.27 | 4,000 |
| Bid | $101.26 | 6,200 |
| Ask | $101.29 | 2,800 |
| Ask | $101.30 | 4,500 |
| Ask | $101.31 | 5,600 |

*This table is an illustrative order book used to explain the bid-ask spread concept, not real market data.*

```mermaid
flowchart LR
    I1["Investor A (buyer)"] -- "buys at Ask" --> MM["Market Maker"]
    I2["Investor B (seller)"] -- "sells at Bid" --> MM
    MM -- "captures the spread" --> Profit["Market-making profit"]
```

## How a market maker earns revenue and takes risk

The spread is a potential source of revenue. A simplified example: a market maker quotes Bid $50.00 / Ask $50.01. If it buys at $50.00 and sells at $50.01, it earns $0.01 per share; at 1 million shares traded per day, that is roughly **$10,000** in gross profit before technology costs, exchange fees, and personnel.

But if a market maker buys shares and the price falls before it can sell or hedge, the loss on that position can outweigh the spread it earned. Hedging and transaction costs also affect the final profit or loss.

## U.S. examples

**Citadel Securities** provides liquidity in U.S. equities and serves as a Designated Market Maker on the New York Stock Exchange. **Virtu Financial** makes markets across securities and trading venues, including in the United States.

## Where asset management, brokerage, and market making overlap

Several firms operate more than one of these businesses. AUM measures the assets a firm manages; the role it plays in a given trade depends on the specific entity involved and the service it provides.

| Firm | What it does | Disclosures |
|---|---|---|
| Vanguard | Manages funds and offers retail brokerage through Vanguard Brokerage Services | Brokerage |
| Fidelity Investments | Manages investments and handles customer orders through Fidelity Brokerage Services LLC | Brokerage |
| Charles Schwab | Schwab Asset Management manages Schwab funds and ETFs; Charles Schwab & Co. provides brokerage services | Brokerage and advice |
| J.P. Morgan | Manages investments, offers brokerage through J.P. Morgan Securities LLC, and makes markets in products including equities and fixed income | Brokerage, market making |
| Goldman Sachs | Manages client assets; Goldman Sachs & Co. LLC also executes brokerage trades for clients and makes markets | SEC filing |

If you buy a Vanguard ETF through Fidelity, Vanguard manages the fund and Fidelity handles your order. A market maker may sell you the ETF shares as the counterparty.

## Broker vs. market maker

A broker takes your order and arranges execution. A market maker quotes prices and may take the other side of a trade using its own account. A financial group can do both, sometimes through separate affiliates.

| Role | What it does | U.S. examples |
|---|---|---|
| Customer broker | Accepts customer orders and routes or otherwise arranges their execution | Charles Schwab, Fidelity Brokerage Services, Vanguard Brokerage Services, Interactive Brokers LLC, Robinhood Financial LLC, E\*TRADE from Morgan Stanley, Merrill Edge (Bank of America) |
| Market maker | Quotes prices and quantities; may trade as the buyer or seller and take on the resulting position risk | Citadel Securities, Virtu Financial, Jane Street, Susquehanna (SIG), Optiver, IMC Trading |
| Businesses with both roles | Goldman Sachs & Co. LLC offers brokerage and makes markets; J.P. Morgan has brokerage and market-making businesses; at GTS, GTS Securities makes markets and GTS Execution Services offers agency execution | Goldman Sachs & Co. LLC, J.P. Morgan brokerage, J.P. Morgan market making, GTS |

### Market maker vs. institutional trader

A market maker is **not** the same thing as an institutional trader. A market maker's defining function is quoting continuous two-sided prices and standing ready to act as the counterparty on either side of a trade, earning the bid-ask spread while bearing inventory risk. An institutional trader is any large institution — a mutual fund, pension fund, hedge fund, or bank trading desk — that buys or sells in large size, and typically **takes** the liquidity that a market maker posts rather than providing it. Some firms (for example, a bank's trading desk) can act as a market maker in some products and as an institutional trader in others, but the two labels describe different roles, not the same participant.

For a documented example, **Charles Schwab's first-quarter 2026 order routing report** lists Citadel Securities and Virtu Americas as destinations for some U.S. stock orders.

Further reading: [What Is AUM](what_is_aum_EN.md) · [Brokerages and Broker-Dealers](brokerages_broker_dealers_EN.md)

## Role and risks of a market maker

- **Provides liquidity**: lets investors buy and sell at a reasonable price without waiting to find a counterparty.
- **Bears inventory risk**: prices can move unfavorably in the gap between buying and selling.
- **Adverse-selection risk**: trading against better-informed counterparties can produce persistent losses.
- **Concentration risk**: if a small number of market makers handle most of the volume (as with Citadel Securities' estimated share above), a disruption at one firm could have a systemic effect on market liquidity.

## Sources

- NEBULA BUSINESS video script: "Market Makers," U.S. securities market
- SEC: Trade execution and quote size
- Citadel Securities: Equities market making
- Virtu Financial: Form 10-K
- Charles Schwab Q1 2026 order routing report
- [fffinstill: Market Makers & Liquidity Providers](https://fffinstill.com/learning/concepts/market-makers-liquidity-providers) (third-party estimate of market share and spread mechanics)
- [The Ethics Reporter: Market Maker Profit / Bid-Ask Spread](https://www.theethicsreporter.com/kevin-nutter/market-maker-spread-economics)
