# Intraday trading

_Source: Intraday_trading.odt · extracted 2026-12-25 · images embedded in original: 0_

Below is a practical intraday trading setup that’s commonly used by prop-firm traders (Apex, Topstep, FTMO-style rules). I’ll keep it rule-based, simple, and firm-friendly—focused on consistency, low drawdown, and strict risk control.

### 1️⃣ Market & Timeframe (Prop-Firm Friendly)

Best markets

- Futures: ES, NQ, MNQ, MES (most prop firms prefer futures)

- Forex (FTMO style): EURUSD, GBPUSD, NAS100

- Stocks (less common for prop firms): Large-cap, high liquidity only

Chart setup

| Purpose | Timeframe |

| --- | --- |

| Bias / Trend | 15m or 30m |

| Entry | 1m or 2m |

| Execution confirmation | 5m |

### 2️⃣ Indicators (Minimal & Proven)

#### Moving Averages (Core)

- EMA 9 → momentum

- EMA 21 → intraday trend

- VWAP → institutional reference (VERY important for prop firms)

Optional:

- EMA 200 (on 15m) → session bias

📌 Prop firms prefer traders who trade with trend + VWAP.

### 3️⃣ Trade Bias Rules (NO Overtrading)

#### Bullish Bias

✅ Price above VWAP
✅ EMA 9 > EMA 21
✅ Higher highs & higher lows (15m)

#### Bearish Bias

✅ Price below VWAP
✅ EMA 9 < EMA 21
✅ Lower highs & lower lows (15m)

🚫 No trades against VWAP unless extreme rejection.

### 4️⃣ Entry Setup (High-Probability)

#### Setup A: EMA Pullback (Most Consistent)

- Trend established (VWAP + EMA alignment)

- Price pulls back into EMA 21

- Bullish/bearish candle forms (engulfing / strong close)

- Enter on candle close

Stop

- Below pullback low (long)

- Above pullback high (short)

Target

- 1.5R–2R

- Or next liquidity level / prior high

#### Setup B: VWAP Reclaim / Rejection

- Reclaim → trend continuation

- Rejection → short-term scalp

Used heavily by professional futures traders.

### 5️⃣ Risk Management (Prop-Firm Survival Rules)

#### Position Sizing

- Risk per trade: 0.25%–0.5% max

- Never exceed 1% daily loss

#### Daily Rules

| Rule | Limit |

| --- | --- |

| Max trades/day | 3 |

| Max losers/day | 2 |

| Daily stop | -1% |

| Walk away after | +1.5% |

💡 Prop firms don’t want heroes—they want low variance traders.

### 6️⃣ Example: Apex / Topstep Futures Account

$50K account

- Max risk per trade: $100–150

- ES stop: 4–6 points

- MNQ stop: 15–25 points

- Target: 1.5R+

Golden rule

“Protect drawdown first, profits second.”

### 7️⃣ Trading Session (Very Important)

#### Best Times

- NY Open: 9:30–11:00 AM ET

- London–NY overlap (Forex): 8:00–11:00 AM ET

🚫 Avoid:

- Lunch chop (11:30–1:30)

- News spikes (CPI, FOMC) unless experienced

### 8️⃣ Prop-Firm Evaluation Strategy

Phase 1

- Trade 1 contract only

- Focus on A+ setups

- Aim for small daily gains

Phase 2

- Same rules, even if “ahead”

- No revenge trades

- Scale only after passing

### 9️⃣ Simple Prop-Firm Checklist (Before Each Trade)

✅ Trend aligned (15m)
✅ Price vs VWAP
✅ Clear stop defined
✅ Risk < 0.5%
✅ R:R ≥ 1.5

If ANY answer is ❌ → no trade

### 10️⃣ Want This Turned Into:

- 📊 Printable trading plan (PDF)

- 📈 TradingView indicator layout

- 🧠 Automation / backtesting rules

- 📉 Prop-firm risk calculator (Excel or Python)

Tell me which prop firm + market (ES, NQ, Forex) and I’ll tailor it exactly to their rules.

=========================================================================

Here’s a clear, prop-firm–ready way to use VWAP with EMA-9 for intraday trading. This combo is popular because it keeps you on the right side of institutions (VWAP) while timing entries with momentum (EMA-9).

### 1️⃣ What Each Indicator Does (Quick Intuition)

#### VWAP = Bias & Value

- Institutional “fair price” for the session

- Used to decide LONG vs SHORT

- Best on 1m–5m charts

#### EMA-9 = Entry Timing

- Short-term momentum

- Best for pullbacks & break-and-go trades

Rule: VWAP decides direction, EMA-9 decides when.

### 2️⃣ Core Rule (Non-Negotiable)

| Condition | Action |

| --- | --- |

| Price above VWAP | Only look for LONGS |

| Price below VWAP | Only look for SHORTS |

| Price chopping through VWAP | No trade |

This rule alone removes 50%+ of bad trades.

### 3️⃣ Setup A – EMA-9 Pullback (Trend Continuation)

#### Long Trade

- Price above VWAP

- EMA-9 sloping up

- Price pulls back to EMA-9 (or slightly below)

- Bullish candle closes back above EMA-9

- Enter on candle close or break of high

Stop

- Below pullback low

- OR below VWAP (conservative)

Target

- Previous high

- Or 1.5R–2R

📌 This is the bread-and-butter setup for prop firms.

#### Short Trade (Inverse)

- Price below VWAP

- EMA-9 sloping down

- Pullback to EMA-9

- Bearish candle closes below EMA-9

- Enter short

### 4️⃣ Setup B – VWAP Reclaim + EMA-9 Hold (High Probability)

#### Bullish Reclaim

- Price was below VWAP

- Breaks and closes above VWAP

- EMA-9 crosses above VWAP

- Pullback holds EMA-9

- Enter long on continuation

💡 Best after NY open fake-outs.

### 5️⃣ Setup C – VWAP Rejection (Scalp Only)

#### Short Example

- Price approaches VWAP from below

- EMA-9 flattens

- Strong rejection candle at VWAP

- Enter short

📉 Smaller targets (1R)
🚫 Do not counter-trend trade during strong trends.

### 6️⃣ Timeframe Mapping (Very Important)

| Purpose | Timeframe |

| --- | --- |

| Bias | 5m |

| Entry | 1m or 2m |

| Confirmation | EMA-9 angle + candle close |

EMA-9 works best on 1m–2m charts
VWAP works best on session charts

### 7️⃣ Risk Rules (Prop-Firm Safe)

- Risk per trade: 0.25%–0.5%

- Max trades/day: 3

- Stop trading after 2 losses

- Avoid chop around VWAP

### 8️⃣ Common Mistakes (Avoid These)

❌ Taking EMA-9 signals against VWAP
❌ Trading flat EMA-9
❌ Entering before candle close
❌ Overtrading VWAP chop

### 9️⃣ Simple Checklist (Before You Click Buy/Sell)

✅ Above/below VWAP?
✅ EMA-9 sloping clearly?
✅ Clean pullback (not chop)?
✅ Defined stop?
✅ R:R ≥ 1.5?

If any ❌ → no trade

### 10️⃣ Want Enhancements?

I can add:

- VWAP bands (±1σ) for targets

- EMA-9 + EMA-21 combo

- Exact ES / NQ point-based rules

- TradingView step-by-step layout

Tell me market + timeframe and I’ll customize it precisely for your prop-firm rules.
