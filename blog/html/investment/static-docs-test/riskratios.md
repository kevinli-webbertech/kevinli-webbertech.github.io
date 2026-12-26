# RiskRatios

_Source: RiskRatios.odt · extracted 2026-12-25 · images embedded in original: 5_

| Metric | SPYI | QQQI |

| --- | --- | --- |

| Sharpe Ratio | ~0.90 | ~0.71 |

| Sortino Ratio | ~1.36 | ~1.14 |

| Omega Ratio | ~1.23 | ~1.17 |

| Calmar Ratio | ~0.91 | ~0.74 |

| Martin Ratio | ~3.92 | ~2.93 |

Hg

Here’s a clear, practical explanation of each risk-adjusted return metric — what it measures, how it’s calculated (conceptually), and how to interpret it.

## 1️⃣ Sharpe Ratio

#### ✅ What it measures

Return per unit of total volatility (risk).

#### 📌 Formula (conceptually)

#### 🧠 What it means

- Uses total volatility (up + down moves).

- Penalizes upside volatility the same as downside.

#### 📊 Interpretation

- > 1.0 = good

- > 2.0 = very good

- Higher = better risk-adjusted performance.

#### ⚠️ Limitation

Treats upside and downside volatility equally — not ideal for income or asymmetric strategies.

## 2️⃣ Sortino Ratio

#### ✅ What it measures

Return per unit of downside risk only.

#### 📌 Formula (conceptually)

#### 🧠 What it means

- Only penalizes negative volatility.

- Better for income strategies and trend-following systems.

#### 📊 Interpretation

- Higher = better.

- Usually higher than Sharpe if upside volatility dominates.

#### ⚠️ Limitation

Still volatility-based; doesn’t consider drawdown depth or duration.

## 3️⃣ Omega Ratio

#### ✅ What it measures

Probability-weighted gains vs. losses relative to a threshold return.

#### 📌 Concept

#### 🧠 What it means

- Captures all moments of distribution, not just variance.

- Accounts for skewness and fat tails.

- More complete than Sharpe.

#### 📊 Interpretation

- > 1.0 = favorable (more gains than losses)

- Higher = better.

#### ⚠️ Limitation

Less intuitive and less commonly used.

## 4️⃣ Calmar Ratio

#### ✅ What it measures

Return relative to maximum drawdown.

#### 📌 Formula

#### 🧠

#### What it means

- Focuses on worst peak-to-trough loss.

- Very relevant for traders and leveraged strategies.

#### 📊 Interpretation

- > 1.0 = strong

- Higher = better recovery ability.

#### ⚠️ Limitation

Uses only the single worst drawdown, ignores volatility elsewhere.

## 5️⃣ Martin Ratio (Ulcer Performance Index)

#### ✅ What it measures

Return adjusted for drawdown pain (depth + duration).

#### 📌 Formula (conceptually)

Where:

- Ulcer Index measures both drawdown depth AND duration.

#### 🧠 What it means

- Penalizes prolonged underwater periods.

- More realistic measure of psychological pain.

#### 📊 Interpretation

- Higher = smoother recovery and less “stressful” equity curve.

#### ⚠️ Limitation

Less widely reported.

## 📊 Quick Comparison Table

| Ratio | Penalizes | Best For |

| --- | --- | --- |

| Sharpe | Total volatility | General portfolio comparison |

| Sortino | Downside volatility | Income & trend strategies |

| Omega | Distribution skew | Advanced risk analysis |

| Calmar | Max drawdown | Traders / leveraged funds |

| Martin | Drawdown depth + duration | Realistic pain measurement |

## 🔎 Simple Intuition

- Sharpe → “How smooth is the ride?”

- Sortino → “How bad are the down moves?”

- Omega → “Do gains outweigh losses?”

- Calmar → “How bad was the worst crash?”

- Martin → “How long and deep was the pain?”

If you'd like, I can also explain which one is best for high-income ETFs like SPYI/QQQI or for trading strategies (EMA, RSI, etc.) based on your use case.
