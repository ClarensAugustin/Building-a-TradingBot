import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# ========== FETCH 5-MINUTE DATA ==========
ticker = "NVDA"  # Can try QQQ, SPY, META, AMZN, TSLA

# Fetch last 30 days of 5-minute data (safer than 60)
print(f"Fetching 5-minute data for {ticker}...")
data = yf.download(ticker, period='30d', interval='5m')

# Fix for multi-level columns
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

print(f"Total 5-minute candles: {len(data)}")

if len(data) == 0:
    print("ERROR: No data retrieved. Try a different ticker or check internet connection.")
    exit()

# ========== CALCULATE INDICATORS ==========

# 10-day SMA on 5-minute chart
# Market hours: 6.5 hours/day = 390 minutes/day = 78 five-minute periods/day
# 10 days = 780 five-minute periods
# Since we only have 30 days, let's use 5-day SMA = 390 periods
data['SMA_5day'] = data['Close'].rolling(window=390).mean()


# MACD calculation
def calculate_macd(data, fast=8, slow=21, signal=10):
    """Calculate MACD for day trading (faster settings)"""
    exp1 = data['Close'].ewm(span=fast, adjust=False).mean()
    exp2 = data['Close'].ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    histogram = macd - signal_line
    return macd, signal_line, histogram


data['MACD'], data['MACD_Signal'], data['MACD_Hist'] = calculate_macd(data)

# ========== GENERATE SIGNALS ==========

# Buy Signal: Price above SMA AND MACD crosses above signal line
data['Price_Above_SMA'] = data['Close'] > data['SMA_5day']
data['MACD_Bullish'] = (data['MACD'] > data['MACD_Signal']) & (data['MACD'].shift(1) <= data['MACD_Signal'].shift(1))

# Sell Signal: Price below SMA AND MACD crosses below signal line
data['Price_Below_SMA'] = data['Close'] < data['SMA_5day']
data['MACD_Bearish'] = (data['MACD'] < data['MACD_Signal']) & (data['MACD'].shift(1) >= data['MACD_Signal'].shift(1))

# Combined signals (both conditions must be true)
data['Buy_Signal'] = data['Price_Above_SMA'] & data['MACD_Bullish']
data['Sell_Signal'] = data['Price_Below_SMA'] & data['MACD_Bearish']

print(f"\nBuy signals found: {data['Buy_Signal'].sum()}")
print(f"Sell signals found: {data['Sell_Signal'].sum()}")

# ========== BACKTESTING WITH SCALING OUT ==========

initial_capital = 10000
position_size_pct = 0.95  # Use 95% of capital

# Position tracking
in_position = False
shares_total = 0
shares_remaining = 0
entry_price = 0
cash = initial_capital

# Scaling out levels
scale_out_targets = [0.01, 0.02, 0.03]  # 1%, 2%, 3%
scale_out_pct = 0.25  # Sell 25% at each level
last_position_pct = 0.25  # Keep 25% to run

trades_log = []
portfolio_value = []

for i in range(len(data)):
    current_price = data['Close'].iloc[i]
    current_time = data.index[i]

    # If in position, check for profit targets and stop-loss
    if in_position and shares_remaining > 0:
        gain_pct = (current_price - entry_price) / entry_price

        # Check each scaling target
        for j, target in enumerate(scale_out_targets):
            if gain_pct >= target:
                # Check if we haven't already scaled out at this level
                scaled_key = f'scaled_{j}'
                if not trades_log[-1].get(scaled_key, False):
                    shares_to_sell = shares_total * scale_out_pct
                    if shares_to_sell <= shares_remaining:
                        cash += shares_to_sell * current_price
                        shares_remaining -= shares_to_sell
                        profit = shares_to_sell * (current_price - entry_price)

                        print(
                            f"SCALE-OUT {int(target * 100)}% on {current_time}: Sold {shares_to_sell:.2f} shares at ${current_price:.2f}, Profit: ${profit:.2f}")
                        trades_log[-1][scaled_key] = True
                        trades_log[-1][f'profit_{j}'] = profit

        # Stop-loss at entry price (for the remaining 25%)
        if current_price <= entry_price and shares_remaining > 0:
            cash += shares_remaining * current_price
            loss = shares_remaining * (current_price - entry_price)
            print(
                f"STOP-LOSS on {current_time}: Sold {shares_remaining:.2f} shares at ${current_price:.2f}, P&L: ${loss:.2f}")
            trades_log[-1]['exit_type'] = 'STOP-LOSS'
            trades_log[-1]['exit_price'] = current_price
            trades_log[-1]['final_pnl'] = loss
            shares_remaining = 0
            in_position = False

        # Exit on sell signal
        if data['Sell_Signal'].iloc[i] and shares_remaining > 0:
            cash += shares_remaining * current_price
            profit = shares_remaining * (current_price - entry_price)
            print(
                f"SELL SIGNAL on {current_time}: Sold {shares_remaining:.2f} shares at ${current_price:.2f}, P&L: ${profit:.2f}")
            trades_log[-1]['exit_type'] = 'SELL-SIGNAL'
            trades_log[-1]['exit_price'] = current_price
            trades_log[-1]['final_pnl'] = profit
            shares_remaining = 0
            in_position = False

    # Check for new buy signal
    if data['Buy_Signal'].iloc[i] and not in_position and cash > 0:
        investment = cash * position_size_pct
        shares_total = investment / current_price
        shares_remaining = shares_total
        entry_price = current_price
        cash -= investment
        in_position = True

        print(f"\nBUY on {current_time}: Price ${current_price:.2f}, Shares: {shares_total:.2f}")
        trades_log.append({
            'entry_time': current_time,
            'entry_price': entry_price,
            'shares': shares_total,
            'scaled_0': False,
            'scaled_1': False,
            'scaled_2': False
        })

    # Calculate portfolio value
    current_value = cash + (shares_remaining * current_price)
    portfolio_value.append(current_value)

# Add portfolio value to dataframe
data['Portfolio_Value'] = portfolio_value

# Final portfolio value
final_value = portfolio_value[-1] if len(portfolio_value) > 0 else initial_capital
total_return = ((final_value - initial_capital) / initial_capital) * 100

# Buy and hold comparison
buy_hold_shares = initial_capital / data['Close'].iloc[0]
buy_hold_value = buy_hold_shares * data['Close'].iloc[-1]
buy_hold_return = ((buy_hold_value - initial_capital) / initial_capital) * 100

# Calculate statistics
trades_df = pd.DataFrame(trades_log)
total_trades = len(trades_df)
completed_trades = trades_df[trades_df.get('exit_type').notna()] if 'exit_type' in trades_df.columns else pd.DataFrame()

print("\n" + "=" * 60)
print("DAY TRADING BOT RESULTS (30 Days)")
print("=" * 60)
print(f"Initial Capital: ${initial_capital:,.2f}")
print(f"Final Portfolio Value: ${final_value:,.2f}")
print(f"Total Return: {total_return:.2f}%")
print(f"Total Trades Entered: {total_trades}")
print(f"Completed Trades: {len(completed_trades)}")
print("\n--- Buy & Hold Comparison ---")
print(f"Buy & Hold Value: ${buy_hold_value:,.2f}")
print(f"Buy & Hold Return: {buy_hold_return:.2f}%")
print(f"Strategy vs Buy & Hold: {total_return - buy_hold_return:+.2f}%")
print("=" * 60)

# ========== PLOTTING ==========

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12), sharex=True)

# Price chart with SMA
ax1.plot(data.index, data['Close'], label='Price', linewidth=1, alpha=0.8)
ax1.plot(data.index, data['SMA_5day'], label='5-Day SMA', linewidth=1.5, color='orange', alpha=0.7)

# Mark buy and sell signals
buy_points = data[data['Buy_Signal']]
sell_points = data[data['Sell_Signal']]

ax1.scatter(buy_points.index, buy_points['Close'],
            marker='^', s=100, color='green', label='Buy Signal', zorder=5)
ax1.scatter(sell_points.index, sell_points['Close'],
            marker='v', s=100, color='red', label='Sell Signal', zorder=5)

ax1.set_ylabel('Price ($)')
ax1.set_title(f'{ticker} - 5-Minute Chart with 5-Day SMA')
ax1.legend()
ax1.grid(True, alpha=0.3)

# MACD chart
ax2.plot(data.index, data['MACD'], label='MACD', linewidth=1.5, color='blue')
ax2.plot(data.index, data['MACD_Signal'], label='Signal Line', linewidth=1.5, color='red')
ax2.bar(data.index, data['MACD_Hist'], label='Histogram', alpha=0.3, color='gray')
ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
ax2.set_ylabel('MACD')
ax2.set_title('MACD (8, 21, 5) - Day Trading Settings')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Portfolio value
ax3.plot(data.index, data['Portfolio_Value'], label='Strategy Portfolio', linewidth=2, color='blue')
ax3.axhline(y=initial_capital, color='gray', linestyle='--', label='Initial Capital', linewidth=1)
buy_hold_portfolio = [(initial_capital / data['Close'].iloc[0]) * price for price in data['Close']]
ax3.plot(data.index, buy_hold_portfolio, label='Buy & Hold', linewidth=2, color='orange', alpha=0.7)
ax3.set_ylabel('Portfolio Value ($)')
ax3.set_xlabel('Date/Time')
ax3.set_title('Portfolio Performance')
ax3.legend()
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()