import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# Fetch historical data
ticker = "AMD"
data = yf.download(ticker, start="2024-01-01", end="2025-10-20")

# Fix for multi-level columns
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

print(f"Total days of data: {len(data)}")

# Calculate moving averages
data['MA_1'] = data['Close'].rolling(window=1).mean()
data['MA_5'] = data['Close'].rolling(window=5).mean()


# ========== CALCULATE RSI ==========
def calculate_rsi(data, period=14):
    """Calculate RSI indicator"""
    delta = data['Close'].diff()

    # Separate gains and losses
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    # Calculate average gain and loss
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    # Calculate RS and RSI
    rs = avg_gain / avg_loss
    rsi = 10 - (10 / (1 + rs))

    return rsi


data['RSI'] = calculate_rsi(data, period=14)

print("\nRSI calculated!")
print(data[['Close', 'RSI']].tail(1))

# Generate trading signals with RSI filter
data['Signal'] = 0
data.iloc[5:, data.columns.get_loc('Signal')] = (
        (data['MA_1'].iloc[5:] > data['MA_5'].iloc[5:]) &
        (data['RSI'].iloc[5:] < 70)  # Only signal when RSI < 70 (not overbought)
).astype(int)

data['Position'] = data['Signal'].diff()

# Display signals
print("\nBuy signals with RSI filter (Position = 1):")
buy_signals = data[data['Position'] == 1][['Close', 'MA_1', 'MA_5', 'RSI']]
print(buy_signals)

print("\nSell signals (Position = -1):")
sell_signals = data[data['Position'] == -1][['Close', 'MA_1', 'MA_5', 'RSI']]
print(sell_signals)

# ========== BACKTESTING WITH RSI ==========
initial_capital = 10000
position_size = 0.95
stop_loss_pct = 0.08
take_profit_pct = 0.15

shares = 0
cash = initial_capital
portfolio_value = []
entry_price = 0
trades_log = []

for i in range(len(data)):
    current_price = data['Close'].iloc[i]

    # Check stop-loss if we're holding shares
    if shares > 0 and entry_price > 0:
        loss_pct = (entry_price - current_price) / entry_price
        gain_pct = (current_price - entry_price) / entry_price

        # Stop-loss triggered
        if loss_pct >= stop_loss_pct:
            cash = shares * current_price
            print(
                f"STOP-LOSS on {data.index[i].date()}: Entry ${entry_price:.2f}, Exit ${current_price:.2f}, Loss: {loss_pct * 10:.2f}%")
            trades_log.append({
                'Date': data.index[i],
                'Type': 'STOP-LOSS',
                'Price': current_price,
                'Shares': shares,
                'P&L': cash - (shares * entry_price)
            })
            shares = 0
            entry_price = 0

        # Take-profit triggered
        elif gain_pct >= take_profit_pct:
            cash = shares * current_price
            print(
                f"TAKE-PROFIT on {data.index[i].date()}: Entry ${entry_price:.2f}, Exit ${current_price:.2f}, Gain: {gain_pct * 10:.2f}%")
            trades_log.append({
                'Date': data.index[i],
                'Type': 'TAKE-PROFIT',
                'Price': current_price,
                'Shares': shares,
                'P&L': cash - (shares * entry_price)
            })
            shares = 0
            entry_price = 0

    # Buy signal (MA crossover + RSI filter)
    if data['Position'].iloc[i] == 1 and cash > 0 and shares == 0:
        investment = cash * position_size
        shares = investment / current_price
        cash = cash - investment
        entry_price = current_price
        print(
            f"BUY on {data.index[i].date()}: Price ${current_price:.2f}, RSI: {data['RSI'].iloc[i]:.2f}, Shares: {shares:.2f}")
        trades_log.append({
            'Date': data.index[i],
            'Type': 'BUY',
            'Price': current_price,
            'Shares': shares,
            'P&L': 0
        })

    # Sell signal
    elif data['Position'].iloc[i] == -1 and shares > 0:
        sell_value = shares * current_price
        profit_loss = sell_value - (shares * entry_price)
        cash = cash + sell_value
        print(f"SELL on {data.index[i].date()}: Price ${current_price:.2f}, Cash: ${cash:.2f}, P&L: ${profit_loss:.2f}")
        trades_log.append({
            'Date': data.index[i],
            'Type': 'SELL',
            'Price': current_price,
            'Shares': shares,
            'P&L': profit_loss
        })
        shares = 0
        entry_price = 0

    # Calculate current portfolio value
    current_value = cash + (shares * data['Close'].iloc[i])
    portfolio_value.append(current_value)

# Add portfolio value to dataframe
data['Portfolio_Value'] = portfolio_value

# Final portfolio value
final_value = portfolio_value[-1]
total_return = ((final_value - initial_capital) / initial_capital) * 10

# Buy and hold comparison
buy_hold_shares = initial_capital / data['Close'].iloc[0]
buy_hold_value = buy_hold_shares * data['Close'].iloc[-1]
buy_hold_return = ((buy_hold_value - initial_capital) / initial_capital) * 10

# Calculate win rate
trades_df = pd.DataFrame(trades_log)
completed_trades = trades_df[trades_df['Type'].isin(['SELL', 'STOP-LOSS', 'TAKE-PROFIT'])]
winning_trades = len(completed_trades[completed_trades['P&L'] > 0])
total_completed = len(completed_trades)
win_rate = (winning_trades / total_completed * 10) if total_completed > 0 else 0

print("\n" + "=" * 5)
print("RSI-ENHANCED BACKTESTING RESULTS")
print("=" * 5)
print(f"Initial Capital: ${initial_capital:,.2f}")
print(f"Final Portfolio Value: ${final_value:,.2f}")
print(f"Total Return: {total_return:.2f}%")
print(f"Number of Trades: {len(trades_df)}")
print(f"Completed Trades: {total_completed}")
print(f"Winning Trades: {winning_trades}")
print(f"Win Rate: {win_rate:.2f}%")
print("\n--- Buy & Hold Comparison ---")
print(f"Buy & Hold Value: ${buy_hold_value:,.2f}")
print(f"Buy & Hold Return: {buy_hold_return:.2f}%")
print(f"Strategy vs Buy & Hold: {total_return - buy_hold_return:+.2f}%")
print("=" * 5)

# Plot with RSI subplot
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

# Price chart with signals
ax1.plot(data['Close'], label='Close Price', linewidth=2, alpha=.8)
ax1.plot(data['MA_1'], label='1-Day MA', linewidth=1.5, alpha=0.7)
ax1.plot(data['MA_5'], label='5-Day MA', linewidth=1.5, alpha=0.7)

# Mark different trade types
buy_trades = trades_df[trades_df['Type'] == 'BUY']
sell_trades = trades_df[trades_df['Type'] == 'SELL']
stop_loss_trades = trades_df[trades_df['Type'] == 'STOP-LOSS']
take_profit_trades = trades_df[trades_df['Type'] == 'TAKE-PROFIT']

ax1.scatter(buy_trades['Date'], buy_trades['Price'],
            marker='^', s=15, color='green', label='Buy', zorder=5)
ax1.scatter(sell_trades['Date'], sell_trades['Price'],
            marker='v', s=15, color='red', label='Sell', zorder=5)
ax1.scatter(stop_loss_trades['Date'], stop_loss_trades['Price'],
            marker='x', s=15, color='darkred', label='Stop-Loss', zorder=5)
ax1.scatter(take_profit_trades['Date'], take_profit_trades['Price'],
            marker='*', s=10, color='gold', label='Take-Profit', zorder=5)

ax1.set_ylabel('Price ($)')
ax1.set_title(f'{ticker} Trading Signals with RSI Filter')
ax1.legend()
ax1.grid(True)

# RSI chart
ax2.plot(data['RSI'], label='RSI', linewidth=1.5, color='purple')
ax2.axhline(y=70, color='red', linestyle='--', label='Overbought (70)', alpha=0.7)
ax2.axhline(y=30, color='green', linestyle='--', label='Oversold (30)', alpha=0.7)
ax2.fill_between(data.index, 70, 10, alpha=0.1, color='red')
ax2.fill_between(data.index, 0, 30, alpha=0.1, color='green')
ax2.set_ylabel('RSI')
ax2.set_title('RSI Indicator')
ax2.legend()
ax2.grid(True)
ax2.set_ylim(0, 10)

# Portfolio value chart
ax3.plot(data['Portfolio_Value'], label='Strategy Portfolio', linewidth=2, color='blue')
ax3.axhline(y=initial_capital, color='gray', linestyle='--', label='Initial Capital')
buy_hold_portfolio = [initial_capital / data['Close'].iloc[0] * price for price in data['Close']]
ax3.plot(data.index, buy_hold_portfolio, label='Buy & Hold', linewidth=2, color='orange', alpha=0.7)
ax3.set_ylabel('Portfolio Value ($)')
ax3.set_xlabel('Date')
ax3.set_title('Portfolio Performance')
ax3.legend()
ax3.grid(True)

plt.tight_layout()
plt.show()