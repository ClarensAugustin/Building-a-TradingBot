import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt

# fetch historical data for a stock ex: apple
ticker = "AAPL"
data = yf.download(ticker, start="2024-01-01", end="2025-10-20")

# display first few rows
print(data.head())

# fix for multi-level columns - flatten them ?
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)


print("Fixed columns", data.columns)
print(f"Total days of data: {len(data)}")

# calculate moving averages
data['MA_20'] = data['Close'].rolling(window=20).mean()  # short term, 20 days
data['MA_50'] = data['Close'].rolling(window=50).mean()  # long term, 50 days

# Generate trading signals
data['Signal'] = 0
data.iloc[50:, data.columns.get_loc('Signal')] = (data['MA_20'].iloc[50:] > data['MA_50'].iloc[50:]).astype(int)
# Detect crossovers (when signal changes)
data['Position'] = data['Signal'].diff()


# Display the signals
print("\nBuy signals (Position = 1):")
buy_signals = (data[data['Position'] == 1][['Close', 'MA_20', 'MA_50']])
print(buy_signals)

print("\nSell signals (Position = -1):")
sell_signals = (data[data['Position'] == -1][['Close', 'MA_20', 'MA_50']])
print(sell_signals)


# ========== BACKTESTING =========
initial_capital = 10000  # starting with 10000
position_size = .95      # use 95% of capital per trrade (keep 5 as buffer)
stop_loss_pct = .08      # 5% stop loss
take_profit_pct = .15    # 15% take profit

shares = 0
cash = initial_capital
portfolio_value = []
entry_price = 0
trades_log = []

for i in range (len(data)):
    current_price = data['Close'].iloc[i]

    # Check stop-loss if we're holding shares
    if shares > 0 and entry_price > 0:
        loss_pct = (entry_price - current_price) / entry_price
        gain_pct = (current_price - entry_price) / entry_price

        # Stop-loss triggered
        if loss_pct >= stop_loss_pct:
            cash = shares * current_price
            print(f"STOP-LOSS on {data.index[i].date()}: Entry ${entry_price:.2f}, Exit ${current_price:.2f}, Loss: {loss_pct*100:.2f}%")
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
            print(f"TAKE-PROFIT on {data.index[i].date()}: Entry ${entry_price:.2f}, Exit ${current_price:.2f}, Gain: {gain_pct*100:.2f}%"),
            trades_log.append({
                'Date': data.index[i],
                'Type': 'TAKE-PROFIT',
                'Price': current_price,
                'Shares': shares,
                'P&L': cash - (shares * entry_price)
            })
            shares = 0
            entry_price = 0

    if data['Position'].iloc[i] == 1 and cash > 0 and shares == 0:
        investment = cash * position_size
        shares = investment / current_price
        cash = cash - investment
        entry_price = current_price
        print(f"BUY on {data.index[i].date()}: Price ${current_price:.2f}, Shares: {shares:.2f}")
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
total_return = ((final_value - initial_capital) / initial_capital) * 100

# Buy and hold comparison
buy_hold_shares = initial_capital / data['Close'].iloc[0]
buy_hold_value = buy_hold_shares * data['Close'].iloc[-1]
buy_hold_return = ((buy_hold_value - initial_capital) / initial_capital) * 100

# Calculate win rate
trades_df = pd.DataFrame(trades_log)
completed_trades = trades_df[trades_df['Type'].isin(['SELL', 'STOP-LOSS', 'TAKE-PROFIT'])]
winning_trades = len(completed_trades[completed_trades['P&L'] > 0])
total_completed = len(completed_trades)
win_rate = (winning_trades / total_completed * 100) if total_completed > 0 else 0

print("\n" + "="*50)
print("BACKTESTING RESULTS")
print("="*50)
print(f"Initial Capital: ${initial_capital:,.2f}")
print(f"Final Portfolio Value: ${final_value:,.2f}")
print(f"Total Return: {total_return:.2f}")
print(f"Number of Trades: {len(data[data['Position'] != 0])}")
print(f"n--- Buy & Hold Comparison ---")
print(f"Buy & Hold return: {buy_hold_return: .2f}%")
print(f"Strategy vs Buy & Hold: {total_return - buy_hold_return:+.2f}%")

# Plot portfolio value over time
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex= True)

# Price chart with signals
# Plot with buy/sell markers
ax1.plot(data['Close'], label ='Close Price', linewidth = 2, alpha = .8)
ax1.plot(data['MA_20'], label ='20-Day MA', linewidth=1.5, alpha=0.7)
ax1.plot(data['MA_50'], label ='50-Day MA', linewidth=1.5, alpha=0.7)

# Mark buy signals
ax1.plot(data[data['Position'] == 1].index,
         data['Close'][data['Position'] == 1],
         '^', markersize=12, color='green', label='Buy Signal')

# Mark sell signals
ax1.plot(data[data['Position'] == -1].index,
         data['Close'][data['Position'] == -1],
         'v', markersize=12, color='red', label='Sell Signal')
ax1.set_ylabel('price ($)')
ax1.set_title(f'{ticker} Trading Signals')
ax1.legend()
ax1.grid(True)


# Portfolio value chart
ax2.plot(data['Portfolio_Value'], label ='Strategy Portfolio', linewidth =2, color='blue')
ax2.axhline(y=initial_capital, color='gray', linestyle='--', label='Initial Capital')
buy_hold_portfolio = [initial_capital / data['Close'].iloc[0] * price for price in data['Close']]
ax2.set_ylabel('Portfolio Value ($)')
ax2.set_xlabel('Date')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()
