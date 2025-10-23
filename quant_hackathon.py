import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")
np.random.seed(42)

class Strategy:
    def _init_(self):
        self.name = "<teamname> - <strategyname>"
        self.description = "One-liner of your approach."
        self.model = None
        self.scaler = None
        self.feature_cols = None
        self._class_index_map = None  # {label: idx in predict_proba row}

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Creates technical analysis features from scratch."""
        df = df.copy()
        df['atr'] = (df['high'] - df['low']).rolling(14).mean()

        bb_sma = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_width'] = ((bb_sma + 2 * bb_std) - (bb_sma - 2 * bb_std)) / (bb_sma + 1e-12)

        delta = df['close'].diff()
        up, down = delta.clip(lower=0), -delta.clip(upper=0)
        rs = up.rolling(14).mean() / (down.rolling(14).mean() + 1e-12)
        df['rsi'] = 100 - (100 / (1 + rs))

        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()

        df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        df['hour'] = df['timestamp'].dt.hour
        return df.dropna()

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
      """Trains the XGBoost model with stronger regularization (no early stopping)."""
      self.feature_cols = X_train.columns.tolist()
      self.scaler = StandardScaler().fit(X_train)
      Xs = self.scaler.transform(X_train)

      # --------- Regularized XGBoost (no early stopping) ----------
      self.model = XGBClassifier(
          objective="multi:softprob",
          num_class=3,
          n_estimators=10000,            # more trees
          learning_rate=0.03,          # smaller shrinkage
          max_depth=3,                 # shallower trees (regularization)
          min_child_weight=6,          # require stronger evidence to split
          gamma=1.0,                   # split penalty
          reg_alpha=1.0,               # L1
          reg_lambda=2.0,              # L2
          subsample=0.6,               # row subsampling
          colsample_bytree=0.6,        # feature subsampling per tree
          colsample_bylevel=0.8,       # per level
          colsample_bynode=0.8,        # per split
          max_delta_step=1,            # stabilizes updates for classification
          tree_method="hist",          # faster/more stable on large data
          random_state=42,
          use_label_encoder=False,
          eval_metric="mlogloss"
      )
      self.model.fit(Xs, y_train)

      # Map class labels to positions in predict_proba output (robust to any ordering)
      # Expecting labels {0: HOLD, 1: BUY, 2: SELL}
      class_order = list(self.model.classes_)
      self._class_index_map = {label: class_order.index(label) for label in class_order}
      print("Model training complete with regularization.")

    def predict(self, test_df: pd.DataFrame) -> pd.Series:
        """Generates trading signals on the 30% unseen test data."""
        Xs = self.scaler.transform(test_df)
        probs = self.model.predict_proba(Xs)

        # Robust indexing by true class labels
        idx_hold = self._class_index_map.get(0, 0)
        idx_buy  = self._class_index_map.get(1, 1)
        idx_sell = self._class_index_map.get(2, 2)

        signals, in_pos = [], False
        entry_threshold_buy, entry_threshold_sell = 0.40, 0.40

        for row in probs:
            p_hold, p_buy, p_sell = row[idx_hold], row[idx_buy], row[idx_sell]
            if not in_pos:
                if p_buy > entry_threshold_buy:
                    signals.append("BUY"); in_pos = True
                else:
                    signals.append("HOLD")
            else:
                if p_sell > entry_threshold_sell:
                    signals.append("SELL"); in_pos = False
                else:
                    signals.append("HOLD")

        return pd.Series(signals, index=test_df.index)


def backtest(test_df, signals, fee=0.001, starting_cash=10_000_000, risk_fraction=0.1):
    """
    Applies signals to trade at the same-bar close.
    Records both gross and net (fee-adjusted) returns per round-trip.
    """
    cash, pos, entry = starting_cash, 0.0, None
    equity_list, trades = [], []
    test_df = test_df.copy()
    test_df['signal'] = signals

    for i in range(len(test_df)):
        row = test_df.iloc[i]
        price, sig = row["close"], row["signal"]

        # BUY: open a new position if flat
        if sig == "BUY" and pos == 0:
            invest_cash = cash * risk_fraction
            pos = invest_cash * (1 - fee) / price   # buy with fee
            cash -= invest_cash
            entry = price

        # Manage open position: exit on SELL or TP/SL at close
        elif pos > 0:
            exit_now = (sig == "SELL") or (price >= entry * 1.05) or (price <= entry * 0.98)
            if exit_now:
                gross_exit = pos * price
                cash_out = gross_exit * (1 - fee)     # sell with fee
                cash += cash_out

                # gross return (no fees), net return (fees both sides)
                ret_gross = (price / entry) - 1
                ret_net = (price*(1 - fee) / (entry*(1 + fee))) - 1

                trades.append({
                    "entry": entry,
                    "exit": price,
                    "return_gross": ret_gross,
                    "return_net": ret_net
                })
                pos, entry = 0.0, None

        equity_list.append(cash + pos * price)
        
    return pd.Series(equity_list, index=test_df.index), trades


def performance_metrics(equity, trades):
    """
    Uses minute-return Sharpe (annualized), cum return, max DD, and proper win-rate.
    Win-rate uses NET returns after fees.
    """
    rets = equity.pct_change().fillna(0)
    sharpe = (rets.mean() / rets.std()) * np.sqrt(365*24*60) if rets.std() > 0 else 0.0
    cumret = equity.iloc[-1] / equity.iloc[0] - 1
    mdd = (equity / equity.cummax() - 1).min()

    n_trades = len(trades)
    winners = sum(t["return_net"] > 0 for t in trades)
    win_rate = (winners / n_trades) if n_trades > 0 else 0.0

    return {
        "Sharpe": sharpe,
        "Cum. Return": cumret,
        "Max Drawdown": mdd,
        "Trades": n_trades,
        "Win Rate": win_rate
    }


def visualize(test_df, signals, equity, title=""):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 9), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    ax1.plot(test_df.index, test_df['close'], label='Close Price', color='dodgerblue', alpha=0.9)
    
    buys = test_df.loc[signals[signals == "BUY"].index]
    sells = test_df.loc[signals[signals == "SELL"].index]
    
    if not buys.empty: ax1.scatter(buys.index, buys['close'], marker='^', color='lime', s=80, label='BUY', zorder=5)
    if not sells.empty: ax1.scatter(sells.index, sells['close'], marker='v', color='red', s=80, label='SELL', zorder=5)
    
    ax1.legend(); ax1.set_ylabel("Price"); ax1.set_title(title, fontsize=16); ax1.grid(alpha=0.3)
    ax2.plot(equity.index, equity, label='Equity Curve', color='darkorange')
    ax2.set_ylabel("Portfolio Value"); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout(); plt.show()

def replace_nan_with_median(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replaces NaN values in each numerical column with the median of that column.

    Args:
        df (pd.DataFrame): The input DataFrame.
    
    Returns:
        pd.DataFrame: A new DataFrame with NaN values replaced.
    """
    print("\n--- Replacing NaN values with Median ---")
    df_copy = df.copy()
    for col in df_copy.columns:
        print(f"Checking column: '{col}'...")
        if pd.api.types.is_numeric_dtype(df_copy[col]) and df_copy[col].isnull().any():
            median_val = df_copy[col].median()
            df_copy[col].fillna(median_val, inplace=True)
            print(f"Replaced NaN values in '{col}' with median ({median_val:.2f}).")
        else:
            print(f"No NaN values or not a numerical column found in '{col}'. Skipping.")
    return df_copy




if _name_ == "_main_":
    # Expect a dataframe 'df' in memory with columns:
    # timestamp, open, high, low, close, volume
    df = pd.read_csv('/content/drive/MyDrive/train.csv')
    df = replace_nan_with_median(df)
    df_raw = df.copy()
    df_raw['timestamp'] = pd.to_datetime(df_raw['timestamp'], utc=True)
    df_raw = df_raw.sort_values('timestamp').dropna().reset_index(drop=True)

    # 1) Label data
    df_labeled = label_data_hybrid(df_raw, window=20, tolerance=0.002)

    # 2) Features
    strat_for_features = Strategy()
    df_features = strat_for_features._add_features(df_labeled)

    # 3) X/y
    y = df_features['label']
    X = df_features.drop(columns=["timestamp", "open", "high", "low", "close", "volume", "label"])

    # 4) Split 70/30
    split_index = int(len(X) * 0.70)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    
    print(f"Dataset split: {len(X_train)} training rows, {len(X_test)} testing rows.")
    print("--- Running Backtest with Regularized XGBoost ---")

    # 5) Train
    strat = Strategy()
    strat.fit(X_train, y_train)

    # 6) Predict
    signals = strat.predict(X_test)

    # 7) Backtest on aligned OHLCV slice
    original_test_df = df_raw.loc[X_test.index].copy()
    original_test_df = original_test_df.sort_index().reset_index(drop=True)
    original_test_df = original_test_df.set_index('timestamp')
    original_test_df['signal'] = signals.values

    equity, trades = backtest(original_test_df, original_test_df['signal'], fee=0.001, starting_cash=10_000_000, risk_fraction=0.1)
    metrics = performance_metrics(equity, trades)

    print("\n" + "="*45)
    print("=== Final Performance on Unseen Test Data ===")
    print("="*45)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k:<15}: {v:.4f}")
        else:
            print(f"{k:<15}: {v}")

    visualize(original_test_df, original_test_df['signal'], equity, title="Final Strategy Performance (Regularized)")