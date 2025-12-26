import datetime as dt
import yfinance as yf
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from pypfopt import EfficientFrontier, risk_models, expected_returns

# Parameters
START_DATE = "2015-01-01"
END_DATE = dt.datetime.now().strftime("%Y-%m-%d")
TICKERS = ["^GDAXI", "^MDAXI", "^SDAXI", "SAP.DE", "SIE.DE", "ALV.DE"]

def load_data(tickers, start="2015-01-01"):
    data = yf.download(tickers, start=start, auto_adjust=True)["Close"]
    data = data.dropna()
    returns = data.pct_change().dropna()
    return data, returns

# Feature Engineering for ML
def build_features(returns, window=5):
    df = pd.DataFrame()
    df["return"] = returns
    df["lag1"] = returns.shift(1)
    df["lag5"] = returns.shift(5)
    df["vol"] = returns.rolling(window).std()
    df["momentum"] = returns.rolling(window).mean()
    return df.dropna()

# ML Model Return Prediction
def train_ml_model(features, target):
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    model = RandomForestRegressor(n_estimators=200)
    model.fit(X[:-1], target[:-1])
    predicted_return = model.predict(X[-1].reshape(1, -1))[0]
    return predicted_return

# Portfolio Optimisation
def optimise_portfolio(prices: pd.DataFrame, predicted_returns: pd.Series) -> tuple[dict, tuple]:
    mu = expected_returns.mean_historical_return(prices)
    mu = mu.copy()
    for ticker in predicted_returns.index:
        if ticker in mu.index:
            # Portfolio weight:(60%/40%)
            mu.loc[ticker] = 0.6 * mu.loc[ticker] + 0.4 * (predicted_returns[ticker] * 252)
    S = risk_models.sample_cov(prices)
    ef = EfficientFrontier(mu, S)
    try:
        weights = ef.max_sharpe(risk_free_rate=0.0)
    except ValueError:
        weights = ef.min_volatility()
    cleaned = ef.clean_weights()
    return cleaned, ef.portfolio_performance(verbose=False, risk_free_rate=0.0)

# Run Pipeline
def run_pipeline():
    tickers = ["^GDAXI", "^MDAXI", "^SDAXI", "SAP.DE", "SIE.DE", "ALV.DE"]
    data, returns_all = load_data(tickers)
    predicted = {}
    for ticker in tickers:
        ret = returns_all[ticker]
        features = build_features(ret)
        pred = train_ml_model(features.iloc[:, 1:], features["return"])
        predicted[ticker] = pred
    weights, perf = optimise_portfolio(data, pd.Series(predicted))
    print("\nOptimal Portfolio Weights:")
    print(weights)
    print("\nExpected Performance:", perf)

# Risk Parameters Calculation
def calculate_risk_parameters(data: pd.DataFrame, weights: dict) -> dict:
    mu = expected_returns.mean_historical_return(data)
    S = risk_models.sample_cov(data)
    ef = EfficientFrontier(mu, S)
    ef.set_weights(weights)
    ret, vol, sharpe = ef.portfolio_performance(risk_free_rate=0.0)
    return {
        "Expected Return": ret,
        "Volatility": vol,
        "Sharpe Ratio": sharpe
    }

# Capital Allocation Line Plotting
def plot_cal(data: pd.DataFrame, weights: dict):
    mu = expected_returns.mean_historical_return(data)
    S = risk_models.sample_cov(data)
    ef = EfficientFrontier(mu, S)
    ef.set_weights(weights)
    ret, vol, _ = ef.portfolio_performance(risk_free_rate=0.0)
    rf_rate = 0.01
    sharpe_ratio = (ret - rf_rate) / vol
    cal_x = np.linspace(0, vol * 1.5, 100)
    cal_y = rf_rate + sharpe_ratio * cal_x

    plt.figure(figsize=(10, 6))
    plt.plot(cal_x, cal_y, label="Capital Allocation Line", color="blue")
    plt.scatter(vol, ret, color="red", label="Optimal Portfolio")
    plt.title("Capital Allocation Line")
    plt.xlabel("Volatility")
    plt.ylabel("Expected Return")
    plt.legend()
    plt.grid()
    plt.show()

# Efficient Frontier Plotting
def plot_efficient_frontier(data: pd.DataFrame):
    mu = expected_returns.mean_historical_return(data)
    S = risk_models.sample_cov(data)
    frontier_returns = []
    frontier_volatilities = []
    
    # Calculate points along the efficient frontier
    target_returns = np.linspace(mu.min(), mu.max(), 50)
    for target in target_returns:
        try:
            ef = EfficientFrontier(mu, S)
            ef.efficient_return(target)
            ret, vol, _ = ef.portfolio_performance()
            frontier_returns.append(ret)
            frontier_volatilities.append(vol)
        except:
            continue
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(frontier_volatilities, frontier_returns, 'b-', linewidth=2, label='Efficient Frontier')
    
    # Individual assets
    asset_vols = np.sqrt(np.diag(S))
    ax.scatter(asset_vols, mu, marker='o', s=100, c='red', label='Individual Assets')
    for i, ticker in enumerate(mu.index):
        ax.annotate(ticker, (asset_vols[i], mu.iloc[i]), fontsize=8)
    
    # Optimal portfolio
    ef_opt = EfficientFrontier(mu, S)
    ef_opt.max_sharpe()
    opt_ret, opt_vol, _ = ef_opt.portfolio_performance()
    ax.scatter(opt_vol, opt_ret, marker='*', s=200, c='green', label='Max Sharpe')
    
    plt.title("Efficient Frontier")
    plt.xlabel("Volatility")
    plt.ylabel("Expected Return")
    plt.legend()
    plt.grid()
    plt.show()

# Markowitz Portfolio Simulation
def Markowitz_portfolio(data: pd.DataFrame) -> dict:
    mu = expected_returns.mean_historical_return(data)
    S = risk_models.sample_cov(data)
    ef = EfficientFrontier(mu, S)
    weights = ef.max_sharpe()
    cleaned_weights = ef.clean_weights()
    return cleaned_weights

# Monte Carlo Simulation
def monte_carlo_simulation(data: pd.DataFrame, num_simulations: int = 10000):
    mu = expected_returns.mean_historical_return(data)
    S = risk_models.sample_cov(data)
    cov_matrix = data.pct_change().dropna().cov() * 252 
    num_assets = len(mu)
    results = np.zeros((4, num_simulations))  
    all_weights = np.zeros((num_simulations, num_assets))
    np.random.seed(42)
    print(f"\nRunning Monte Carlo Simulation with {num_simulations} portfolios...")
    
    for i in range(num_simulations):
        weights = np.random.random(num_assets)
        weights = weights / np.sum(weights) 
        all_weights[i, :] = weights
        portfolio_return = np.dot(weights, mu)
        portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(S, weights)))
        results[0, i] = portfolio_return
        results[1, i] = portfolio_volatility
        results[2, i] = portfolio_return / portfolio_volatility  
    
    # Optimal portfolios identification
    max_sharpe_idx = np.argmax(results[2])
    min_vol_idx = np.argmin(results[1])
    max_sharpe_return = results[0, max_sharpe_idx]
    max_sharpe_vol = results[1, max_sharpe_idx]
    max_sharpe_weights = all_weights[max_sharpe_idx]
    min_vol_return = results[0, min_vol_idx]
    min_vol_vol = results[1, min_vol_idx]
    min_vol_weights = all_weights[min_vol_idx]
    
    # Print results
    print("\n" + "="*60)
    print("Monte Carlo Simulation Results")
    print("="*60)
    
    print(f"\n Maximum Sharpe Ratio Portfolio:")
    print(f"   Expected Return: {max_sharpe_return:.2%}")
    print(f"   Volatility: {max_sharpe_vol:.2%}")
    print(f"   Sharpe Ratio: {results[2, max_sharpe_idx]:.4f}")
    print(f"   Weights:")
    for ticker, weight in zip(mu.index, max_sharpe_weights):
        if weight > 0.01:
            print(f"      {ticker}: {weight:.2%}")
    
    print(f"\n Minimum Volatility Portfolio:")
    print(f"   Expected Return: {min_vol_return:.2%}")
    print(f"   Volatility: {min_vol_vol:.2%}")
    print(f"   Sharpe Ratio: {results[2, min_vol_idx]:.4f}")
    print(f"   Weights:")
    for ticker, weight in zip(mu.index, min_vol_weights):
        if weight > 0.01:
            print(f"      {ticker}: {weight:.2%}")
    
    # Plotting results
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    scatter = axes[0].scatter(
        results[1, :], results[0, :],
        c=results[2, :], cmap='viridis',
        marker='o', s=10, alpha=0.5
    )
    axes[0].scatter(max_sharpe_vol, max_sharpe_return, marker='*', s=500, c='red', label='Max Sharpe')
    axes[0].scatter(min_vol_vol, min_vol_return, marker='*', s=500, c='blue', label='Min Volatility')
    
    # Individual assets
    asset_returns = mu.values
    asset_vols = np.sqrt(np.diag(S))
    axes[0].scatter(asset_vols, asset_returns, marker='D', s=100, c='black', label='Individual Assets')
    for i, ticker in enumerate(mu.index):
        axes[0].annotate(ticker, (asset_vols[i], asset_returns[i]), fontsize=9, fontweight='bold')
    axes[0].set_title('Monte Carlo Simulation - Efficient Frontier', fontsize=14)
    axes[0].set_xlabel('Volatility (Annualized)', fontsize=12)
    axes[0].set_ylabel('Expected Return (Annualized)', fontsize=12)
    axes[0].legend(loc='upper left')
    plt.colorbar(scatter, ax=axes[0], label='Sharpe Ratio')
    axes[0].grid(True, alpha=0.3)
    
    # Portfolio weights distribution for top portfolios
    top_sharpe_indices = np.argsort(results[2, :])[-100:]  
    avg_weights = np.mean(all_weights[top_sharpe_indices], axis=0)
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_assets))
    bars = axes[1].bar(mu.index, avg_weights, color=colors)
    axes[1].set_title('Average Weights of Top 100 Portfolios (by Sharpe)', fontsize=14)
    axes[1].set_xlabel('Assets', fontsize=12)
    axes[1].set_ylabel('Weight', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    for bar, weight in zip(bars, avg_weights):
        if weight > 0.01:
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                        f'{weight:.1%}', ha='center', va='bottom', fontsize=10)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.show()
    
    # Return results
    return {
        'max_sharpe': {
            'return': max_sharpe_return,
            'volatility': max_sharpe_vol,
            'sharpe': results[2, max_sharpe_idx],
            'weights': dict(zip(mu.index, max_sharpe_weights))
        },
        'min_volatility': {
            'return': min_vol_return,
            'volatility': min_vol_vol,
            'sharpe': results[2, min_vol_idx],
            'weights': dict(zip(mu.index, min_vol_weights))
        },
        'all_results': results,
        'all_weights': all_weights
    }

# Main execution
if __name__ == "__main__":
    tickers = ["^GDAXI", "^MDAXI", "^SDAXI", "SAP.DE", "SIE.DE", "ALV.DE"]
    data, returns_all = load_data(tickers)
    run_pipeline()

    weights = Markowitz_portfolio(data)
    print("\nMarkowitz Portfolio Weights:")
    print(weights)
  
    risk_params = calculate_risk_parameters(data, weights)
    print("\nRisk Parameters:")
    for k, v in risk_params.items():
        print(f"{k}: {v:.4f}")
    
    plot_cal(data, weights)
    plot_efficient_frontier(data)

    mc_results = monte_carlo_simulation(data, num_simulations=10000)
    