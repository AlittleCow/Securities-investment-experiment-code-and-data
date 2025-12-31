import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
import statsmodels.api as sm

# Set Chinese font
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# Stock Lists (from user input)
in_full_list = [
    "601288", "601398", "600919", "601319", "600489", "601899", "603993", 
    "601225", "601857", "600547", "600795", "600025", "000999", "002422", 
    "605499", "002028", "600160", "000807", "601168"
]

out_training_list = [
    "600795", "601225", "600028", "601808", "601668", 
    "601838", "600919", "601988", "601319", "601628", 
    "002422", "000963", "600050", 
    "601006", "601111", 
    "002180", "601800", "002028", 
    "300498", "600048"
]

def load_data(stock_pool_path, index_panel_path, start_date, end_date):
    """Load and filter stock and index data."""
    df_stock = pd.read_csv(stock_pool_path, dtype={'Stkcd': str})
    df_index = pd.read_csv(index_panel_path)
    
    df_stock['Trddt'] = pd.to_datetime(df_stock['Trddt'])
    df_index['Date'] = pd.to_datetime(df_index['Date'])
    
    mask_stock = (df_stock['Trddt'] >= pd.to_datetime(start_date)) & (df_stock['Trddt'] <= pd.to_datetime(end_date))
    mask_index = (df_index['Date'] >= pd.to_datetime(start_date)) & (df_index['Date'] <= pd.to_datetime(end_date))
    
    return df_stock.loc[mask_stock], df_index.loc[mask_index]

def optimize_weights(returns, max_weight=0.10):
    """
    Markowitz Optimization: Maximize Sharpe Ratio (Minimize -Sharpe)
    Constraints: 
    1. Sum of weights = 1
    2. 0 <= weight <= max_weight for each stock
    """
    n_assets = returns.shape[1]
    
    mean_returns = returns.mean()
    cov_matrix = returns.cov()
    
    # Risk-free rate (approx daily) - can be passed or assumed 0 for simplification in weight opt
    # Or better, use excess returns if provided. Here we use raw returns and assume rf=0 for weight finding or small constant
    rf = 0.0
    
    def negative_sharpe(weights):
        portfolio_return = np.sum(mean_returns * weights) * 252
        portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
        return -(portfolio_return - rf) / portfolio_std
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0.0, max_weight) for _ in range(n_assets))
    
    init_guess = n_assets * [1.0 / n_assets]
    
    result = minimize(negative_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    
    return result.x

def plot_heatmap(returns, weights, stock_codes, title, output_path):
    """Plot correlation heatmap for stocks with non-zero weights."""
    # Filter non-zero weights (> 0.001)
    mask = weights > 0.001
    active_stocks = [code for code, m in zip(stock_codes, mask) if m]
    
    if not active_stocks:
        print(f"No active stocks for {title}")
        return
        
    active_returns = returns[active_stocks]
    corr = active_returns.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', square=True)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved heatmap to {output_path}")

def plot_cml(portfolio_ret, portfolio_std, index_data, title, output_path, rf_daily=None):
    """
    Plot Portfolio Point vs CML (using Index as Market Proxy).
    """
    # Calculate Market Specs (SH and SZ)
    # SH: Ret_SH, SZ: Ret_SZ (Need to check column names in index_panel)
    # index_panel has: Ret_SH (上证), Ret_SZ (中证 - CSI500? No, usually SZ Component. Wait user said 399001 is SZ Component, but logic said CSI500 is used as substitute.
    # User said: "Ret_SH(上证指数收益率)，Ret_SZ(中证指数收益率)" in previous prompt. Let's stick to that.
    
    # Annualize
    ann_factor = 252
    
    # Portfolio
    port_ann_ret = portfolio_ret * ann_factor
    port_ann_std = portfolio_std * np.sqrt(ann_factor)
    
    # Risk Free
    if rf_daily is None:
        rf_daily = index_data['r_f'].mean()
    rf_ann = rf_daily * ann_factor
    
    plt.figure(figsize=(10, 6))
    
    # Plot Portfolio
    plt.scatter(port_ann_std, port_ann_ret, c='red', s=100, marker='*', label='Optimized Portfolio')
    
    indices = [('Ret_SH', 'SH Index'), ('Ret_SZ', 'CSI Index')] # Adjust labels as needed
    colors = ['blue', 'green']
    
    x = np.linspace(0, max(port_ann_std * 1.5, 0.4), 100)
    
    for (col, label), color in zip(indices, colors):
        if col in index_data.columns:
            mkt_ret = index_data[col].mean() * ann_factor
            mkt_std = index_data[col].std() * np.sqrt(ann_factor)
            
            # CML Equation: E(Rp) = Rf + (E(Rm)-Rf)/Std(m) * Std(p)
            slope = (mkt_ret - rf_ann) / mkt_std
            y = rf_ann + slope * x
            
            plt.plot(x, y, color=color, linestyle='--', label=f'CML ({label})')
            plt.scatter(mkt_std, mkt_ret, c=color, s=50, marker='o', label=f'{label} Market Portfolio')
    
    plt.xlabel('Annualized Volatility (Std Dev)')
    plt.ylabel('Annualized Return')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved CML plot to {output_path}")

def run_capm_regression(portfolio_returns, index_data, name, output_path):
    """
    Run CAPM Regression: Rp - Rf = alpha + beta * (Rm - Rf)
    Test if alpha is significantly different from 0.
    """
    # Align Data
    # portfolio_returns is a Series or array, index_data is DataFrame
    # Need to ensure dates match.
    # index_data should already be filtered to match the test period in run_analysis
    
    # If portfolio_returns is numpy array, we need to create a DataFrame or assume alignment
    # In run_analysis, we align index_data to df_pivot_test (which generates portfolio_returns)
    # So they should be aligned in length and order.
    
    # Prepare Variables
    y = portfolio_returns - index_data['r_f'].values
    X = index_data['Mkt_RF'].values # Market Excess Return
    X_const = sm.add_constant(X)
    
    model = sm.OLS(y, X_const).fit()
    
    # Extract Results
    alpha = model.params[0]
    beta = model.params[1]
    p_alpha = model.pvalues[0]
    p_beta = model.pvalues[1]
    t_alpha = model.tvalues[0]
    
    # Format Output
    output = f"--- CAPM Regression Results: {name} ---\n"
    output += model.summary().as_text() + "\n\n"
    output += "Hypothesis Test: Alpha = 0\n"
    output += f"Alpha: {alpha:.6f}\n"
    output += f"t-statistic: {t_alpha:.6f}\n"
    output += f"p-value: {p_alpha:.6f}\n"
    output += f"Result: {'Significant (Reject H0: Alpha=0)' if p_alpha < 0.05 else 'Not Significant (Accept H0: Alpha=0)'}\n"
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(output)
    print(f"Saved CAPM results to {output_path}")

def run_analysis(stock_list, name, start_date, end_date, test_start, test_end, results_dir, data_dir):
    print(f"\n--- Processing {name} ---")
    
    stock_pool_path = os.path.join(data_dir, 'stock_pool.csv')
    index_panel_path = os.path.join(data_dir, 'index_panel.csv')
    
    # 1. Optimization Period (Training)
    print(f"Optimization Period: {start_date} to {end_date}")
    df_stock, df_index = load_data(stock_pool_path, index_panel_path, start_date, end_date)
    
    # Pivot returns
    df_pivot = df_stock[df_stock['Stkcd'].isin(stock_list)].pivot(index='Trddt', columns='Stkcd', values='Dretwd')
    # Fill missing? Drop?
    df_pivot = df_pivot.dropna()
    
    if df_pivot.empty:
        print("Error: No data for optimization.")
        return

    # Optimize Weights
    weights = optimize_weights(df_pivot, max_weight=0.10)
    
    # Save Weights
    weight_df = pd.DataFrame({'Stkcd': df_pivot.columns, 'Weight': weights})
    weight_path = os.path.join(results_dir, f'{name}_weights.csv')
    weight_df.to_csv(weight_path, index=False)
    print(f"Saved weights to {weight_path}")
    
    # 2. Correlation Heatmap (Non-zero weights)
    heatmap_path = os.path.join(results_dir, f'{name}_heatmap.png')
    plot_heatmap(df_pivot, weights, df_pivot.columns, f'{name} Correlation Matrix (Selected)', heatmap_path)
    
    # 3. Backtest Period (Testing)
    print(f"Backtest Period: {test_start} to {test_end}")
    df_stock_test, df_index_test = load_data(stock_pool_path, index_panel_path, test_start, test_end)
    
    df_pivot_test = df_stock_test[df_stock_test['Stkcd'].isin(stock_list)].pivot(index='Trddt', columns='Stkcd', values='Dretwd')
    df_pivot_test = df_pivot_test.dropna() # Align dates
    
    # Align Index Data with Portfolio Dates
    df_index_test = df_index_test[df_index_test['Date'].isin(df_pivot_test.index)]
    
    # Ensure strict alignment
    # df_pivot_test and df_index_test might have slight mismatch if one has more dates than other
    # Intersect dates
    common_dates = df_pivot_test.index.intersection(df_index_test['Date'])
    df_pivot_test = df_pivot_test.loc[common_dates]
    df_index_test = df_index_test[df_index_test['Date'].isin(common_dates)].set_index('Date').reindex(common_dates).reset_index()
    
    # Match weights to columns
    aligned_weights = []
    valid_cols = []
    for col in df_pivot_test.columns:
        # Only use stocks present in optimization
        if col in df_pivot.columns:
            w = weight_df.loc[weight_df['Stkcd'] == col, 'Weight'].values[0]
            aligned_weights.append(w)
            valid_cols.append(col)
            
    aligned_weights = np.array(aligned_weights)
    df_pivot_test = df_pivot_test[valid_cols]
    
    # Calculate Portfolio Daily Returns
    portfolio_daily_ret = np.dot(df_pivot_test.values, aligned_weights)
    
    port_mean_ret = np.mean(portfolio_daily_ret)
    port_std = np.std(portfolio_daily_ret)
    
    # 4. Plot CML Comparison
    cml_path = os.path.join(results_dir, f'{name}_CML_Comparison.png')
    plot_cml(port_mean_ret, port_std, df_index_test, f'{name} Portfolio vs Market CML ({test_start}-{test_end})', cml_path)
    
    # 5. CAPM Regression (New Step)
    capm_path = os.path.join(results_dir, f'{name}_CAPM_Results.txt')
    run_capm_regression(portfolio_daily_ret, df_index_test, name, capm_path)

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_dir = os.path.join(project_root, 'progressdata')
    results_dir = os.path.join(project_root, 'results3')
    
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    # Scenario 1: In-Sample Full (Optimize 2021-2025, Test 2021-2025)
    run_analysis(
        in_full_list, 
        "In_Sample_Full", 
        "2021-12-01", "2025-12-01", # Train
        "2021-12-01", "2025-12-01", # Test
        results_dir, data_dir
    )
    
    # Scenario 2: Out-of-Sample (Optimize 2021-2022, Test 2022-2025)
    run_analysis(
        out_training_list, 
        "Out_Sample_Test", 
        "2021-12-01", "2022-11-30", # Train
        "2022-12-01", "2025-12-01", # Test
        results_dir, data_dir
    )

if __name__ == "__main__":
    main()
