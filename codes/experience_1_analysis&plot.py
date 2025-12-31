import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
import matplotlib


group1=[
    "600519", #贵州茅台
    "300750", #宁德时代
    "601138", #工业富联
    "600036", #招商银行
    "601899", #紫金矿业
    "600028"  #中国石化
]

group2=[
    "600999", #招商证券
    "300059", #东方财富
    "601688", #华泰证券
    "601066", #中信建投
    "601881", #中国银河
    "601788"  #光大证券
]


# Set matplotlib backend to avoid display issues if any, though standard is fine
matplotlib.use('Agg')

# Set font for Chinese characters
plt.rcParams['font.sans-serif'] = ['SimHei']  # Use SimHei for Chinese
plt.rcParams['axes.unicode_minus'] = False    # Fix minus sign display

def analyze_and_plot_group(group_name, stock_codes):
    print(f"\nProcessing {group_name}...")
    
    # Paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    results_dir = os.path.join(project_root, 'results')
    
    corr_path = os.path.join(results_dir, f'{group_name}_correlation.csv')
    returns_path = os.path.join(results_dir, f'{group_name}_portfolio_returns.csv')
    
    if not os.path.exists(corr_path) or not os.path.exists(returns_path):
        print(f"Error: Missing data files for {group_name}. Please run experience_1_data.py first.")
        return

    # 1. Heatmap
    print(f"1. Plotting Correlation Heatmap...")
    df_corr = pd.read_csv(corr_path, index_col=0)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(df_corr, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
    plt.title(f'{group_name} Correlation Matrix Heatmap')
    plt.tight_layout()
    
    heatmap_path = os.path.join(results_dir, f'{group_name}_heatmap.png')
    plt.savefig(heatmap_path)
    plt.close()
    print(f"Saved heatmap to {heatmap_path}")
    
    # 2. Calculate Risk and Expected Return
    print(f"2. Calculating Risk and Expected Return...")
    df_returns = pd.read_csv(returns_path)
    
    # Simple Return Statistics (Annualized assuming 252 trading days)
    # Note: Using arithmetic mean for expected return here based on context, 
    # but geometric mean is often used for long term. Let's stick to simple stats first.
    mean_daily_return = df_returns['Portfolio_Return'].mean()
    std_daily_return = df_returns['Portfolio_Return'].std()
    
    annualized_return = mean_daily_return * 252
    annualized_volatility = std_daily_return * np.sqrt(252)
    
    stats_text = (
        f"--- {group_name} Statistics ---\n"
        f"Daily Mean Return: {mean_daily_return:.6f}\n"
        f"Daily Volatility (Std): {std_daily_return:.6f}\n"
        f"Annualized Expected Return: {annualized_return:.6f}\n"
        f"Annualized Volatility: {annualized_volatility:.6f}\n"
    )
    
    # 3. Log Returns
    print(f"3. Calculating Log Returns...")
    # ln(1 + r)
    df_returns['Log_Return'] = np.log(1 + df_returns['Portfolio_Return'])
    
    # Save updated csv
    df_returns.to_csv(returns_path, index=False, encoding='utf-8-sig')
    print(f"Updated {returns_path} with Log_Return column")
    
    # 4. Distribution Plot & Normal Fit
    print(f"4. Plotting Distribution and Normal Fit...")
    log_returns = df_returns['Log_Return'].dropna()
    
    mu = log_returns.mean()
    sigma = log_returns.std()
    
    plt.figure(figsize=(10, 6))
    
    # Plot histogram
    count, bins, ignored = plt.hist(log_returns, bins=50, density=True, alpha=0.6, color='skyblue', edgecolor='black', label='Log Returns')
    
    # Plot normal distribution curve
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 100)
    p = stats.norm.pdf(x, mu, sigma)
    plt.plot(x, p, 'r', linewidth=2, label=f'Normal Fit\n($\mu$={mu:.4f}, $\sigma$={sigma:.4f})')
    
    plt.title(f'{group_name} Log Return Distribution vs Normal')
    plt.xlabel('Log Return')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    dist_path = os.path.join(results_dir, f'{group_name}_distribution.png')
    plt.savefig(dist_path)
    plt.close()
    print(f"Saved distribution plot to {dist_path}")
    
    # 5. Jarque-Bera Test, Skewness, Kurtosis
    print(f"5. Performing Statistical Tests...")
    jb_stat, jb_p = stats.jarque_bera(log_returns)
    skewness = stats.skew(log_returns)
    kurtosis = stats.kurtosis(log_returns) # Fisher kurtosis (normal = 0)
    
    stats_text += (
        f"\n--- Log Return Statistics ---\n"
        f"Mean (Log): {mu:.6f}\n"
        f"Variance (Log): {sigma**2:.6f}\n"
        f"Skewness: {skewness:.6f}\n"
        f"Kurtosis (Fisher): {kurtosis:.6f}\n"
        f"Jarque-Bera Statistic: {jb_stat:.6f}\n"
        f"Jarque-Bera p-value: {jb_p:.6f}\n"
        f"Is Normal (p>0.05)? {'Yes' if jb_p > 0.05 else 'No'}\n"
    )
    
    # Save stats to txt
    txt_path = os.path.join(results_dir, f'{group_name}_stats.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(stats_text)
    print(f"Saved statistics to {txt_path}")
    print(stats_text)

    # 6. Component Stocks Analysis
    print(f"6. Analyzing Component Stocks for {group_name}...")
    stock_pool_path = os.path.join(project_root, 'progressdata', 'stock_pool.csv')
    if not os.path.exists(stock_pool_path):
        print(f"Error: {stock_pool_path} not found.")
        return

    # Load stock pool
    df_pool = pd.read_csv(stock_pool_path, dtype={'Stkcd': str})
    # Ensure 6 digit codes just in case
    if 'Stkcd' in df_pool.columns:
         df_pool['Stkcd'] = df_pool['Stkcd'].str.zfill(6)
    
    # Setup 2x3 plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    component_stats_text = f"\n--- {group_name} Component Stocks Statistics ---\n"
    
    for i, stk in enumerate(stock_codes):
        if i >= len(axes): break # Should be 6 stocks
        ax = axes[i]
        
        # Filter data for this stock
        df_stk = df_pool[df_pool['Stkcd'] == stk].copy()
        
        if df_stk.empty:
            ax.text(0.5, 0.5, f'No Data for {stk}', ha='center', va='center')
            ax.set_title(stk)
            continue
            
        # Log returns
        df_stk['Log_Return'] = np.log(1 + df_stk['Dretwd'])
        data = df_stk['Log_Return'].dropna()
        simple_data = df_stk['Dretwd'].dropna()
        
        if len(data) == 0:
            ax.text(0.5, 0.5, f'No Valid Data for {stk}', ha='center', va='center')
            ax.set_title(stk)
            continue

        # Stats (Log Return)
        mu_s = data.mean()
        sigma_s = data.std()
        var_s = data.var()
        skew_s = stats.skew(data)
        kurt_s = stats.kurtosis(data)
        jb_stat_s, jb_p_s = stats.jarque_bera(data)
        
        # Stats (Simple Return)
        mu_simple = simple_data.mean()
        var_simple = simple_data.var()

        
        # Plot Hist
        ax.hist(data, bins=40, density=True, alpha=0.6, color='skyblue', edgecolor='black')
        
        # Plot Normal Fit
        xmin, xmax = ax.get_xlim()
        x_vals = np.linspace(xmin, xmax, 100)
        p_vals = stats.norm.pdf(x_vals, mu_s, sigma_s)
        ax.plot(x_vals, p_vals, 'r', linewidth=2)
        
        # Title and Stats
        stock_name = df_stk['stock_name'].iloc[0] if 'stock_name' in df_stk.columns else stk
        title = f"{stock_name} ({stk})"
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Log Return')
        
        stats_str = (
            f"Mean(Log): {mu_s:.5f}\n"
            f"Var(Log): {var_s:.5f}\n"
            f"Mean(Simple): {mu_simple:.5f}\n"
            f"Var(Simple): {var_simple:.5f}\n"
            f"Skew: {skew_s:.2f}\n"
            f"Kurt: {kurt_s:.2f}\n"
            f"JB p: {jb_p_s:.3f}"
        )
        
        # Add text box
        ax.text(0.95, 0.95, stats_str, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', horizontalalignment='right', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        component_stats_text += (
            f"Stock: {stock_name} ({stk})\n"
            f"  Mean (Log): {mu_s:.6f}, Variance (Log): {var_s:.6f}\n"
            f"  Mean (Simple): {mu_simple:.6f}, Variance (Simple): {var_simple:.6f}\n"
            f"  Skewness: {skew_s:.6f}, Kurtosis: {kurt_s:.6f}\n"
            f"  JB Stat: {jb_stat_s:.6f}, p-value: {jb_p_s:.6f}\n"
            f"  Is Normal? {'Yes' if jb_p_s > 0.05 else 'No'}\n"
        )

    plt.suptitle(f'{group_name} Component Stocks Log Return Distributions', fontsize=16)
    plt.tight_layout()
    comp_plot_path = os.path.join(results_dir, f'{group_name}_components_distribution.png')
    plt.savefig(comp_plot_path)
    plt.close()
    print(f"Saved component distributions to {comp_plot_path}")
    
    # Append stats to txt
    with open(txt_path, 'a', encoding='utf-8') as f:
        f.write(component_stats_text)
    print("Appended component stats to report.")

def main():
    analyze_and_plot_group('group1', group1)
    analyze_and_plot_group('group2', group2)
    print("\nAll analysis and plotting complete.")

if __name__ == "__main__":
    main()
