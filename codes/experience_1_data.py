"""
采用两组股票组合来做同一个实验,前者是分散化的股票组合，后者皆为金融行业的股票组合,在验证充分分散
的股票组合的正太性同时证马科维茨理论中分散化降低风险的有效性
"""

import pandas as pd
import os
import numpy as np

# Define groups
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

def load_stock_data():
    """Load stock data from progressdata/stock_pool.csv"""
    # Determine paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    stock_pool_path = os.path.join(project_root, 'progressdata', 'stock_pool.csv')
    
    print(f"Loading data from {stock_pool_path}...")
    df = pd.read_csv(stock_pool_path, dtype={'Stkcd': str})
    df['Trddt'] = pd.to_datetime(df['Trddt'])
    
    # Pivot to get returns matrix: index=Date, columns=Stkcd, values=Dretwd
    # This makes it easy to calculate correlations and portfolio returns
    returns_matrix = df.pivot(index='Trddt', columns='Stkcd', values='Dretwd')
    return returns_matrix

def analyze_group(name, group_codes, returns_matrix, output_dir):
    """
    Analyze a specific group of stocks:
    1. Calculate correlation matrix
    2. Calculate equal-weighted portfolio returns
    3. Save results
    """
    print(f"\nAnalyzing {name}...")
    
    # Filter for available stocks in the group
    valid_codes = [code for code in group_codes if code in returns_matrix.columns]
    missing = set(group_codes) - set(valid_codes)
    if missing:
        print(f"Warning: Missing data for {missing}")
        
    if not valid_codes:
        print(f"No valid stocks found for {name}")
        return

    # Extract group returns
    group_returns = returns_matrix[valid_codes].dropna()
    print(f"Data shape for {name}: {group_returns.shape}")
    
    # 1. Correlation Matrix
    corr_matrix = group_returns.corr()
    print(f"Correlation Matrix for {name}:\n{corr_matrix}")
    
    # Save Correlation Matrix
    corr_path = os.path.join(output_dir, f'{name}_correlation.csv')
    corr_matrix.to_csv(corr_path, encoding='utf-8-sig')
    print(f"Saved correlation matrix to {corr_path}")
    
    # 2. Equal-Weighted Portfolio Returns
    # Mean of returns across columns for each day
    portfolio_returns = group_returns.mean(axis=1)
    
    # Create a DataFrame for saving
    port_df = pd.DataFrame({
        'Date': portfolio_returns.index,
        'Portfolio_Return': portfolio_returns.values
    })
    
    # Save Portfolio Returns
    port_path = os.path.join(output_dir, f'{name}_portfolio_returns.csv')
    port_df.to_csv(port_path, index=False, encoding='utf-8-sig')
    print(f"Saved portfolio returns to {port_path}")

def main():
    # Setup output directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    results_dir = os.path.join(project_root, 'results')
    
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        print(f"Created results directory: {results_dir}")
        
    # Load data
    returns_matrix = load_stock_data()
    
    # Analyze Group 1
    analyze_group('group1', group1, returns_matrix, results_dir)
    
    # Analyze Group 2
    analyze_group('group2', group2, returns_matrix, results_dir)
    
    print("\nAnalysis complete. Check 'results' folder.")

if __name__ == "__main__":
    main()



