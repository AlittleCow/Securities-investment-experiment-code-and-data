import pandas as pd
import numpy as np
import os

def select_stocks(stock_pool_path, index_panel_path, start_date, end_date, target_count=30, penalty_lambda=1.5):
    """
    根据给定的逻辑选出30支股票。
    
    参数:
        stock_pool_path: stock_pool.csv 的路径
        index_panel_path: index_panel.csv 的路径
        start_date: 样本开始日期 (str, 'YYYY-MM-DD')
        end_date: 样本结束日期 (str, 'YYYY-MM-DD')
        target_count: 目标选股数量 (default 30)
        penalty_lambda: 惩罚系数 (default 1.5)
        
    返回:
        selected_stocks: list, 选出的股票代码列表
        df_metrics: DataFrame, 包含选出股票的指标 (Sharpe, Volatility, Final_Score)
    """
    
    print(f"Starting stock selection for period: {start_date} to {end_date}")
    
    # 1. Load Data
    try:
        df_stock = pd.read_csv(stock_pool_path, dtype={'Stkcd': str})
        df_index = pd.read_csv(index_panel_path)
    except Exception as e:
        print(f"Error loading files: {e}")
        return [], None
        
    # Ensure Date formats
    df_stock['Trddt'] = pd.to_datetime(df_stock['Trddt'])
    df_index['Date'] = pd.to_datetime(df_index['Date'])
    
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    
    # Filter Data by Date
    mask_stock = (df_stock['Trddt'] >= start_dt) & (df_stock['Trddt'] <= end_dt)
    df_stock = df_stock.loc[mask_stock].copy()
    
    mask_index = (df_index['Date'] >= start_dt) & (df_index['Date'] <= end_dt)
    df_index = df_index.loc[mask_index].copy()
    
    if df_stock.empty or df_index.empty:
        print("Error: No data found in the specified date range.")
        return [], None
        
    # Merge Risk Free Rate
    # df_index has 'Date' and 'r_f' (daily risk free rate)
    # We need to merge on Date
    df_merged = pd.merge(df_stock, df_index[['Date', 'r_f']], left_on='Trddt', right_on='Date', how='inner')
    
    if df_merged.empty:
        print("Error: Merge resulted in empty dataset. Check date alignment.")
        return [], None
        
    # 2. Step 1: Filter by Volatility
    # Calculate Annualized Volatility for each stock
    # Volatility = Std(Daily Returns) * sqrt(252)
    
    volatility = df_merged.groupby('Stkcd')['Dretwd'].std() * np.sqrt(252)
    volatility = volatility.sort_values(ascending=False)
    
    # Remove top 30%
    cutoff_index = int(len(volatility) * 0.3)
    # The stocks to KEEP are the ones AFTER the cutoff (lower volatility)
    # volatility is sorted Descending, so top 30% are the first cutoff_index elements
    stocks_kept_series = volatility.iloc[cutoff_index:]
    stocks_kept = stocks_kept_series.index.tolist()
    
    print(f"Initial pool size: {len(volatility)}")
    print(f"Eliminated top 30% ({cutoff_index} stocks). Remaining: {len(stocks_kept)}")
    
    # Filter dataset for Step 2
    df_filtered = df_merged[df_merged['Stkcd'].isin(stocks_kept)].copy()
    
    # 3. Step 2: Calculate Sharpe and Correlation Matrix
    
    # Calculate Sharpe Ratio
    # Sharpe = (Mean(R_i) - Mean(R_f)) / Std(R_i - R_f) * sqrt(252) ?? 
    # Usually: Annualized Excess Return / Annualized Std Dev of Excess Return
    # Or: (Mean(R_i - R_f) * 252) / (Std(R_i - R_f) * sqrt(252))
    # Let's compute daily excess return first
    
    df_filtered['Excess_Ret'] = df_filtered['Dretwd'] - df_filtered['r_f']
    
    # Group stats
    grouped = df_filtered.groupby('Stkcd')['Excess_Ret']
    mean_excess = grouped.mean()
    std_excess = grouped.std()
    
    # Annualized Sharpe
    # Avoid division by zero
    sharpe_series = (mean_excess / std_excess) * np.sqrt(252)
    sharpe_series = sharpe_series.dropna()
    
    # Pivot for Correlation Matrix (using Raw Returns or Excess Returns? Correlation is invariant to shifting by constant (r_f is constant for same day))
    # But r_f varies by day. So correlation of Excess Returns is better theoretically, but raw returns is often used.
    # Given the formula uses "returns", and usually portfolio optimization uses covariance of excess returns.
    # Let's use Dretwd (raw returns) for correlation as it's standard property of the asset.
    # Wait, the formula says: "rho_{i,P} is average correlation of stock i and all selected stocks returns"
    # I will use raw returns Dretwd for correlation.
    
    df_pivot = df_filtered.pivot(index='Trddt', columns='Stkcd', values='Dretwd')
    corr_matrix = df_pivot.corr()
    
    # 4. Step 3: Greedy Selection
    # S_i = Sharpe_i - lambda * mean_rho_{i, P}
    
    # Candidates are those in sharpe_series index (which intersects with stocks_kept)
    candidates = list(sharpe_series.index)
    selected_stocks = []
    
    # First selection: Max Sharpe
    # Since P is empty, the penalty term is 0 (or undefined).
    # Logic: If P is empty, select stock with max Sharpe.
    
    # Create a tracking dictionary for metrics
    selection_metrics = []
    
    current_candidates = candidates.copy()
    
    # Iteration
    for step in range(target_count):
        best_score = -np.inf
        best_stock = None
        best_avg_corr = 0.0
        
        if not selected_stocks:
            # First pick: Max Sharpe
            best_stock = sharpe_series.idxmax()
            best_score = sharpe_series.max()
            best_avg_corr = 0.0 # No correlation penalty yet
        else:
            # Subsequent picks
            # Calculate Score for each candidate
            # We can vectorize this partially
            
            # Get correlations of all candidates with currently selected stocks
            # corr_matrix subset: rows=candidates, cols=selected_stocks
            # We want average correlation for each candidate with the set P
            
            # corr_sub = corr_matrix.loc[current_candidates, selected_stocks]
            # avg_corrs = corr_sub.mean(axis=1) # Series indexed by candidate Stkcd
            
            # If we iterate:
            for stk in current_candidates:
                sharpe = sharpe_series[stk]
                
                # Calculate average correlation with selected_stocks
                # Note: self-correlation is 1, but stk is NOT in selected_stocks yet.
                corrs = [corr_matrix.loc[stk, sel] for sel in selected_stocks]
                avg_corr = np.mean(corrs)
                
                score = sharpe - penalty_lambda * avg_corr
                
                if score > best_score:
                    best_score = score
                    best_stock = stk
                    best_avg_corr = avg_corr
        
        # Add best_stock to selected
        selected_stocks.append(best_stock)
        current_candidates.remove(best_stock)
        
        # Record metrics
        selection_metrics.append({
            'Rank': step + 1,
            'Stkcd': best_stock,
            'Sharpe': sharpe_series[best_stock],
            'Avg_Corr_with_P': best_avg_corr,
            'Score': best_score
        })
        
    print(f"Selection complete. Selected {len(selected_stocks)} stocks.")
    
    return selected_stocks, pd.DataFrame(selection_metrics)

def main():
    # Test with Sample Out-of-Sample Period: 2021.12.1 ~ 2022.11.30
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_dir = os.path.join(project_root, 'progressdata')
    
    stock_pool_path = os.path.join(data_dir, 'stock_pool.csv')
    index_panel_path = os.path.join(data_dir, 'index_panel.csv')
    
    start_date = '2021-12-01'
    end_date = '2022-11-30'
    
    print("--- Running Stock Selection Tool (Test) ---")
    selected, metrics = select_stocks(
        stock_pool_path, 
        index_panel_path, 
        start_date, 
        end_date, 
        target_count=30, 
        penalty_lambda=1.5
    )
    
    if selected:
        print("\nTop 5 Selected Stocks:")
        print(metrics.head())
        
        # Save test result
        output_path = os.path.join(current_dir, 'test_selection_result.csv')
        metrics.to_csv(output_path, index=False)
        print(f"\nTest results saved to {output_path}")

if __name__ == "__main__":
    main()
