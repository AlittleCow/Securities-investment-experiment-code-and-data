import pandas as pd
import numpy as np
import statsmodels.api as sm
import os

def main():
    # Paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_dir = os.path.join(project_root, 'progressdata')
    results_dir = os.path.join(project_root, 'results2')
    
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    index_path = os.path.join(data_dir, 'index_panel_monthly.csv')
    stock_path = os.path.join(data_dir, 'stock_pool_monthly.csv')
    
    # Load Data
    print("Loading data...")
    df_index = pd.read_csv(index_path)
    df_stock = pd.read_csv(stock_path, dtype={'Stkcd': str})
    
    # Ensure Date/Month columns are strings for matching
    df_index['Date'] = df_index['Date'].astype(str)
    df_stock['Month'] = df_stock['Month'].astype(str)
    
    # ---------------------------------------------------------
    # Phase 1: Beta Estimation (2021-12 to 2022-11)
    # ---------------------------------------------------------
    print("\n--- Phase 1: Beta Estimation (2021-12 to 2022-11) ---")
    
    est_start = '2021-12'
    est_end = '2022-11'
    
    # Filter Index Data
    mask_index_est = (df_index['Date'] >= est_start) & (df_index['Date'] <= est_end)
    df_index_est = df_index.loc[mask_index_est].copy()
    
    # Filter Stock Data
    mask_stock_est = (df_stock['Month'] >= est_start) & (df_stock['Month'] <= est_end)
    df_stock_est = df_stock.loc[mask_stock_est].copy()
    
    # Merge for Regression
    # We need to join on Date
    df_merged_est = pd.merge(df_stock_est, df_index_est, left_on='Month', right_on='Date', how='inner')
    
    betas = []
    
    # Iterate over each stock
    stocks = df_merged_est['Stkcd'].unique()
    print(f"Calculating Beta for {len(stocks)} stocks...")
    
    for stk in stocks:
        df_s = df_merged_est[df_merged_est['Stkcd'] == stk].copy()
        
        # Check if we have enough data points (should be 12)
        if len(df_s) < 10:
            print(f"Warning: Stock {stk} has insufficient data ({len(df_s)}), skipping.")
            continue
            
        # Regression: (Ri - Rf) = alpha + beta * (Rm - Rf)
        # y = Dretwd - r_f
        # x = Mkt_RF
        
        y = df_s['Dretwd'] - df_s['r_f']
        X = df_s['Mkt_RF']
        X = sm.add_constant(X) # Add alpha (intercept)
        
        model = sm.OLS(y, X).fit()
        
        beta = model.params['Mkt_RF']
        alpha = model.params['const']
        
        betas.append({
            'Stkcd': stk,
            'Beta': beta,
            'Alpha': alpha,
            'stock_name': df_s['stock_name'].iloc[0]
        })
        
    df_betas = pd.DataFrame(betas)
    
    # Sort by Beta Descending
    df_betas.sort_values(by='Beta', ascending=False, inplace=True)
    
    # Grouping (10 groups, 30 stocks each)
    # Since we have exactly 300 stocks (ideally), each group has 30
    # Group 1 = High Beta, Group 10 = Low Beta
    
    num_stocks = len(df_betas)
    group_size = int(np.ceil(num_stocks / 10))
    
    df_betas['Group_ID'] = np.ceil((np.arange(num_stocks) + 1) / group_size).astype(int)
    
    # Save Beta Grouping
    beta_output_path = os.path.join(results_dir, 'beta_groups.csv')
    df_betas.to_csv(beta_output_path, index=False, encoding='utf-8-sig')
    print(f"Saved Beta grouping to {beta_output_path}")
    print(df_betas.head())
    
    # ---------------------------------------------------------
    # Phase 2: Validation Period Portfolio Returns (2022-12 to 2025-11)
    # ---------------------------------------------------------
    print("\n--- Phase 2: Validation Period (2022-12 to 2025-11) ---")
    
    val_start = '2022-12'
    val_end = '2025-11'
    
    # Filter Stock Data for Validation
    mask_stock_val = (df_stock['Month'] >= val_start) & (df_stock['Month'] <= val_end)
    df_stock_val = df_stock.loc[mask_stock_val].copy()
    
    # Merge with Group Info
    # We only need Stkcd and Group_ID from df_betas
    df_groups = df_betas[['Stkcd', 'Group_ID']]
    
    df_val_merged = pd.merge(df_stock_val, df_groups, on='Stkcd', how='inner')
    
    # Calculate Equal-Weighted Portfolio Return for each Group per Month
    # Group by Month and Group_ID, take mean of Dretwd
    
    # Note: Dretwd here is monthly return
    df_group_returns = df_val_merged.groupby(['Month', 'Group_ID'])['Dretwd'].mean().reset_index()
    
    # Rename for clarity
    df_group_returns.rename(columns={'Dretwd': 'Portfolio_Return'}, inplace=True)
    
    # Pivot to have Groups as columns (Optional, but usually easier to read)
    # Or keep long format. User asked for "stored in results2". 
    # Let's save a clean long format and maybe a wide format.
    
    # Wide format: Index=Month, Columns=Group_ID
    df_wide = df_group_returns.pivot(index='Month', columns='Group_ID', values='Portfolio_Return')
    df_wide.columns = [f'Group_{i}' for i in df_wide.columns]
    df_wide.reset_index(inplace=True)
    
    # Save
    group_ret_path = os.path.join(results_dir, 'group_monthly_returns.csv')
    df_wide.to_csv(group_ret_path, index=False, encoding='utf-8-sig')
    print(f"Saved Group Monthly Returns to {group_ret_path}")
    print(df_wide.head())

if __name__ == "__main__":
    main()
