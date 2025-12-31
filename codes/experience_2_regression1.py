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
    
    # Input files
    group_ret_path = os.path.join(results_dir, 'group_monthly_returns.csv')
    index_path = os.path.join(data_dir, 'index_panel_monthly.csv')
    
    if not os.path.exists(group_ret_path) or not os.path.exists(index_path):
        print("Error: Missing input files. Please run experience_2_group.py first.")
        return

    # Load Data
    print("Loading data...")
    df_group_ret = pd.read_csv(group_ret_path)
    df_index = pd.read_csv(index_path)
    
    # Ensure Date format
    df_group_ret['Month'] = df_group_ret['Month'].astype(str)
    df_index['Date'] = df_index['Date'].astype(str)
    
    # Filter Time Window: 2022-12 to 2025-11
    start_date = '2022-12'
    end_date = '2025-11'
    
    mask_group = (df_group_ret['Month'] >= start_date) & (df_group_ret['Month'] <= end_date)
    df_group_ret = df_group_ret.loc[mask_group].copy()
    
    mask_index = (df_index['Date'] >= start_date) & (df_index['Date'] <= end_date)
    df_index = df_index.loc[mask_index].copy()
    
    # Merge Data
    # df_group_ret has columns: Month, Group_1, ..., Group_10
    # df_index has columns: Date, r_f, Mkt_RF, ...
    
    df_merged = pd.merge(df_group_ret, df_index, left_on='Month', right_on='Date', how='inner')
    
    if len(df_merged) == 0:
        print("Error: No overlapping data found for the specified time window.")
        return
        
    print(f"Data loaded. Time points: {len(df_merged)}")
    
    # Prepare results storage
    results = []
    
    # Market Risk Premium Mean
    mkt_rf_mean = df_merged['Mkt_RF'].mean()
    
    print(f"Market Risk Premium Mean: {mkt_rf_mean:.6f}")
    
    # Loop through 10 groups
    for i in range(1, 11):
        group_col = f'Group_{i}'
        
        # Regression: Ri - Rf = alpha + beta * Mkt_Rf + ei
        y = df_merged[group_col] - df_merged['r_f']
        X = df_merged['Mkt_RF']
        X_const = sm.add_constant(X)
        
        model = sm.OLS(y, X_const).fit()
        
        beta = model.params['Mkt_RF']
        # alpha = model.params['const'] # Not explicitly requested to save, but part of regression
        resid_var = model.resid.var()
        
        # Mean Excess Return (Ri - Rf)
        mean_excess_ret = y.mean()
        
        results.append({
            'Group_ID': i,
            'Mean_Excess_Return': mean_excess_ret,
            'Beta': beta,
            'Residual_Variance': resid_var
        })
        
    df_results = pd.DataFrame(results)
    
    # Add Market Risk Premium Mean as a column (repeated) or save separately
    # User requested: "Market Risk Premium Mean (1 value)"
    # We can save it in a separate small file or add to the dataframe
    
    # Let's create a summary text file and a CSV for the group stats
    
    output_csv_path = os.path.join(results_dir, 'regression1_results.csv')
    df_results.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
    print(f"Saved regression results to {output_csv_path}")
    
    # Save Market Risk Premium Mean separately
    summary_path = os.path.join(results_dir, 'regression1_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"Time Window: {start_date} to {end_date}\n")
        f.write(f"Market Risk Premium Mean (Mkt_RF): {mkt_rf_mean:.6f}\n")
        f.write("\nGroup Statistics:\n")
        f.write(df_results.to_string())
        
    print(f"Saved summary to {summary_path}")
    print("\n--- Results Preview ---")
    print(f"Mkt_RF Mean: {mkt_rf_mean}")
    print(df_results.head())

if __name__ == "__main__":
    main()
