import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import os

stock_list=['601398', '600519', '601225', '300059', '601318']

# Paths
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
stock_pool_path = os.path.join(project_root, 'progressdata', 'stock_pool.csv')
index_panel_path = os.path.join(project_root, 'progressdata', 'index_panel.csv')
results_dir = os.path.join(project_root, 'results4')

if not os.path.exists(results_dir):
    os.makedirs(results_dir)

print("Loading data...")
# Load data
df_stock = pd.read_csv(stock_pool_path, dtype={'Stkcd': str})
df_index = pd.read_csv(index_panel_path)

# Date conversion
df_stock['Trddt'] = pd.to_datetime(df_stock['Trddt'])
df_index['Date'] = pd.to_datetime(df_index['Date'])

# Filter stocks
df_stock = df_stock[df_stock['Stkcd'].isin(stock_list)]

# Merge
# Stock data has 'Trddt', Index data has 'Date'
df_merged = pd.merge(df_stock, df_index, left_on='Trddt', right_on='Date', how='inner')

# Calculate Excess Return (y)
# y = Dretwd - r_f
# Note: Ensure r_f is daily. Assuming index_panel r_f is daily based on previous context.
df_merged['Excess_Ret'] = df_merged['Dretwd'] - df_merged['r_f']

# Time Windows
windows = [
    {'id': 1, 'start': '2021-12-01', 'end': '2025-12-01'},
    {'id': 2, 'start': '2021-12-01', 'end': '2023-11-30'},
    {'id': 3, 'start': '2023-12-01', 'end': '2025-12-01'}
]

results = []

print("Running regressions...")

for stock in stock_list:
    stock_data = df_merged[df_merged['Stkcd'] == stock]
    
    # Get stock name for display
    stock_name = stock_data['stock_name'].iloc[0] if not stock_data.empty else stock
    
    for window in windows:
        mask = (stock_data['Date'] >= window['start']) & (stock_data['Date'] <= window['end'])
        sub_data = stock_data.loc[mask]
        
        if len(sub_data) < 10: # Safety check
            print(f"Not enough data for {stock} ({stock_name}) in window {window['id']}")
            continue
            
        print(f"Processing {stock} ({stock_name}) - Window {window['id']} ({window['start']} to {window['end']})")
        
        # Regression
        # Model: Excess_Ret ~ Mkt_RF + SMB + HML
        model = smf.ols(formula='Excess_Ret ~ Mkt_RF + SMB + HML', data=sub_data)
        res = model.fit()
        
        # Collect results
        results.append({
            'Stock': stock,
            'Name': stock_name,
            'Window': window['id'],
            'Start_Date': window['start'],
            'End_Date': window['end'],
            'Alpha': res.params['Intercept'],
            'Alpha_t': res.tvalues['Intercept'],
            'Alpha_p': res.pvalues['Intercept'],
            'Beta_Mkt': res.params['Mkt_RF'],
            'Beta_Mkt_t': res.tvalues['Mkt_RF'],
            'Beta_Mkt_p': res.pvalues['Mkt_RF'],
            'Beta_SMB': res.params['SMB'],
            'Beta_SMB_t': res.tvalues['SMB'],
            'Beta_SMB_p': res.pvalues['SMB'],
            'Beta_HML': res.params['HML'],
            'Beta_HML_t': res.tvalues['HML'],
            'Beta_HML_p': res.pvalues['HML'],
            'R2': res.rsquared,
            'Adj_R2': res.rsquared_adj,
            'Obs': int(res.nobs)
        })
        
        # Save detailed summary to txt
        summary_filename = f'{stock}_window{window["id"]}_summary.txt'
        with open(os.path.join(results_dir, summary_filename), 'w', encoding='utf-8') as f:
            f.write(f"Stock: {stock} ({stock_name})\n")
            f.write(f"Window: {window['id']} ({window['start']} to {window['end']})\n")
            f.write("="*50 + "\n")
            f.write(res.summary().as_text())

# Save aggregated results
if results:
    df_res = pd.DataFrame(results)
    output_path = os.path.join(results_dir, 'FF3_Summary_Results.csv')
    df_res.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\nAnalysis complete. Summary saved to {output_path}")
    print(f"Detailed regression results saved to {results_dir}")
else:
    print("\nNo results generated.")
