import pandas as pd
import numpy as np
import os
import sys

# Add project root to path to allow importing from tools
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

from tools.stock_selection import select_stocks

def calculate_and_save_correlation(selected_stocks, stock_pool_path, start_date, end_date, output_path):
    """
    Calculate and save correlation matrix for selected stocks in the given period.
    """
    df_stock = pd.read_csv(stock_pool_path, dtype={'Stkcd': str})
    df_stock['Trddt'] = pd.to_datetime(df_stock['Trddt'])
    
    mask = (df_stock['Trddt'] >= pd.to_datetime(start_date)) & (df_stock['Trddt'] <= pd.to_datetime(end_date))
    df_filtered = df_stock.loc[mask]
    
    # Filter for selected stocks
    df_filtered = df_filtered[df_filtered['Stkcd'].isin(selected_stocks)]
    
    # Pivot
    df_pivot = df_filtered.pivot(index='Trddt', columns='Stkcd', values='Dretwd')
    
    # Correlation
    corr_matrix = df_pivot.corr()
    
    # Save
    corr_matrix.to_csv(output_path, encoding='utf-8-sig')
    print(f"Saved correlation matrix to {output_path}")

def main():
    data_dir = os.path.join(project_root, 'progressdata')
    results_dir = os.path.join(project_root, 'results3')
    
    stock_pool_path = os.path.join(data_dir, 'stock_pool.csv')
    index_panel_path = os.path.join(data_dir, 'index_panel.csv')
    
    # Define Periods
    periods = [
        {
            'name': 'Sample_In_Full',
            'start': '2021-12-01',
            'end': '2025-12-01',
            'desc': '样本内（全量数据 2021.12-2025.12）'
        },
        {
            'name': 'Sample_Out_Training',
            'start': '2021-12-01',
            'end': '2022-11-30',
            'desc': '样本外（训练数据 2021.12-2022.11）'
        }
    ]
    
    for p in periods:
        print(f"\nProcessing: {p['desc']}")
        
        # Select Stocks
        selected, metrics = select_stocks(
            stock_pool_path,
            index_panel_path,
            p['start'],
            p['end']
        )
        
        if not selected:
            print(f"Failed to select stocks for {p['name']}")
            continue
            
        # Save Selection Metrics
        selection_output_path = os.path.join(results_dir, f"{p['name']}_selection.csv")
        metrics.to_csv(selection_output_path, index=False, encoding='utf-8-sig')
        print(f"Saved selection results to {selection_output_path}")
        
        # Save Correlation Matrix
        corr_output_path = os.path.join(results_dir, f"{p['name']}_correlation.csv")
        calculate_and_save_correlation(
            selected, 
            stock_pool_path, 
            p['start'], 
            p['end'], 
            corr_output_path
        )

if __name__ == "__main__":
    main()
