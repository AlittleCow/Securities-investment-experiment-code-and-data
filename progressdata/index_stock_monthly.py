import pandas as pd
import os
import numpy as np

def compound_return(x):
    """
    Calculate compound return: product(1 + r) - 1
    """
    return (1 + x).prod() - 1

def process_monthly_data():
    # Paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    data_dir = os.path.join(project_root, 'progressdata')
    
    index_panel_path = os.path.join(data_dir, 'index_panel.csv')
    stock_pool_path = os.path.join(data_dir, 'stock_pool.csv')
    
    # 1. Process Index Panel Data
    print("Processing index_panel.csv to monthly frequency...")
    if os.path.exists(index_panel_path):
        df_index = pd.read_csv(index_panel_path)
        df_index['Date'] = pd.to_datetime(df_index['Date'])
        
        # Set Date as index for resampling
        df_index.set_index('Date', inplace=True)
        
        # Resample to Monthly ('M' means month end frequency)
        # Apply compound return to all columns
        # Note: All columns in index_panel (r_f, SMB, HML, Mkt_RF, Ret_SH, Ret_SZ) are rates/returns
        df_index_monthly = df_index.resample('ME').apply(compound_return)
        
        # Reset index to make Date a column again
        df_index_monthly.reset_index(inplace=True)
        
        # Format Date to YYYY-MM
        df_index_monthly['Date'] = df_index_monthly['Date'].dt.strftime('%Y-%m')
        
        # Save
        output_index_path = os.path.join(data_dir, 'index_panel_monthly.csv')
        df_index_monthly.to_csv(output_index_path, index=False, encoding='utf-8-sig')
        print(f"Saved {output_index_path}")
        print(df_index_monthly.head())
    else:
        print(f"Error: {index_panel_path} not found.")

    # 2. Process Stock Pool Data
    print("\nProcessing stock_pool.csv to monthly frequency...")
    if os.path.exists(stock_pool_path):
        df_stock = pd.read_csv(stock_pool_path, dtype={'Stkcd': str})
        df_stock['Trddt'] = pd.to_datetime(df_stock['Trddt'])
        
        # We need to group by Stock Code and Month
        # First, set index to Trddt to use resample, but we have multiple stocks
        # Alternative: Group by Stkcd then resample
        
        monthly_data = []
        
        # Get unique stocks to iterate or use groupby with Grouper
        # Using groupby with Grouper is more efficient than iterating
        
        # Define aggregation dictionary
        # Dretwd -> compound_return
        # stock_name -> first (assuming it doesn't change)
        # source -> first
        # weight -> first (or maybe we don't need weight for monthly if it's static)
        
        # Let's keep metadata columns by taking the first value
        agg_dict = {
            'Dretwd': compound_return
        }
        
        # Include other columns if they exist
        for col in ['stock_name', 'source', 'weight']:
            if col in df_stock.columns:
                agg_dict[col] = 'first'
                
        # Group by Stkcd and Month
        # pd.Grouper(key='Trddt', freq='ME') groups by month end
        df_stock_monthly = df_stock.groupby(['Stkcd', pd.Grouper(key='Trddt', freq='ME')]).agg(agg_dict).reset_index()
        
        # Rename Trddt to Month and format as YYYY-MM
        df_stock_monthly['Trddt'] = df_stock_monthly['Trddt'].dt.strftime('%Y-%m')
        df_stock_monthly.rename(columns={'Trddt': 'Month'}, inplace=True)
        
        # Save
        output_stock_path = os.path.join(data_dir, 'stock_pool_monthly.csv')
        df_stock_monthly.to_csv(output_stock_path, index=False, encoding='utf-8-sig')
        print(f"Saved {output_stock_path}")
        print(df_stock_monthly.head())
        
    else:
        print(f"Error: {stock_pool_path} not found.")

if __name__ == "__main__":
    process_monthly_data()
