import pandas as pd
import os
import glob

def main():
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rawdata_dir = os.path.join(base_dir, 'rawdata')
    progressdata_dir = os.path.join(base_dir, 'progressdata')
    
    candidate_path = os.path.join(rawdata_dir, 'candidate_pool.csv')
    
    print("Loading candidate pool...")
    df_candidate = pd.read_csv(candidate_path)
    
    # Create helper column for matching (remove suffix)
    # Tushare codes are 6 digits + suffix (e.g., 600519.SH)
    # TRD_Dalyr codes are 6 digits (e.g., 600519)
    df_candidate['symbol'] = df_candidate['con_code'].apply(lambda x: x.split('.')[0])
    
    # Separate candidates
    hs300_candidates = df_candidate[df_candidate['source'] == 'HS300_Latest'].copy()
    # The source name for extra stocks might be 'CSI500_2021_Top50' or 'CSI500_2021_Extra' depending on previous script run
    # Let's match by exclusion or starts with CSI
    csi500_candidates = df_candidate[df_candidate['source'].str.startswith('CSI500')].copy()
    
    # Map symbol back to full record for easy access
    candidate_symbols = set(df_candidate['symbol'])
    
    print(f"Total candidates: {len(df_candidate)} (HS300: {len(hs300_candidates)}, CSI500: {len(csi500_candidates)})")
    
    # Data files
    data_files = glob.glob(os.path.join(rawdata_dir, 'TRD_Dalyr*.csv'))
    print(f"Found {len(data_files)} daily return files.")
    
    all_data_list = []
    
    # Date range
    start_date = '2021-12-01'
    end_date = '2025-12-01'
    
    print("Reading and filtering daily return data...")
    for f in data_files:
        print(f"Processing {os.path.basename(f)}...")
        # Read file
        # Using dtype={'Stkcd': str} to ensure stock codes are strings (preserve leading zeros)
        try:
            df_chunk = pd.read_csv(f, dtype={'Stkcd': str})
        except Exception as e:
            print(f"Error reading {f}: {e}")
            continue
            
        # Standardize columns just in case
        # Expecting Stkcd, Trddt, Dretwd
        
        # Filter by Date
        # Ensure Trddt is datetime or string comparable
        # The file preview showed '2021-12-01' (YYYY-MM-DD)
        df_chunk['Trddt'] = pd.to_datetime(df_chunk['Trddt'])
        
        mask_date = (df_chunk['Trddt'] >= pd.to_datetime(start_date)) & (df_chunk['Trddt'] <= pd.to_datetime(end_date))
        df_chunk = df_chunk[mask_date]
        
        # Filter by Candidate Stocks
        mask_stock = df_chunk['Stkcd'].isin(candidate_symbols)
        df_chunk = df_chunk[mask_stock]
        
        if not df_chunk.empty:
            all_data_list.append(df_chunk)
            
    if not all_data_list:
        print("No data found matching criteria.")
        return

    print("Concatenating data...")
    full_data = pd.concat(all_data_list, ignore_index=True)
    print(f"Total records loaded: {len(full_data)}")
    
    # Count records per stock
    stock_counts = full_data['Stkcd'].value_counts()
    
    # Calculate trading days coverage
    # Total trading days in the dataset
    all_dates = sorted(full_data['Trddt'].unique())
    total_days = len(all_dates)
    print(f"Total unique trading days in data: {total_days}")
    
    # Selection Logic: Require sufficient data coverage
    # Strict requirement: Full attendance (count == total_days)
    print(f"Filtering for FULL ATTENDANCE (Required days: {total_days})")
    
    selected_stocks = []
    
    # Helper to check if stock is already selected
    selected_symbols_set = set()

    # 1. HS300
    print("Selecting from HS300...")
    
    hs300_valid = []
    for _, row in hs300_candidates.iterrows():
        sym = row['symbol']
        count = stock_counts.get(sym, 0)
        # STRICT CHECK: Must equal total_days
        if count == total_days:
            hs300_valid.append((row, count))
            
    # Sort by weight (since all have equal count now, we prefer higher weight or original order)
    # The original df_candidate is already somewhat ordered or we can use the 'weight' column.
    # HS300 candidates have 'weight' from latest.
    hs300_valid.sort(key=lambda x: x[0]['weight'], reverse=True)
    
    for row, count in hs300_valid:
        selected_stocks.append(row)
        selected_symbols_set.add(row['symbol'])
        if len(selected_stocks) >= 300:
            break
                
    print(f"Selected {len(selected_stocks)} from HS300 with FULL attendance.")
    
    # 2. Fill from CSI500 if needed
    if len(selected_stocks) < 300:
        needed = 300 - len(selected_stocks)
        print(f"Need {needed} more. Selecting from CSI500...")
        csi500_valid = []
        for _, row in csi500_candidates.iterrows():
            sym = row['symbol']
            count = stock_counts.get(sym, 0)
            # STRICT CHECK: Must equal total_days and not already selected
            if count == total_days and sym not in selected_symbols_set:
                csi500_valid.append((row, count))
        
        # Sort by weight
        csi500_valid.sort(key=lambda x: x[0]['weight'], reverse=True)
        
        for row, count in csi500_valid:
            selected_stocks.append(row)
            selected_symbols_set.add(row['symbol'])
            if len(selected_stocks) >= 300:
                break
    
    print(f"Final selection count: {len(selected_stocks)}")
    
    if len(selected_stocks) < 300:
        print(f"WARNING: Only found {len(selected_stocks)} stocks with full attendance out of 350 candidates.")
    
    # Create Selected DataFrame
    df_selected_info = pd.DataFrame(selected_stocks)
    selected_symbols = set(df_selected_info['symbol'])
    
    # Filter full_data for only selected stocks
    final_data = full_data[full_data['Stkcd'].isin(selected_symbols)].copy()
    
    # Merge info (optional, but user asked to store "selected stocks AND their daily return data")
    # Usually "store in stock_pool.csv" implies one file with the data.
    # The user might want the daily data with the stock info attached, or just the daily data for the selected stocks.
    # Given "stock_pool.csv" name, it often implies the list of stocks, but user said "selected stocks AND their daily return data... in stock_pool.csv".
    # A single CSV with daily data for 300 stocks is fine.
    # I will keep the daily data structure but maybe add the stock name? 
    # Or just keep Stkcd, Trddt, Dretwd.
    # Let's verify what "store selected stocks and their daily return data" means.
    # Likely a panel data format: Stkcd, Trddt, Dretwd, StockName, Source, Weight...
    # Adding static columns to daily data repeats information but is convenient.
    
    # Let's join the static info.
    # df_selected_info has: con_code, stock_name, weight, source, symbol
    
    # Rename 'symbol' to 'Stkcd' in info to merge
    df_info_merge = df_selected_info[['symbol', 'stock_name', 'source', 'weight']].rename(columns={'symbol': 'Stkcd'})
    
    final_output = pd.merge(final_data, df_info_merge, on='Stkcd', how='left')
    
    # Sort by Date and Code
    final_output = final_output.sort_values(by=['Trddt', 'Stkcd'])
    
    output_path = os.path.join(progressdata_dir, 'stock_pool.csv')
    final_output.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"Saved {len(final_output)} rows to {output_path}")

if __name__ == "__main__":
    main()
