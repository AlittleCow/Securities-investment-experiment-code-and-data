import tushare as ts
import pandas as pd
import os

# Initialize Tushare
token = "7d976276377f0522f937a81c5280194d9a7c2dba976f7a203b4105ed"
ts.set_token(token)
pro = ts.pro_api()

def get_candidate_pool():
    print("Fetching latest HS300 components...")
    # Get latest HS300 components
    # Using a recent date. Since today is 2025-12-30, we fetch the latest available.
    # We can fetch for a specific recent month.
    df_hs300 = pro.index_weight(index_code='399300.SZ', start_date='20251201', end_date='20251231')
    
    if df_hs300.empty:
        # Fallback to previous month if current month has no data yet
        df_hs300 = pro.index_weight(index_code='399300.SZ', start_date='20251101', end_date='20251130')
        
    # Get the latest date available in the dataframe
    latest_date = df_hs300['trade_date'].max()
    hs300_latest = df_hs300[df_hs300['trade_date'] == latest_date].copy()
    
    print(f"Latest HS300 date: {latest_date}, Count: {len(hs300_latest)}")
    
    # Get 2021 CSI 500 (assuming '中证指数' refers to CSI 500, 000905.SH / 399905.SZ)
    # The user asked for "2021的中证指数". We'll use 2021-12-31 weights.
    print("Fetching 2021 CSI 500 components...")
    # CSI 500 code in tushare can be 000905.SH or 399905.SZ. Let's try 000905.SH first.
    # Note: index_weight usually takes the index code.
    df_csi2021 = pro.index_weight(index_code='000905.SH', start_date='20211201', end_date='20211231')
    
    if df_csi2021.empty:
        # Try 399905.SZ if SH returns empty
        df_csi2021 = pro.index_weight(index_code='399905.SZ', start_date='20211201', end_date='20211231')

    # Get the latest date in 2021
    date_2021 = df_csi2021['trade_date'].max()
    csi_2021 = df_csi2021[df_csi2021['trade_date'] == date_2021].copy()
    
    print(f"2021 CSI 500 date: {date_2021}, Count: {len(csi_2021)}")
    
    # Sort by weight descending
    csi_2021 = csi_2021.sort_values(by='weight', ascending=False)
    
    # Filter: Top 50 not in latest HS300
    # User requested more candidates to ensure we can filter for full attendance later.
    # Currently we only got 296 valid ones with 50 extras.
    # Let's increase the extra pool significantly, e.g., to 100 or 150.
    EXTRA_COUNT = 150
    
    hs300_codes = set(hs300_latest['con_code'])
    
    selected_extra = []
    count = 0
    for _, row in csi_2021.iterrows():
        if count >= EXTRA_COUNT:
            break
        if row['con_code'] not in hs300_codes:
            selected_extra.append(row)
            count += 1
            
    df_extra = pd.DataFrame(selected_extra)
    print(f"Selected {len(df_extra)} extra stocks from 2021 CSI 500.")
    
    # Combine
    # We want a pool. Let's keep con_code and maybe weight (though weights are from different dates)
    # The user just wants a "备选池" (Candidate Pool).
    # We'll save con_code and source.
    
    # Fetch stock names
    all_codes = list(set(hs300_latest['con_code']).union(set(df_extra['con_code'])))
    # Split into chunks if too many, but 350 is fine for one call usually (limit is often 100-1000)
    # Tushare stock_basic usually returns all if no list provided, or takes a list.
    # Let's try fetching all active stocks and merging, or just passing the list.
    print(f"Fetching names for {len(all_codes)} stocks...")
    
    # Join codes
    df_names_list = []
    # Tushare limits might apply, let's chunk it just in case, though 350 is small.
    chunk_size = 50
    for i in range(0, len(all_codes), chunk_size):
        chunk = all_codes[i:i+chunk_size]
        df_name_chunk = pro.stock_basic(ts_code=','.join(chunk), fields='ts_code,name')
        df_names_list.append(df_name_chunk)
        
    df_names = pd.concat(df_names_list)
    name_map = dict(zip(df_names['ts_code'], df_names['name']))
    
    hs300_latest['stock_name'] = hs300_latest['con_code'].map(name_map)
    df_extra['stock_name'] = df_extra['con_code'].map(name_map)
    
    pool_hs300 = hs300_latest[['con_code', 'stock_name', 'weight']].copy()
    pool_hs300['source'] = 'HS300_Latest'
    
    pool_extra = df_extra[['con_code', 'stock_name', 'weight']].copy()
    pool_extra['source'] = 'CSI500_2021_Top50' # Keep label or update? Let's keep it simple or make it generic.
    # To be accurate, let's update it to reflect it's from CSI500 but more than top 50.
    pool_extra['source'] = 'CSI500_2021_Extra'
    
    final_pool = pd.concat([pool_hs300, pool_extra], ignore_index=True)
    
    output_path = os.path.join(os.path.dirname(__file__), 'candidate_pool.csv')
    final_pool.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"Saved candidate pool to {output_path}")

if __name__ == "__main__":
    get_candidate_pool()


