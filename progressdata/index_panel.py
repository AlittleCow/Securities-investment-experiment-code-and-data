import pandas as pd
import os

def main():
    # 获取当前脚本所在目录 (progressdata)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 获取原始数据目录 (rawdata)
    base_dir = os.path.dirname(current_dir)
    raw_dir = os.path.join(base_dir, 'rawdata')
    
    print("开始处理数据...")

    # ---------------------------------------------------------
    # 1. 处理指数交易数据 (IDX_Idxtrd)
    # ---------------------------------------------------------
    # 读取两个时段的指数文件
    idx_file1 = os.path.join(raw_dir, 'IDX_Idxtrd_1.csv')
    idx_file2 = os.path.join(raw_dir, 'IDX_Idxtrd_2.csv')
    
    print(f"读取指数文件: {idx_file1} 和 {idx_file2}")
    df_idx1 = pd.read_csv(idx_file1)
    df_idx2 = pd.read_csv(idx_file2)
    
    # 合并数据
    df_idx = pd.concat([df_idx1, df_idx2], ignore_index=True)
    
    # 转换日期格式
    df_idx['Date'] = pd.to_datetime(df_idx['Idxtrd01'])
    
    # 转换指数代码为整数，以便匹配 (1 和 399001)
    df_idx['Indexcd'] = df_idx['Indexcd'].astype(int)
    
    # 提取上证指数 (Indexcd = 1)
    # 注意：原始收益率 Idxtrd08 是百分数形式，需要除以 100
    df_sh = df_idx[df_idx['Indexcd'] == 1].copy()
    df_sh['Ret_SH'] = df_sh['Idxtrd08'] / 100
    df_sh = df_sh[['Date', 'Ret_SH']]
    
    # 提取深证指数 (Indexcd = 399001) (用户提示说是中证指数，但代码399001通常是深证成指，按用户要求字段命名为Ret_SZ)
    # 注意：原始收益率 Idxtrd08 是百分数形式，需要除以 100
    df_sz = df_idx[df_idx['Indexcd'] == 399001].copy()
    df_sz['Ret_SZ'] = df_sz['Idxtrd08'] / 100
    df_sz = df_sz[['Date', 'Ret_SZ']]
    
    print(f"上证指数数据量: {len(df_sh)}, 深证指数数据量: {len(df_sz)}")

    # ---------------------------------------------------------
    # 2. 处理三因子数据 (STK_MKT_THRFACDAY)
    # ---------------------------------------------------------
    factor_file = os.path.join(raw_dir, 'STK_MKT_THRFACDAY.csv')
    print(f"读取三因子文件: {factor_file}")
    df_factors = pd.read_csv(factor_file)
    
    # 筛选 MarkettypeID = P9714
    df_factors = df_factors[df_factors['MarkettypeID'] == 'P9714'].copy()
    
    # 转换日期
    df_factors['Date'] = pd.to_datetime(df_factors['TradingDate'])
    
    # 重命名列
    # RiskPremium1 -> Mkt_RF, SMB1 -> SMB, HML1 -> HML
    # 注意：三因子数据通常已经是小数形式，无需除以100
    df_factors = df_factors.rename(columns={
        'RiskPremium1': 'Mkt_RF',
        'SMB1': 'SMB',
        'HML1': 'HML'
    })
    
    df_factors = df_factors[['Date', 'Mkt_RF', 'SMB', 'HML']]
    print(f"三因子数据量 (P9714): {len(df_factors)}")

    # ---------------------------------------------------------
    # 3. 处理无风险利率数据 (TRDNEW_Nrrate)
    # ---------------------------------------------------------
    rf_file = os.path.join(raw_dir, 'TRDNEW_Nrrate.csv')
    print(f"读取无风险利率文件: {rf_file}")
    df_rf = pd.read_csv(rf_file)
    
    # 转换日期
    df_rf['Date'] = pd.to_datetime(df_rf['Clsdt'])
    
    # 重命名列
    # Nrrdaydt -> r_f
    # 注意：CSMAR的无风险利率通常是百分数形式 (如 0.004 表示 0.004%)，与收益率保持一致需要除以 100
    # 根据数据观察 (0.004079)，除以100后为 0.00004，折合年化约 1.5%，符合常理
    df_rf['r_f'] = df_rf['Nrrdaydt'] / 100
    
    df_rf = df_rf[['Date', 'r_f']]
    print(f"无风险利率数据量: {len(df_rf)}")

    # ---------------------------------------------------------
    # 4. 合并所有数据
    # ---------------------------------------------------------
    # 使用三因子数据的日期作为基准进行合并 (通常因子数据覆盖所有交易日)
    df_merge = pd.merge(df_factors, df_rf, on='Date', how='inner')
    df_merge = pd.merge(df_merge, df_sh, on='Date', how='inner')
    df_merge = pd.merge(df_merge, df_sz, on='Date', how='inner')
    
    # 筛选时间窗口: 2021.12.1 到 2025.12.1
    start_date = pd.to_datetime('2021-12-01')
    end_date = pd.to_datetime('2025-12-01')
    
    mask = (df_merge['Date'] >= start_date) & (df_merge['Date'] <= end_date)
    df_final = df_merge[mask].copy()
    
    # 按日期排序
    df_final = df_final.sort_values(by='Date')
    
    # ---------------------------------------------------------
    # 5. 保存结果
    # ---------------------------------------------------------
    output_path = os.path.join(current_dir, 'index_panel.csv')
    
    # 调整列顺序
    cols = ['Date', 'r_f', 'SMB', 'HML', 'Mkt_RF', 'Ret_SH', 'Ret_SZ']
    df_final = df_final[cols]
    
    df_final.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"处理完成！文件已保存至: {output_path}")
    print(f"最终数据行数: {len(df_final)}")
    print("前5行预览:")
    print(df_final.head())

if __name__ == "__main__":
    main()
