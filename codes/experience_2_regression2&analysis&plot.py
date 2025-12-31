import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import os

""" 
 进行第二阶段的回归,并且分析与画图对比 
 
 第一个分析： 
 回归以下的方程 
 Mean_Excess_Return=γ_0+γ_1*Beta，若CAPM模型成立，则γ_0应该显著为0，γ_1应该显著等于市场风险溢价收益率的平均值 
 
 
 第二个分析 
 Mean_Excess_Return=γ_0+γ_1*Beta+γ_2*Residual_Variance+γ_3*Beta² 
 若CAPM模型成立，则γ_0应该显著为0，γ_1应该显著等于市场风险溢价收益率的平均值，γ_2应该显著为0，γ_3应该显著为0 
 """

def main():
    # Paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    results_dir = os.path.join(project_root, 'results2')
    
    # Input files
    reg1_csv_path = os.path.join(results_dir, 'regression1_results.csv')
    reg1_summary_path = os.path.join(results_dir, 'regression1_summary.txt')
    
    if not os.path.exists(reg1_csv_path):
        print("Error: Missing regression1_results.csv. Please run experience_2_regression1.py first.")
        return
        
    # Read Market Risk Premium Mean from summary file (or recalculate if needed, but safer to read from source of truth if possible)
    # However, since we computed it in the previous step, let's try to parse it or assume it's stable.
    # To be robust, let's read the first line of the summary file if it exists, or re-calculate.
    # Actually, we can just load the index file again to get Mkt_RF mean, or parse the txt.
    # Let's parse the txt for consistency with reported numbers.
    
    mkt_rf_mean = None
    if os.path.exists(reg1_summary_path):
        with open(reg1_summary_path, 'r', encoding='utf-8') as f:
            for line in f:
                if "Market Risk Premium Mean (Mkt_RF):" in line:
                    try:
                        mkt_rf_mean = float(line.split(":")[1].strip())
                    except:
                        pass
                    break
    
    if mkt_rf_mean is None:
        print("Warning: Could not read Mkt_RF Mean from summary. Loading original data to calculate.")
        # Fallback: Load data
        data_dir = os.path.join(project_root, 'progressdata')
        index_path = os.path.join(data_dir, 'index_panel_monthly.csv')
        df_index = pd.read_csv(index_path)
        # Assuming same time window 2022-12 to 2025-11 used in regression 1
        mask = (df_index['Date'] >= '2022-12') & (df_index['Date'] <= '2025-11')
        mkt_rf_mean = df_index.loc[mask, 'Mkt_RF'].mean()
    
    print(f"Market Risk Premium Mean: {mkt_rf_mean:.6f}")
    
    # Load Regression 1 Results
    df = pd.read_csv(reg1_csv_path)
    
    output_txt_path = os.path.join(results_dir, 'regression2_results.txt')
    
    # Prepare output text
    output_text = f"--- Second Stage Regression Analysis ---\n"
    output_text += f"Theoretical Gamma_1 (Mkt_RF Mean): {mkt_rf_mean:.6f}\n\n"
    
    # ---------------------------------------------------------
    # Analysis 1: Mean_Excess_Return = gamma_0 + gamma_1 * Beta
    # ---------------------------------------------------------
    output_text += "--- Analysis 1: Mean_Excess_Return = gamma_0 + gamma_1 * Beta ---\n"
    
    y = df['Mean_Excess_Return']
    X1 = df['Beta']
    X1_const = sm.add_constant(X1)
    
    model1 = sm.OLS(y, X1_const).fit()
    
    output_text += model1.summary().as_text() + "\n\n"
    
    # Hypothesis Testing for Analysis 1
    gamma_0 = model1.params['const']
    gamma_1 = model1.params['Beta']
    p_gamma_0 = model1.pvalues['const']
    p_gamma_1 = model1.pvalues['Beta']
    
    # Test gamma_1 = Mkt_RF_Mean
    # t_stat = (gamma_1 - mkt_rf_mean) / bse_gamma_1
    bse_gamma_1 = model1.bse['Beta']
    t_test_gamma1 = (gamma_1 - mkt_rf_mean) / bse_gamma_1
    # Degrees of freedom = n - p = 10 - 2 = 8
    from scipy import stats
    p_test_gamma1 = 2 * (1 - stats.t.cdf(abs(t_test_gamma1), df=8))
    
    output_text += "Hypothesis Testing (Analysis 1):\n"
    output_text += f"1. Gamma_0 = 0? (Intercept)\n"
    output_text += f"   Value: {gamma_0:.6f}, p-value: {p_gamma_0:.6f}\n"
    output_text += f"   Result: {'Significant (Reject H0)' if p_gamma_0 < 0.05 else 'Not Significant (Accept H0: Gamma_0=0)'}\n"
    
    output_text += f"2. Gamma_1 = Mkt_RF_Mean ({mkt_rf_mean:.6f})?\n"
    output_text += f"   Value: {gamma_1:.6f}, t-stat: {t_test_gamma1:.6f}, p-value: {p_test_gamma1:.6f}\n"
    output_text += f"   Result: {'Significant Difference (Reject H0)' if p_test_gamma1 < 0.05 else 'No Significant Difference (Accept H0: Gamma_1=Mkt_RF)'}\n\n"
    
    # Plotting Analysis 1
    plt.figure(figsize=(10, 6))
    plt.scatter(df['Beta'], df['Mean_Excess_Return'], label='Portfolios')
    
    # Regression Line
    x_range = np.linspace(df['Beta'].min()*0.9, df['Beta'].max()*1.1, 100)
    y_pred = model1.params['const'] + model1.params['Beta'] * x_range
    plt.plot(x_range, y_pred, 'r-', label=f'Fitted SML: y={gamma_0:.4f}+{gamma_1:.4f}x')
    
    # Theoretical SML Line (Intercept=0, Slope=Mkt_RF_Mean)
    y_theoretical = 0 + mkt_rf_mean * x_range
    plt.plot(x_range, y_theoretical, 'g--', label=f'Theoretical SML: y={mkt_rf_mean:.4f}x')
    
    plt.xlabel('Beta')
    plt.ylabel('Mean Excess Return')
    plt.title('Security Market Line (SML) Test')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plot1_path = os.path.join(results_dir, 'SML_Analysis1.png')
    plt.savefig(plot1_path)
    plt.close()
    print(f"Saved plot to {plot1_path}")

    # ---------------------------------------------------------
    # Analysis 2: Mean_Excess_Return = g0 + g1*Beta + g2*Var + g3*Beta^2
    # ---------------------------------------------------------
    output_text += "--- Analysis 2: Mean_Excess_Return = g0 + g1*Beta + g2*Resid_Var + g3*Beta^2 ---\n"
    
    df['Beta_Sq'] = df['Beta'] ** 2
    
    X2 = df[['Beta', 'Residual_Variance', 'Beta_Sq']]
    X2_const = sm.add_constant(X2)
    
    model2 = sm.OLS(y, X2_const).fit()
    
    output_text += model2.summary().as_text() + "\n\n"
    
    # Hypothesis Testing for Analysis 2
    g0 = model2.params['const']
    g1 = model2.params['Beta']
    g2 = model2.params['Residual_Variance']
    g3 = model2.params['Beta_Sq']
    
    p_g0 = model2.pvalues['const']
    p_g1 = model2.pvalues['Beta']
    p_g2 = model2.pvalues['Residual_Variance']
    p_g3 = model2.pvalues['Beta_Sq']
    
    # Test g1 = Mkt_RF_Mean
    bse_g1 = model2.bse['Beta']
    t_test_g1 = (g1 - mkt_rf_mean) / bse_g1
    # DF = 10 - 4 = 6
    p_test_g1 = 2 * (1 - stats.t.cdf(abs(t_test_g1), df=6))
    
    output_text += "Hypothesis Testing (Analysis 2):\n"
    output_text += f"1. Gamma_0 = 0?\n"
    output_text += f"   Value: {g0:.6f}, p-value: {p_g0:.6f} -> {'Reject H0' if p_g0 < 0.05 else 'Accept H0'}\n"
    
    output_text += f"2. Gamma_1 = Mkt_RF_Mean ({mkt_rf_mean:.6f})?\n"
    output_text += f"   Value: {g1:.6f}, p-value (diff): {p_test_g1:.6f} -> {'Reject H0' if p_test_g1 < 0.05 else 'Accept H0'}\n"
    
    output_text += f"3. Gamma_2 = 0? (Residual Variance)\n"
    output_text += f"   Value: {g2:.6f}, p-value: {p_g2:.6f} -> {'Reject H0' if p_g2 < 0.05 else 'Accept H0'}\n"
    
    output_text += f"4. Gamma_3 = 0? (Non-linearity)\n"
    output_text += f"   Value: {g3:.6f}, p-value: {p_g3:.6f} -> {'Reject H0' if p_g3 < 0.05 else 'Accept H0'}\n"
    
    # Save results to txt
    with open(output_txt_path, 'w', encoding='utf-8') as f:
        f.write(output_text)
    print(f"Saved analysis results to {output_txt_path}")
    
    print("\n--- Analysis Summary ---")
    print(output_text)

if __name__ == "__main__":
    main()
