import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------
# 1. 讀取 CSV 檔案
# ---------------------------------------------------------
try:
    # 讀取檔案
    df_A = pd.read_csv('data_A.csv')
    df_B = pd.read_csv('data_B.csv')

    # 設定 'Range' 欄位為索引 (這樣 X 軸標籤才會正確)
    # 確保 CSV 裡的第一欄標題是 'Range'
    df_A.set_index('Range', inplace=True)
    df_B.set_index('Range', inplace=True)

    print("成功讀取 CSV 檔案！")
    print("A 圖數據預覽：")
    print(df_A.head())

except FileNotFoundError:
    print("錯誤：找不到檔案。請確認 'data_A.csv' 和 'data_B.csv' 是否在同一個資料夾內。")
    # 為了不讓程式崩潰，這裡建立一個緊急的空 DataFrame (僅供除錯用)
    exit()

# ---------------------------------------------------------
# 2. 設定參數
# ---------------------------------------------------------
# 定義模型名稱 (必須與 CSV 欄位名稱的前綴一致)
models = ['SVM', 'CB', 'AB', 'LGBM', 'XGB', 'DT']

# 取得 X 軸的類別 (從 CSV 的索引抓取)
categories = df_A.index.tolist()

colors = {
    'SVM': '#8cd498',  # 淺綠
    'CB': '#6aa7c9',   # 藍色
    'AB': '#d8acc2',   # 粉紫
    'LGBM': '#8e6bb3', # 紫色
    'XGB': '#f6bb69',  # 橘色
    'DT': '#f25a5a'    # 紅色
}

# ---------------------------------------------------------
# 3. 繪圖函數 (邏輯不變)
# ---------------------------------------------------------
def plot_dual_axis(ax, df, title_label):
    x = np.arange(len(categories))
    width = 0.12  # 長條寬度
    ax2 = ax.twinx()
    
    for i, model in enumerate(models):
        offset = (i - len(models)/2) * width + width/2
        
        # 畫 Bar (讀取欄位 f'{model}_Num')
        if f'{model}_Num' in df.columns:
            ax.bar(x + offset, df[f'{model}_Num'], width, label=f'{model}_Num', 
                   color=colors[model], edgecolor='white', linewidth=0.5)
        
        # 畫 Line (讀取欄位 f'{model}_Line')
        if f'{model}_Line' in df.columns:
            ax2.plot(x, df[f'{model}_Line'], marker='.', markersize=8, linewidth=1.5, 
                     label=model, color=colors[model])

    # 設定軸標籤與刻度
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_xlabel('Prediction Probability', fontsize=12)
    ax.set_ylabel('True Postive Rate', fontsize=12) # 左軸
    ax2.set_ylabel('Sequence Number', fontsize=12)  # 右軸
    
    # 自動計算 Y 軸最大值 (避免圖爆框)
    # 找出所有包含 Num 的欄位最大值
    max_num = df.filter(like='_Num').max().max()
    ax.set_ylim(0, max_num * 1.1) 
    
    ax2.set_ylim(0, 1.5)
    ax2.set_yticks([0, 0.75, 1.5])
    
    # 添加 A/B 標籤
    ax.text(-0.1, 1.05, title_label, transform=ax.transAxes, fontsize=16, 
            fontweight='normal', va='top', ha='right')
    
    # 去除頂部邊框
    ax.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)

# ---------------------------------------------------------
# 4. 執行繪圖
# ---------------------------------------------------------
fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(14, 6))

plot_dual_axis(ax1, df_A, 'A')
plot_dual_axis(ax3, df_B, 'B')

# --- 製作圖例 ---
legend_elements_bar = [Patch(facecolor=colors[m], label=f'{m}_Num') for m in models]
legend_elements_line = [Line2D([0], [0], color=colors[m], marker='o', label=m) for m in models]

# 第一排圖例 (Bar)
leg1 = fig.legend(handles=legend_elements_bar, loc='lower center', bbox_to_anchor=(0.5, 0.98), 
                  ncol=6, frameon=False, fontsize=10)
# 第二排圖例 (Line)
leg2 = fig.legend(handles=legend_elements_line, loc='lower center', bbox_to_anchor=(0.5, 0.94), 
                  ncol=6, frameon=False, fontsize=10)

plt.tight_layout()
plt.subplots_adjust(top=0.88) # 留空間給圖例
plt.show()