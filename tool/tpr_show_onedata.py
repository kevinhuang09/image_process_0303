import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import os

# ==========================================
# 1. 自動產生測試用的 CSV 檔案 (你有真實檔案後可刪除這區塊)
# ==========================================
csv_content = """Range,SVM_Num,SVM_Line,CB_Num,CB_Line,AB_Num,AB_Line,LGBM_Num,LGBM_Line,XGB_Num,XGB_Line,DT_Num,DT_Line
0.0-0.2,370,0.05,380,0.06,20,0.02,390,0.05,15,0.01,370,0.08
0.2-0.5,20,0.30,25,0.45,400,0.25,10,0.60,400,0.35,10,0.25
0.5-1.0,30,0.70,25,0.85,30,0.60,25,0.90,40,0.65,50,0.45
"""
# 如果檔案不存在，就建立一個假的 data_A.csv 讓你測試
filepath = "../data/mlData/113_standard/60/train_F60.csv"
if not os.path.exists(f"{filepath}"):
    with open(f'{filepath}', 'w') as f:
        f.write(csv_content)
    print("已自動建立測試檔案 data_A.csv")

# ==========================================
# 2. 讀取數據與設定
# ==========================================

# 讀取 CSV
df = pd.read_csv(f'{filepath}')
df.set_index('Range', inplace=True) # 設定第一欄為索引

# 設定模型順序與顏色
models = ['SVM', 'CB', 'AB', 'LGBM', 'XGB', 'DT']
categories = df.index.tolist()

colors = {
    'SVM': '#8cd498', 'CB': '#6aa7c9', 'AB': '#d8acc2',
    'LGBM': '#8e6bb3', 'XGB': '#f6bb69', 'DT': '#f25a5a'
}

# ==========================================
# 3. 繪圖邏輯
# ==========================================
fig, ax = plt.subplots(figsize=(8, 6)) # 只畫一張圖，尺寸調為 8x6

# 設定一些參數
x = np.arange(len(categories))
width = 0.12 # 長條寬度
ax2 = ax.twinx() # 建立右邊的 Y 軸

# 迴圈畫出每個模型的 Bar 和 Line
for i, model in enumerate(models):
    offset = (i - len(models)/2) * width + width/2
    
    # 畫 Bar (左軸)
    if f'{model}_Num' in df.columns:
        ax.bar(x + offset, df[f'{model}_Num'], width, 
               color=colors[model], edgecolor='white', linewidth=0.5)
    
    # 畫 Line (右軸)
    if f'{model}_Line' in df.columns:
        ax2.plot(x, df[f'{model}_Line'], marker='.', markersize=8, linewidth=1.5, 
                 color=colors[model])

# --- 設定 X 軸 ---
ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.set_xlabel('Prediction Probability', fontsize=12)

# --- 設定 Y 軸 (左與右) ---
ax.set_ylabel('True Positive Rate', fontsize=12)
ax2.set_ylabel('Sequence Number', fontsize=12)

# 自動調整 Y 軸高度 (避免圖被切到)
max_num = df.filter(like='_Num').max().max()
ax.set_ylim(0, max_num * 1.15) # 左軸稍微留高一點
ax2.set_ylim(0, 1.5)           # 右軸固定範圍 (可自行調整)
ax2.set_yticks([0, 0.75, 1.5])

# 去除上方邊框
ax.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)

# ==========================================
# 4. 製作圖例 (Legend)
# ==========================================
legend_elements_bar = [Patch(facecolor=colors[m], label=f'{m}_Num') for m in models]
legend_elements_line = [Line2D([0], [0], color=colors[m], marker='o', label=m) for m in models]

# 第一排圖例 (Bars)
leg1 = fig.legend(handles=legend_elements_bar, loc='lower center', 
                  bbox_to_anchor=(0.5, 0.96), ncol=6, frameon=False, fontsize=9)
# 第二排圖例 (Lines)
leg2 = fig.legend(handles=legend_elements_line, loc='lower center', 
                  bbox_to_anchor=(0.5, 0.92), ncol=6, frameon=False, fontsize=9)

plt.tight_layout()
plt.subplots_adjust(top=0.85) # 調整頂部空間給圖例
plt.show()