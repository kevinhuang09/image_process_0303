import matplotlib.pyplot as plt
from matplotlib_venn import venn2

# ==========================================
# 1. 讀取並處理 113 年資料 (List s)
# ==========================================
store = []
try:
    with open("data1.txt", 'r', encoding="utf-8") as file:
        for line in file:
            store.append(line.strip())
    s1 = store[0]
    s_raw = list(map(str, s1.split())) # 原始資料
except FileNotFoundError:
    print("找不到 data1.txt，請確認檔案路徑。使用測試資料代替。")
    s_raw = ['v34_1', 'v35_1', 'v36_1', 'v38_1', 'v40_1'] # 測試用

# ---【關鍵修改】資料轉換邏輯 ---
s = []
for item in s_raw:
    # 檢查是否符合 v數字_1 的格式
    if item.startswith('v') and '_' in item:
        try:
            # 將字串拆解，例如 v38_1 -> prefix='v38', suffix='1'
            parts = item.split('_')
            prefix_part = parts[0] # v38
            suffix_part = parts[1] # 1
            
            # 取出數字部分 '38' -> 38
            num_val = int(prefix_part[1:])
            
            # 執行邏輯：大於等於 36 則減 1
            if num_val >= 36:
                num_val -= 1
            
            # 組裝回去 -> v37_1
            new_item = f"v{num_val}_{suffix_part}"
            s.append(new_item)
        except ValueError:
            # 如果格式無法轉換數字，就保留原樣
            s.append(item)
    else:
        s.append(item)

print(f"處理後的 113年 (s): {s}")


# ==========================================
# 2. 讀取 112 年資料 (List p)
# ==========================================
store = []
try:
    with open("data2.txt", 'r', encoding="utf-8") as file:
        for line in file:
            store.append(line.strip())
    s1 = store[0]
    p = list(map(str, s1.split()))
except FileNotFoundError:
    print("找不到 data2.txt，請確認檔案路徑。使用測試資料代替。")
    p = ['v34_1', 'v35_1', 'v37_1', 'A', 'B'] # 測試用

print(f"112年 (p): {p}")


# ==========================================
# 3. 計算各自與交集 (手動計算區)
# ==========================================
ins = []   # Only s (113)
inp = []   # Only p (112)
same = []  # Intersection

# 使用轉換後的 s 進行比對
for i in s:
    if i in p:
        same.append(i)
    else:
        ins.append(i)

for i in p:
    if i not in s:
        inp.append(i)

print("-" * 20)
print(f"ins (Only 113): {ins}")
print(f"inp (Only 112): {inp}")
print(f"same (Intersection): {same}")
print("-" * 20)


# ==========================================
# 4. 繪製韋恩圖 (將圓圈標籤移入圓內)
# ==========================================

# 將 List 轉換為 Set 以供繪圖使用
set_s = set(s)
set_p = set(p)

# 設定畫布
plt.figure(figsize=(8, 8))

# 繪製兩個圓的韋恩圖
# 關鍵：將 set_labels 設為空字串，以隱藏圓圈旁的原標籤
v = venn2([set_s, set_p], set_labels=('', '')) 

# 定義文字大小 (可以依需求調整)
SUBSET_SIZE = 16 # 圓圈內數字標籤大小
TITLE_SIZE = 18
INTERNAL_LABEL_SIZE = 18 # 圓圈內 '113 Year'/'112 Year' 標籤大小

# 自定義標籤內容 (顯示數量與名稱)
try:
    # 10: Only 113
    label_10 = v.get_label_by_id('10')
    label_10.set_text(f"Only 113\n{len(set_s - set_p)}")
    label_10.set_fontsize(SUBSET_SIZE)

    # 01: Only 112
    label_01 = v.get_label_by_id('01')
    label_01.set_text(f"Only 112\n{len(set_p - set_s)}")
    label_01.set_fontsize(SUBSET_SIZE)

    # 11: Intersection
    label_11 = v.get_label_by_id('11')
    label_11.set_text(f"Intersection\n{len(set_s & set_p)}")
    label_11.set_fontsize(SUBSET_SIZE)
except AttributeError:
    pass

# ---【關鍵修改】手動在圓圈內部添加文字標籤，位置往中間靠攏 ---

# 圓 A (113 Year)
plt.text(-0.55, 0.25, '113 Year', # X 軸從 -0.75 改為 -0.55 (往右移)
         fontsize=INTERNAL_LABEL_SIZE,
         ha='center',
         va='center',
         color='black',
         fontweight='bold') 

# 圓 B (112 Year)
plt.text(0.55, 0.25, '112 Year', # X 軸從 0.75 改為 0.55 (往左移)
         fontsize=INTERNAL_LABEL_SIZE,
         ha='center',
         va='center',
         color='black',
         fontweight='bold')


plt.title("Comparison between 113 and 112", fontsize=TITLE_SIZE)
plt.show()
