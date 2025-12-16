store = []
with open("data1.txt", 'r', encoding = "utf-8") as file:
    for line in file:
        store.append(line.strip())

s1 = store[0]
# print(s1)
s = list(map(str, s1.split()))
print(s)

store = []
with open("data2.txt", 'r', encoding = "utf-8") as file:
    for line in file:
        store.append(line.strip())

s1 = store[0]
# print(s1)
p = list(map(str, s1.split()))
print(p)
ins = []
inp = []
same = []
for i in s:
    if i in p:
        same.append(i)
    else:
        ins.append(i)
for i in p:
    if i not in s:
        inp.append(i)
print(f"ins")
print(ins)
print(f"inp")
print(inp)
print(f"same")
print(same)

import matplotlib.pyplot as plt
from matplotlib_venn import venn2

# 1. 這裡填入您的兩個 List (範例資料)
list_a = ['A', 'B', 'C', 'D', 'E']
list_b = ['D', 'E', 'F', 'G']

# 2. 將 List 轉換為 Set
set_a = set(s)
set_b = set(p)

# 3. 設定畫布
plt.figure(figsize=(8, 8))

# 4. 繪製兩個圓的韋恩圖
# set_labels 設定圓圈名稱
# venn2 會自動計算 A-B, B-A, 以及 A∩B (交集) 的數量
v = venn2([set_a, set_b], set_labels=('113', '112'))

# 5. 設定標題
plt.title("Venn Diagram of Two Lists")

# 6. 顯示圖片
plt.show()

# --- 額外功能：如果您想在 Console 印出交集的具體內容 ---
intersection = set_a & set_b
print(f"交集的元素內容: {intersection}")