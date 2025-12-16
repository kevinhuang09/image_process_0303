import sys
import os
# 將 project_root 加入 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import pandas as pd

# 這些原本是用來處理蛋白質序列的，現在可以註解掉或不使用
# from userPackage.Package_Encode import EncodeAllFeatures
# from userPackage.LoadDataset import LoadDataset
# from userPackage.Package_CheckData import CheckData

from MLProcess.PycaretWrapper import PycaretWrapper
from MLProcess.Scoring import Scoring
from MLProcess.Predict import Predict
from MLProcess.DrawPlot import DrawPlot

# ================= 設定路徑與參數 =================
# 這裡設定你要預測的資料路徑 (請準備一個已經是數值特徵的 CSV)
# 假設你的 CSV 已經包含模型需要的特徵，且如果需要算分，也要包含 'y' 欄位
input_csv_path = "../data/mlData/113_standard/60/indp_F60.csv" 

finalModelPath = "../data/finalModel"  # 存放訓練好的模型路徑
mlScorePath = "../data/mlScore/"       # 存放預測結果路徑
paramPath = "../data/param/"           # 參數路徑 (如果需要讀取 cutoff json)

# 如果你的 CSV 包含真實標籤 (Answer)，請指定欄位名稱，通常是 'y' 或 'target'
target_col = 'y' 

modelNameList = ['lightgbm', 'rbfsvm', 'gbc', 'ridge', 'lr', 'lda', 'ada', 'knn', 'nb', 'et', 'rf', 'xgboost', 'gpc',
                 'mlp', 'dt', 'svm', 'qda', 'catboost'] # 需與 finalModelPath 內的模型檔名對應

# ==================================================================================
# 略過部分：原本的蛋白質序列讀取與特徵工程 (LoadDataset, EncodeAllFeatures)
# ==================================================================================
# ldObj = LoadDataset(minSeqLength=5)
# ... (略過讀取 Fasta)
# encodeObj = EncodeAllFeatures()
# ... (略過 Encoding, Normalization, Boruta)
# print("encoding feature done") 
# ==================================================================================

# ================= 讀取資料 (直接讀取 CSV) =================
print(f"Reading data from: {input_csv_path}")
try:
    # 讀取資料，index_col=0 視你的 csv 格式決定是否需要
    dataIndpDf = pd.read_csv(input_csv_path, index_col=0) 
except FileNotFoundError:
    print(f"Error: 找不到檔案 {input_csv_path}")
    sys.exit()

# 檢查是否有 Target Column ('y')
if target_col in dataIndpDf.columns:
    dataIndp_X = dataIndpDf.drop([target_col], axis=1)
    dataIndp_y = dataIndpDf[[target_col]]
    has_answer = True
else:
    dataIndp_X = dataIndpDf
    dataIndp_y = None
    has_answer = False
    print("Warning: 輸入資料中沒有找到標籤欄位 (y)，將只執行預測而不計算分數(Scoring)。")

# ================= 載入模型與預測 =================
pycObj = PycaretWrapper()
# 初始化環境 (雖然不訓練，但有時 Pycaret 需要環境參數)
setupDf = pycObj.doSetup(needTrain=False) 

# 載入訓練好的模型
finalModelList = pycObj.doLoadModel(path=finalModelPath, 
                                    fileNameList=modelNameList, 
                                    b_isFinalizedModel=True)

# 執行預測
# 注意：dataIndp_X 的特徵順序與名稱必須與訓練模型時完全一致
predObjIndp = Predict(dataX=dataIndp_X, modelList=finalModelList)
predVectorListIndp, probVectorListIndp = predObjIndp.doPredict()

# 整理預測結果
predVectorDf = pd.DataFrame(predVectorListIndp, index=modelNameList, columns=dataIndpDf.index).T
probVectorDf = pd.DataFrame(probVectorListIndp, index=modelNameList, columns=dataIndpDf.index).T

# 儲存結果
if not os.path.exists(mlScorePath):
    os.makedirs(mlScorePath)
predVectorDf.to_csv(mlScorePath + 'predVector.csv')
probVectorDf.to_csv(mlScorePath + 'probVector.csv')
print("Prediction done. Results saved.")

# ================= 計算分數 (Scoring) =================
# 只有在有真實標籤 (y) 的情況下才能執行
def doScoring(predVectorListIndp, probVectorListIndp, dataIndp_y, modelNameList, finalModelList):
    scoreObjIndp = Scoring(predVectorList=predVectorListIndp, probVectorList=probVectorListIndp,
                           answerDf=dataIndp_y, modelNameList=modelNameList)
    
    # 嘗試讀取最佳 Cutoff，如果沒有則使用預設
    cutoffFile = f'{paramPath}/bestCutoff1.json'
    if os.path.exists(cutoffFile):
        bestPredVectorListIndp = scoreObjIndp.loadCutoff(cutoffFile)
    else:
        print("Warning: Cutoff json not found, using default 0.5 or optimize locally.")
        # 如果沒有舊的 cutoff 檔，你可以選擇不跑這行，或者現場最佳化
        # bestPredVectorListIndp = scoreObjIndp.optimizeMcc(...)
    
    # 計算分數
    scoreDfIndp = scoreObjIndp.doScoring(b_optimizedMcc=True, sortColumn='mcc',
                                         path=mlScorePath + 'singleModelScore.csv')

    # 繪製 ROC 曲線
    drawObj = DrawPlot(answerDf=dataIndp_y, modelList=finalModelList, modelNameList=modelNameList,
                       predArrList=predVectorListIndp, probArrList=probVectorListIndp)
    
    aucDf = drawObj.drawROC(colorList=None, title=False, titleName='Receiver Operating Characteristic', setDpi=True,
                            legendSize=11, labelSize=20, save=True, saveLoc=mlScorePath + 'singleModelIndeROC.png',
                            show=True,
                            dpi=300, figSize=(12, 9), topNum=5)
    return scoreDfIndp

if has_answer:
    try:
        scoreDfIndp = doScoring(predVectorListIndp, probVectorListIndp, dataIndp_y, modelNameList, finalModelList)
        print("Scoring done.")
    except Exception as e:
        print(f"Scoring failed: {e}")
else:
    print("Skipping Scoring step (No ground truth labels provided).")