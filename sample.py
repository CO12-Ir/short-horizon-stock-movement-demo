import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import talib
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap

import requests
import akshare as ak

def get_stock_kline(symbol: str, start_date: str = "20200301", end_date: str = "20250301", adjust: str = "hfq"):
    """
    symbol: 股票代码，如 '002125'
    start_date / end_date: 查询区间
    adjust: 'hfq'（后复权），'qfq'（前复权），'none'（不复权）
    """
    if symbol.startswith("6"):
        market = "1"  # 上交所
    else:
        market = "0"  # 深交所

    adjust_map = {
        "none": "normal",
        "qfq": "qfq",
        "hfq": "hfq"
    }

    url = f"http://push2his.eastmoney.com/api/qt/stock/kline/get"

    params = {
        "secid": f"{market}.{symbol}",
        "fields1": "f1,f2,f3,f4,f5,f6",     # 必须字段，不用改
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",  # K线字段
        "klt": "101",   # 101 表示日线（5=5分钟，60=60分钟，102=周线，103=月线）
        "fqt": {"none": 0, "qfq": 1, "hfq": 2}[adjust],
        "beg": start_date,
        "end": end_date
    }

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(url, params=params, headers=headers)
    data = response.json()

    if "data" not in data or data["data"] is None:
        print("未能获取数据，可能是代码错误或网络问题")
        return None

    raw = data["data"]["klines"]
    df = pd.DataFrame([line.split(",") for line in raw], columns=[
        "日期", "开盘", "收盘", "最高", "最低", "成交量", "成交额", "振幅", "涨跌幅", "涨跌额", "换手率"
    ])
    return df



def getModel(numS):
    #1.Get data & Normalization
    df = get_stock_kline(symbol=numS, start_date="20200301", end_date=today_full, adjust="hfq")
    print(df.head())
    if df.empty:
        print(f"No Data!")
        return None,-1 

    #2.Calculating features
    df['成交量'] = pd.to_numeric(df['成交量'].str.replace(",", ""), errors="coerce")
    df['最高'] = pd.to_numeric(df['最高'].str.replace(",", ""), errors="coerce")
    df['收盘'] = pd.to_numeric(df['收盘'].str.replace(",", ""), errors="coerce")
    df['换手率'] = pd.to_numeric(df['换手率'].str.replace(",", ""), errors="coerce")
    df['开盘'] = pd.to_numeric(df['开盘'].str.replace(",", ""), errors="coerce")
    df['next_high'] = df['最高'].shift(-1)
    df['昨收'] = df['收盘'].shift(1)
    df['MA5'] = talib.SMA(df['收盘'], timeperiod=5) # 计算 5 日均线
    df['RSI'] = talib.RSI(df['收盘'], timeperiod=14) # 计算 RSI
    df['upper'], df['middle'], df['lower'] = talib.BBANDS(df['收盘'], timeperiod=20) # 计算布林带
    
    df['Volume_Change'] = df['成交量'].pct_change() # 计算成交量变化率
    df2 = df
    df = df[:-1]
    df = df[1:]

    # 3.Choosing features for model
    features = ['开盘', '昨收', '成交量', '最高', 'MA5', '换手率', 'RSI', 'upper', 'lower', 'Volume_Change']
    df['涨跌'] = df.apply(lambda row: "涨" if (row['next_high'] - row['最高']) / row['最高'] > 0.01 else "跌", axis=1)
    X = df[features]
    y = df['涨跌'].map({'涨': 1, '跌': 0})  # 转换成 0 / 1

    # 4.Splitting the training and test sets
    '''
    #----Method 1 Random splitting
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    '''
    #----Method 2 Time splitting
    split_index = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_index],X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index],y.iloc[split_index:]


    # 5. Adjusting the training data
    smote = SMOTE(random_state=42)
    X_train = X_train.dropna()
    y_train = y_train[X_train.index]  # 确保标签和数据对齐
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

    # 6. Modeling
    #RandomForest, XGBoost, etc..
    clf = XGBClassifier(n_estimators=300, learning_rate = 0.05, max_depth = 7, random_state=42)
    clf.fit(X_train_balanced, y_train_balanced)

    #7. Evaluation
    # accuracy, recall, precision... RMSE(Root Mean Square Error)
    y_pred = clf.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))

    # 8. Prediction
    latest_data = df2[features].iloc[-1:] # 取最后一天的特征数据
    latest_prediction = clf.predict(latest_data)     # 让模型预测最后一天的涨跌
    probabilitiesNew = clf.predict_proba(latest_data)
    
    # 9. Print the results
    print("Stock Code：",numS)
    print("Today is:", df2['日期'].iloc[-1])
    print("Tomorrow will: ", "Rise" if latest_prediction[0] == 1 else "Fall")
    latest_data['涨概率'] = probabilitiesNew[:, 1]
    print("明天涨的概率：",latest_data["涨概率"].iloc[-1])

    # 10. Interpretation
    explainer = shap.Explainer(clf, X_train)
    shap_values = explainer(X_test)
    shap.summary_plot(shap_values, X_test)  # 整体特征影响力
    shap.plots.waterfall(shap_values[0])    # 单个样本的预测解释

    return clf,latest_data["涨概率"].iloc[-1]


today_full = datetime.today().strftime("%Y%m%d")

#code = input("Input your stock code:")
#m = getModel(code)


# 获取所有 A 股股票代码
stock_list = ak.stock_zh_a_spot_em()[['代码', '名称']]

num = int(input("随机抽取多少股票？"))
# 从中随机抽取用户输入只的股票
random_stocks = stock_list.sample(num).reset_index(drop=True)

print("抽中的股票:")
print(random_stocks)

# 存储预测结果的列表
predictions_list = []
print("请稍等……")
for st, name in zip(random_stocks["代码"], random_stocks["名称"]):
    clfList = getModel(st)  # 训练并预测
    # 存入列表
    predictions_list.append((st, name, clfList[1]))  # (股票代码, 涨概率)

# 转换为 DataFrame
df_predictions = pd.DataFrame(predictions_list, columns=['股票代码',"股票名称", '明日涨概率'])

# 按涨概率从高到低排序
df_predictions = df_predictions.sort_values(by='明日涨概率', ascending=False)

# 显示排序后的结果
print("\n明日涨概率最高的股票（从高到低）:")
print(df_predictions.to_string(index=False))

i = input()