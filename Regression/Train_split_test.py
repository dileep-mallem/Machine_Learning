# Train–test split is a data-splitting technique. 
# It decides which rows of your dataset will be used to train a model
#  and which unseen rows will be used to evaluate it.

#Why do we split the dataset?

# If you train and evaluate a model on exactly the same observations,
#  the evaluation can be misleading.
#  A model may perform very well on examples it has already seen
#  but poorly on new examples. 
# This is called overfitting.

# 2.2 Common Split Ratios

# 80:20 — common starting point: 80% training, 20% test.
# 70:30 — useful when you want a larger test sample.
# 70:15:15 — training, validation, test.
# 60:20:20 — another three-way split when enough data is available.

# A random split shuffles rows before assigning them to subsets.
#  random_state sets the random seed so that the same split can be
#  reproduced when the data and code remain unchanged.


import pandas as pd 
from sklearn.model_selection import train_test_split 

df=pd.read_csv(r"C:\Users\Mr.Dileep Kumar\Desktop\obssession\ML\Regression\house_prices.csv")

# X=input features , y target Column 

X=df[['area','bedroom','age']]
y=df['price']

X_train,X_test,y_train,y_test=train_test_split(X,
                                               y,
                                               test_size=0.2,
                                               random_state=42) # 0.2 -. 20 % for testing ,

print("Training Rows : ",X_train.shape[0])
print("Testing Rows : ",X_test.shape[0])

# Predict using X_test.
# Evaluate predictions against y_test


# Shpaes of splitted Data 
# X_train - 2D ( train rwos , features)
# X_test(2D) (Testing rows , feratures )
# y_train (1D) (traing target values)
# ytest (1D) (testing target values)

print("X train \n",X_train.head(3))
 
#      area  bedroom  age
# 12  1250        2    9
# 4   2100        4    2
# 37  2750        5    1
print("\nX Test \n",X_test.head(3))
#      area  bedroom  age
# 13  2250        4    3
# 39  1780        3    6
# 30  2150        4    1
print("\ny train : \n",y_train[:3])
#  12    200000
# 4     365000
# 37    485000
# Name: price, dtype: int64
print("\ny test \n",y_test[:3])
 
#  13    390000
# 39    295000
# 30    378000
# Name: price, dtype: int64

# Its just divide datinto 4 splits for trainiing and testing , we train using trains and test using test . 
# model.fit(X_train, y_train)
# y_pred = model.predict(X_test)
