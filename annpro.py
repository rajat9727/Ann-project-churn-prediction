import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
import pickle
import datetime
data=pd.read_csv("/Users/apple/Desktop/.venv/Churn_Modelling.csv")
print(data.head())
#drop irrelevant columns 
data=data.drop(['RowNumber','CustomerId','Surname'],axis=1)
print(data.head())
#encode categorical variable
label_encoder_gender=LabelEncoder()
data['Gender']=label_encoder_gender.fit_transform(data['Gender'])
print(data.head())
#one hot encoding geography column
from sklearn.preprocessing import OneHotEncoder
onehot_encoder=OneHotEncoder() 
geo_encoder=onehot_encoder.fit_transform(data[['Geography']])
#print(geo_encoder)
print(onehot_encoder.get_feature_names_out(['Geography']))
#print(geo_encoder.toarray())
geo_encoder_df=pd.DataFrame(geo_encoder.toarray(),columns=onehot_encoder.get_feature_names_out(['Geography']))
print(geo_encoder_df)
#combine one hot encoded column with original data
data=pd.concat([data.drop('Geography',axis=1),geo_encoder_df],axis=1)
print(data.head()) 
#save the encoders and scaler
with open('label_encoder_gender.pkl','wb') as file:
  pickle.dump(label_encoder_gender,file)
with open('onehot_encoder.pkl','wb') as file:
  pickle.dump(onehot_encoder,file)
#divide the dataset into independent and dependent features
x=data.drop('Exited',axis=1)
y=data['Exited']
#split the data in training and testing sets
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)
with open('scaler.pkl','wb') as file:
  pickle.dump(scaler,file)
print("before tensorflow")
import tensorflow as tf
print("TENSORFLOW IMPORTED")
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping,TensorBoard
#build ANN model
model=Sequential([ 
    Dense(64,activation='relu',input_shape=(x_train.shape[1],)), #hiddenlayer1 connected with input layer
    Dense(32,activation='relu'), #hidden layer 2
    Dense(1,activation='sigmoid')   #output layer
])
model.summary()
import tensorflow
opt=tensorflow.keras.optimizers.Adam(learning_rate=0.01)
tensorflow.keras.losses.BinaryCrossentropy()
#compile the model
model.compile(optimizer=opt,loss="binary_crossentropy",metrics=['accuracy'])
#set up the tensorboard
log_dir="logs/fit" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorflow_callback=TensorBoard(log_dir=log_dir,histogram_freq=1)
#setting up early stopping
Early_stopping_callback=EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True)
#train the model
history=model.fit(
    x_train,y_train,validation_data=(x_test,y_test),epochs=100,
    callbacks=[tensorflow_callback,Early_stopping_callback]
)
model.save('model.h5')
