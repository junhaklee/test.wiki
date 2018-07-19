import numpy as np
import skimage.data from pandas import Series, DataFrame
import pandas as pd
import matplotlib.pyplot as plt from matplotlib.image 
import imread from sklearn.model_selection 
import train_test_split
import os from skimage.transform import resize
import time as time


start_time = time.time()

#%matplotlib inline

image_names_rawdata = os.listdir('101_ObjectCategories/101_ObjectCategories')

image_cnt = 0
label_cnt = 0
X_rawdata = []
Y_rawdata = []
label_info = DataFrame(columns = ['Number','Label'])


for class_name in image_names_rawdata:
    image_name_list = os.listdir('101_ObjectCategories/101_ObjectCategories/'+class_name)
    label_cnt = label_cnt + 1
    label_info_tmp = DataFrame([[label_cnt,image_names_rawdata[label_cnt-2]]],columns = ['Number','Label'])
    label_info = pd.concat([label_info, label_info_tmp], axis=0)
    image_cnt += len(image_name_list)
    for image_name in image_name_list:
        X_rawdata_tmp = imread('101_ObjectCategories/101_ObjectCategories/'+class_name +'/'+ image_name)
        X_rawdata.append(resize(X_rawdata_tmp,(50,50,3)))
        Y_rawdata.append(label_cnt)
		

X_rawdata_np = np.array(X_rawdata).reshape(image_cnt,50,50,3)
Y_rawdata_np = np.array(Y_rawdata)
X_train, X_test, y_train, y_test = train_test_split(X_rawdata_np,Y_rawdata_np, test_size = 0.3)

X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

X_train /= X_train.max()
X_test /= X_test.max()

Y_train = pd.get_dummies(y_train).values
Y_test = pd.get_dummies(y_test).values

datah_time = time.time()

from keras.models import Sequential
from keras.layers.core import Flatten, Dense #Affine Layer
from keras.layers.convolutional import Conv2D, MaxPooling2D

model = Sequential()

model.add(Conv2D(20, input_shape=(50,50,3),kernel_size =(5,5), padding='same', activation='relu'))
model.add(MaxPooling2D(pool_size = (2,2),strides=(2,2)))
model.add(Conv2D(20, input_shape=(50,50,3),kernel_size = 5, padding='same', activation='relu'))
model.add(MaxPooling2D(pool_size = (2,2)))

#출력준비
model.add(Flatten())
model.add(Dense(50,activation='relu'))

#출력
model.add(Dense(102, activation='softmax'))

model.compile(
    loss='categorical_crossentropy', optimizer='adam',
    metrics=['accuracy']
)

history = model.fit(
    X_train, Y_train, batch_size=100, epochs=1000, validation_split = 0.2)
	
score = model.evaluate(X_test, Y_test)
print('Loss: {:.3f}, Acc, :{:.2%}'.format(*score))

end_time = time.time()

print("--- %s seconds ---" %(end_time - start_time))
print("--- %s seconds ---" %(end_time - datah_time))
print("--- %s seconds ---" %(datah_time - start_time))
