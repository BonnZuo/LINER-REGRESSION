import os
import cv2
import numpy as np

def load_image_folder(folder_path, label, img_size=(32,32)):
    X = []
    y = []
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, img_size)
        img = img / 255.0
        X.append(img.flatten())
        y.append(label)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

def load_train_val(data_dir="data", img_size=(32,32)):
    train_cat = os.path.join(data_dir, "train", "cat")
    train_dog = os.path.join(data_dir, "train", "dog")
    X_train_cat, y_train_cat = load_image_folder(train_cat, 0, img_size)
    X_train_dog, y_train_dog = load_image_folder(train_dog, 1, img_size)

    val_cat = os.path.join(data_dir, "val", "cat")
    val_dog = os.path.join(data_dir, "val", "dog")
    X_val_cat, y_val_cat = load_image_folder(val_cat, 0, img_size)
    X_val_dog, y_val_dog = load_image_folder(val_dog, 1, img_size)

    X_train = np.vstack((X_train_cat, X_train_dog))
    y_train = np.hstack((y_train_cat, y_train_dog))
    X_val = np.vstack((X_val_cat, X_val_dog))
    y_val = np.hstack((y_val_cat, y_val_dog))

    print(f"训练集: {X_train.shape} | 验证集: {X_val.shape}")
    return X_train, X_val, y_train, y_val

def add_bias(X):
    return np.hstack([np.ones((X.shape[0], 1)), X])

def polynomial_expansion_2nd(X):
    bias = X[:,0:1]
    fea = X[:,1:]
    fea_2 = fea ** 2
    return np.hstack([bias, fea, fea_2])