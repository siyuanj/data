import os
import torch
import numpy as np
from sklearn import svm
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def load_data(root_dir, selected_classes):
    """加载特征向量数据"""
    features = []
    labels = []
    class_to_idx = {cls_name: i for i, cls_name in enumerate(selected_classes)}
    
    for cls_name in selected_classes:
        class_dir = os.path.join(root_dir, cls_name)
        if not os.path.isdir(class_dir):
            continue
            
        # 遍历该类下的所有文件
        for file_name in os.listdir(class_dir):
            # 只处理 .pt 文件 (特征向量) 
            if file_name.endswith('.pt'):
                file_path = os.path.join(class_dir, file_name)
                feature_tensor = torch.load(file_path, map_location='cpu')
                feature_np = feature_tensor.numpy().flatten()
                features.append(feature_np)
                labels.append(class_to_idx[cls_name])
                
    return np.array(features), np.array(labels)

# --- 主程序逻辑 ---
# 1. 设定路径和要选取的10个类
selected_classes = [
    '001.Black_footed_Albatross', '002.Laysan_Albatross', '003.Sooty_Albatross',
    '004.Groove_billed_Ani', '005.Crested_Auklet', '006.Least_Auklet',
    '007.Parakeet_Auklet', '008.Rhinoceros_Auklet', '009.Brewer_Blackbird',
    '010.Red_winged_Blackbird'
]


# 2. 加载数据 
print("正在加载训练数据...")
X_train, y_train = load_data('../data/train', selected_classes)
print(f"训练集维度: {X_train.shape}")

print("正在加载测试数据...")
X_test, y_test = load_data('../data/val', selected_classes)


clf = svm.SVC(kernel='linear', C=1.0)

# 3. 在训练集上训练并在测试集评估
print("\n训练集上训练")
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"测试集准确率: {acc * 100:.2f}%")

print("\n混淆矩阵")
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
short_labels = [label[:3] for label in selected_classes]
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=short_labels)

# 4. 绘制混淆矩阵图
# cmap=plt.cm.Blues 使用蓝色渐变，颜色越深表示数值越大
disp.plot(cmap=plt.cm.Blues, xticks_rotation='vertical') 

plt.title("Confusion Matrix (SVM - Linear)")
plt.tight_layout()
plt.savefig('../results/confusion_matrix.png', dpi=300)
print("混淆矩阵已保存至 results/confusion_matrix.png")