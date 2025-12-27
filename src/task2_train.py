import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import os
import numpy as np

from task2_dataset import CUB200Dataset, get_transforms
from task2_model import MyResNet

BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 90
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = '../data'
MODEL_DIR = '../models'
RESULTS_DIR = '../results'


def mixup_data(x, y, alpha=1.0, use_cuda=True):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)



def main():
    print(f"当前使用设备: {DEVICE}")

    # 数据准备
    print("正在加载数据集...")
    full_train_dataset = CUB200Dataset(
        root_dir=os.path.join(DATA_DIR, 'train'), 
        mode='train', 
        transform=get_transforms('train')
    )
    
    train_size = int(0.8 * len(full_train_dataset))
    val_size = len(full_train_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_train_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    test_dataset = CUB200Dataset(
        root_dir=os.path.join(DATA_DIR, 'val'), 
        mode='val', 
        transform=get_transforms('val')
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # 模型初始化
    model = MyResNet(num_classes=200).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    # 训练循环
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}

    print(f"开始训练 (共 {NUM_EPOCHS} 轮)...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
        # 设定 alpha=0.2 或 0.4 比较适合 CUB
            images, targets_a, targets_b, lam = mixup_data(images, labels, alpha=0.4)
            
            outputs = model(images)
            loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if (i+1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_train_loss = running_loss / len(train_loader)
        avg_train_acc = 100 * train_correct / train_total # 计算本轮训练集Acc
        
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)

        # 验证
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = 100 * correct / total
        history['val_acc'].append(val_acc)

        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        # 打印详细信息
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] 结束. LR: {current_lr:.6f}")
        print(f"Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'best_model_task2.pth'))
            print(">>> 验证集新高分，模型已保存")

    print(f"训练结束，最佳验证集准确率: {best_acc:.2f}%")

    # 最终测试
    print("\n正在进行最终测试...")
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'best_model_task2.pth')))
    model.eval()
    
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_acc = 100 * correct / total
    print(f"最终测试集准确率: {test_acc:.2f}%")

    # 绘制曲线
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'])
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    
    plt.subplot(1, 3, 2)
    plt.plot(history['train_acc'], color='green')
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')

    plt.subplot(1, 3, 3)
    plt.plot(history['val_acc'], color='orange')
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'task2_training_curve.png'))
    print("训练曲线已保存至 results/task2_training_curve.png")


if __name__ == '__main__':
    main()