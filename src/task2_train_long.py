import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import os

# 引入你自己写的模块
from task2_dataset import CUB200Dataset, get_transforms
from task2_model import MyResNet

# --- 配置参数 ---
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 120  # 增加到 120 轮
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = '../data'
MODEL_DIR = '../models'
RESULTS_DIR = '../results'
SAVE_PATH = os.path.join(MODEL_DIR, 'best_model_task2_long.pth') # 使用新的文件名，不覆盖原有的

def evaluate(model, loader, device):
    """辅助函数：计算给定 DataLoader 的准确率"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

def main():
    print(f"当前使用设备: {DEVICE}")

    # 1. 数据准备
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

    # 测试集 (用于观察，不参与训练决策)
    test_dataset = CUB200Dataset(
        root_dir=os.path.join(DATA_DIR, 'val'), 
        mode='val', 
        transform=get_transforms('val')
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # 2. 模型初始化
    model = MyResNet(num_classes=200).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)   
 
    # 使用余弦退火策略
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
    
    # 3. 训练循环
    best_val_acc = 0.0
    
    # 记录历史数据
    history = {
        'train_loss': [], 
        'train_acc': [], 
        'val_acc': [],
        'test_acc_monitor': [] # 专门用于记录后期的测试集表现
    } 

    print(f"开始长训练 (共 {NUM_EPOCHS} 轮)...")
    
    for epoch in range(NUM_EPOCHS):
        # === 训练阶段 ===
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            
            # 计算训练集准确率
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
        avg_train_loss = running_loss / len(train_loader)
        avg_train_acc = 100 * train_correct / train_total
        
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)

        # === 验证阶段 (用于选择模型) ===
        val_acc = evaluate(model, val_loader, DEVICE)
        history['val_acc'].append(val_acc)

        # === 探究性测试阶段 (Epoch > 80) ===
        # 只要参数更新了（每轮都会更新），我们就测一下测试集
        # 注意：这个 test_acc 仅用于记录和画图，不影响 best_acc 的判断
        current_test_acc = 0.0
        if (epoch + 1) > 80:
            current_test_acc = evaluate(model, test_loader, DEVICE)
            history['test_acc_monitor'].append(current_test_acc)
        else:
            history['test_acc_monitor'].append(None) # 前期填 None 占位

        # 更新学习率
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        # 打印详细信息
        log_msg = f"Epoch [{epoch+1}/{NUM_EPOCHS}] | Loss: {avg_train_loss:.4f} | Train: {avg_train_acc:.2f}% | Val: {val_acc:.2f}%"
        if (epoch + 1) > 80:
            log_msg += f" | Test(Monitor): {current_test_acc:.2f}%"
        print(log_msg)

        # 保存最佳模型 (依然只依据验证集)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f">>> 发现新高分 (Val: {val_acc:.2f}%)，模型已保存至 {SAVE_PATH}！")

    print(f"训练结束，最佳验证集准确率: {best_val_acc:.2f}%")

    # 4. 绘制曲线
    plt.figure(figsize=(12, 10))
    
    # 子图1: Loss
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.grid(True)

    # 子图2: Train & Val Accuracy
    plt.subplot(2, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc', color='green')
    plt.plot(history['val_acc'], label='Val Acc', color='orange')
    plt.title('Train vs Val Accuracy')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)

    # 子图3: 后期 Test Accuracy 监控
    plt.subplot(2, 1, 2) # 占满下方
    # 过滤掉 None 值进行绘图
    valid_epochs = [i+1 for i, acc in enumerate(history['test_acc_monitor']) if acc is not None]
    valid_accs = [acc for acc in history['test_acc_monitor'] if acc is not None]
    
    if valid_epochs:
        plt.plot(valid_epochs, valid_accs, label='Test Acc (Monitor)', color='red', marker='o')
        plt.title('Test Accuracy Monitor (Epoch > 80)')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.grid(True)
        plt.legend()
    else:
        plt.text(0.5, 0.5, 'No data for Epoch > 80', ha='center')

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'task2_long_training_analysis.png'))
    print("分析曲线已保存为 results/task2_long_training_analysis.png")

if __name__ == '__main__':
    main()