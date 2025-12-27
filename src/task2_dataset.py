import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class CUB200Dataset(Dataset):
    def __init__(self, root_dir, mode='train', transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        classes = sorted(os.listdir(root_dir))
        classes = [c for c in classes if os.path.isdir(os.path.join(root_dir, c))]
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        
        for cls_name in classes:
            cls_folder = os.path.join(root_dir, cls_name)
            label = self.class_to_idx[cls_name]
            
            for file_name in os.listdir(cls_folder):
                if file_name.endswith('.jpg'):
                    self.image_paths.append(os.path.join(cls_folder, file_name))
                    self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # 转为 RGB，防止部分图片是灰度图 (L) 或 CMYK
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        # 应用预处理 (Transform)
        if self.transform:
            image = self.transform(image)

        return image, label

# --- 预处理配置 (Transforms) ---
# 由于样本量较小，进行数据预处理，防止过拟合
def get_transforms(mode='train'):
    # CUB数据集图片大小不一，Resize到统一尺寸
    # ImageNet常用的均值和方差
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    if mode == 'train':
        return transforms.Compose([
            transforms.Resize((256, 256)),        # 先放大一点
            transforms.RandomCrop((224, 224)),    # 随机裁剪到 224
            transforms.RandomHorizontalFlip(),    # 随机水平翻转
            # 1. 随机旋转 (-30度 到 +30度)
            transforms.RandomRotation(30), 
            # 2. 颜色抖动 (改变亮度、对比度、饱和度) - 鸟类分类对颜色敏感，参数别给太大
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),            transforms.ToTensor(),
            normalize,
            # p=0.5: 50%的概率触发
            # scale: 擦除面积占整张图的比例
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3))
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize
        ])


if __name__ == '__main__':
    dataset = CUB200Dataset('../data/train', mode='train', transform=get_transforms('train'))
    print(f"样本总数: {len(dataset)}, 类别数: {len(dataset.class_to_idx)}")
    img, label = dataset[0]
    print(f"图片形状: {img.shape}, 标签: {label}")