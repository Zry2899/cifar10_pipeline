import torch
from torch.utils.data import DataLoader
from cifar10_dataset import CIFAR10_Dataset
from src.transforms import weak_transforms,strong_transforms

def CIFAR10_dataloader(batch_size,root_dir,mode,transform,ratio_val=0.1):
    """自动完成数据读取,数据增强,返回一个可迭代的Dataloader
    Args:
        batch_size:一个batch的大小
        root_dir: CIFAR-10数据根目录(包含cifar-10-batches-py文件夹)
        mode: 'train'加载训练集,'val'加载验证集,'test'加载测试集
        transform: strong_transforms或者weak_transform\n
            train默认strong\n
            val和test默认weak
        ratio_cal: 验证集比例(默认0.1)
    
    Returns:
        一个Dataloader

    """
    # 首先加载Dataset
    if mode=='train':
        if transform is None:
            transform = strong_transforms
        dataset = CIFAR10_Dataset(root_dir,'train',transform,ratio_val)
    elif mode=='val':
        if transform is None:
            transform = weak_transforms
        dataset = CIFAR10_Dataset(root_dir,'val',transform,ratio_val)
    elif mode=='test':
        if transform is None:
            transform = weak_transforms
        dataset = CIFAR10_Dataset(root_dir,'test',transform)
    return DataLoader(dataset,batch_size=batch_size,shuffle=True)