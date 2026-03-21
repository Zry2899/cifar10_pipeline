import torch
import numpy as np
import matplotlib.pyplot as plt
from src.transforms import strong_transforms


def denormalize(tensor,mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010]):
    """反归一化,将tensor转换回可显示的图像

    Args:
        tensor: (C, H, W) 或 (B, C, H, W)
        mean:
        std:

    """
    if isinstance(tensor,torch.Tensor):
        tensor = tensor.cpu().numpy()
    if tensor.ndim==4:
        tensor = tensor[0]
    
    # (C, H, W) -> (H, W, C)
    tensor = tensor.transpose(1, 2, 0)
    # 反归一化
    mean = np.array(mean)
    std = np.array(std)
    tensor = tensor * std + mean
    
    # 裁剪到[0, 1]
    tensor = np.clip(tensor, 0, 1)
    return tensor

def visualize_albumentations(dataset,num_sample,num_albumented=4,save_path='outputs',random_seed=42):
    """
    可视化数据增强

    Args:
        dataset: 要求是Dataset对象
        num_sample: 需要的样本数
        num_albumented: 增强的次数
        save_path: 保存路径
    
        Returns:
            没有返回值,生成一个文件
    """
    fig, axes = plt.subplots(
        num_sample, 
        num_albumented + 1, 
        figsize=(3 * (num_albumented + 1), 3 * num_sample)
    )
    np.random.seed(random_seed)
    sample_idx = np.random.choice(len(dataset),num_sample,replace=False)
    for row,idx in enumerate(sample_idx):
        img_orig,label = dataset[idx]
        name_class = dataset.get_class_name(label)
        axes[row,0].imshow(img_orig)
        axes[row,0].set_title(f'Original\n{name_class}', fontsize=10)
        axes[row,0].axis('off')
        for col in range(1,num_albumented + 1):
            img = strong_transforms()(image=img_orig)
            img = img['image']

            img = denormalize(img)

            axes[row, col].imshow(img)
            axes[row, 0].set_ylabel(f'Sample {row+1}', fontsize=10, rotation=0, ha='right', va='center')
            axes[row, col].set_title(f'Augmented #{col}', fontsize=9, color='steelblue')
            axes[row, col].axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"可视化结果已保存至: {save_path}")
    plt.show()

