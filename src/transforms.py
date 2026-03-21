import albumentations as A
from albumentations.pytorch import ToTensorV2

def strong_transforms():
    """to strongly albumentate data(always use in dataset_train)

    Args:
        None

    Return:
        a function
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),  # 水平翻转
        A.ShiftScaleRotate(
            shift_limit=0.1,      # 平移 ±10%
            scale_limit=0.1,      # 缩放 ±10%
            rotate_limit=15,      # 旋转 ±15度
            p=0.5
        ),
        
        # 颜色变换
        A.ColorJitter(
            brightness=0.2,       # 亮度
            contrast=0.2,         # 对比度
            saturation=0.2,         # 饱和度
            hue=0.1,              # 色调
            p=0.5
        ),
        
        # 噪声与模糊（模拟真实场景退化）
        A.OneOf([
            A.GaussNoise(std_range=(0.1, 0.5), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        ], p=0.3),
        
        A.OneOf([
            A.MotionBlur(blur_limit=3, p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
        ], p=0.2),
        
        # 归一化（CIFAR-10统计值）
        A.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
        
        ToTensorV2(), 
    ])
def weak_transforms():
    """to weakly albumentate data(always use in dataset_val or dataset_test)

    Args:
        None

    Return:
        a function
    """
    return A.Compose([
        A.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        ),
        ToTensorV2(),
    ])

