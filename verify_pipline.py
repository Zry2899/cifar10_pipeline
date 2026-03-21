from src.cifar10_dataset import CIFAR10_Dataset
from src.visualize import visualize_albumentations

if __name__=='__main__':
    root_dir = r"D:\protected folder\Learning\DL\Code\cifar10_pipeline\data"
    dataset = CIFAR10_Dataset(root_dir,'train')
    visualize_albumentations(dataset,num_sample=5,num_albumented=2,save_path=r"D:\protected folder\Learning\DL\Code\cifar10_pipeline\outputs\visualization.png")