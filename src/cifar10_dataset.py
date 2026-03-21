import pickle
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset


class CIFAR10_Dataset(Dataset):
    """
        Args:
            root_dir: CIFAR-10数据根目录(包含cifar-10-batches-py文件夹)
            train: 'train'加载训练集,'val'加载验证集(均需填写ratio_val)
                    'test'加载测试集(不必填写ratio_val)
            transform: albumentations变换pipeline.默认不变换
            ratio_val: 验证集的比例
        """
    def __init__(self,root_dir,mode,transform=None,ratio_val=0):
        
        super().__init__()
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.transform = transform
        self.ratio_val = ratio_val

        self.images,self.labels = self._load_data()

        self.num_classes = 10
        self.list_classes = self._load_meta()
    def _load_data(self):
        data_dir = self.root_dir / "cifar-10-batches-py"
        if self.mode=='train' or self.mode=='val':
            # load 5 train batch
            images = []
            labels = []
            for batch in range(1,6):
                path_batch = data_dir / f"data_batch_{batch}"
                dataset_batch = self._unpickle(path_batch)
                images.append(dataset_batch[b'data'])
                labels.extend(dataset_batch[b'labels'])
            images = np.concatenate(images,axis=0).reshape((-1,3,32,32))
            labels = np.array(labels)
            idx_all = np.random.permutation(len(labels))
            idx_split = int(len(labels) * (1 - self.ratio_val))
            if self.mode=='train':
                idxs = idx_all[:idx_split]
                images = images[idxs]
                labels = labels[idxs]
            elif self.mode=='val':
                idxs = idx_all[idx_split:]
                images = images[idxs]
                labels = labels[idxs]
        elif self.mode=='test':
            # load test dataset
            test_file = data_dir / "test_batch"
            test_data = self._unpickle(test_file)
            images = test_data[b'data'].reshape(-1, 3, 32, 32)
            labels = test_data[b'labels']
        else:
            print(f"WARNING: no that mode:{self.mode}")
        images = images.transpose(0, 2, 3, 1)
        labels = np.array(labels)
        return images,labels
    def _unpickle(self,file):
        with open(file,'rb') as f:
            data = pickle.load(f,encoding='bytes')
        return data
    def _load_meta(self):
        meta_file = self.root_dir / "cifar-10-batches-py/batches.meta"
        meta = self._unpickle(meta_file)
        # 解码bytes为字符串
        return [name.decode('utf-8') for name in meta[b'label_names']]
    def __len__(self):
        return len(self.labels)
    def __getitem__(self,idx):
        '''to get a single sample(data)'''
        image,label = self.images[idx],self.labels[idx]
        # data albumentation
        if self.transform:
            image_albumed = self.transform(image=image)
            image = image_albumed['image']
        return image,label
    def get_class_name(self, label_idx):
        """获取类别名称"""
        return self.list_classes[label_idx]


