import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
import warnings

warnings.filterwarnings('ignore')


class Dataset_Classification_Fixed_Real(Dataset):
    """
    真实修复版时间序列分类数据集
    使用基于数值分布的真实分类，而非循环分配
    """

    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 n_classes=10, classification_method='quantile'):
        # size [seq_len, label_len, pred_len]
        if size is None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1] if len(size) > 1 else 0
            self.pred_len = size[2] if len(size) > 2 else self.seq_len

        # 分类参数
        self.n_classes = n_classes
        self.classification_method = classification_method

        # 初始化
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        # 确定边界（根据不同数据集）
        if 'ETTh' in self.data_path:
            border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
            border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        elif 'ETTm' in self.data_path:
            border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
            border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        else:  # weather或其他数据集
            total_len = len(df_raw)
            train_len = int(total_len * 0.7)
            val_len = int(total_len * 0.2)
            border1s = [0, train_len - self.seq_len, train_len + val_len - self.seq_len]
            border2s = [train_len, train_len + val_len, total_len]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # 提取时间特征
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(columns=['date']).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        # 为分类任务创建标签
        self._create_real_classification_labels()

        # 获取数据集类型名称用于打印
        type_names = {0: 'train', 1: 'val', 2: 'test'}
        print(f"{type_names[self.set_type]} dataset: {len(self.samples)} samples")

    def _create_real_classification_labels(self):
        """创建基于数值分布的真实分类标签"""
        print(f"Creating REAL classification labels using {self.classification_method} method...")

        # 收集所有可能的target值用于确定分类边界
        all_target_values = []

        # 计算所有样本的target值
        for i in range(len(self.data_x) - self.seq_len - self.pred_len + 1):
            future_values = self.data_y[i + self.seq_len:i + self.seq_len + self.pred_len, 0]
            target_value = np.mean(future_values)
            all_target_values.append(target_value)

        all_target_values = np.array(all_target_values)

        # 根据分类方法确定边界
        if self.classification_method == 'quantile':
            # 使用分位数确保每类有相似数量的样本
            quantiles = np.linspace(0, 1, self.n_classes + 1)
            self.class_boundaries = np.quantile(all_target_values, quantiles)
        elif self.classification_method == 'uniform':
            # 使用均匀分布
            min_val, max_val = np.percentile(all_target_values, [5, 95])  # 使用95%分位数避免极端值
            self.class_boundaries = np.linspace(min_val, max_val, self.n_classes + 1)
        else:
            # 默认使用标准差分组
            mean_val = np.mean(all_target_values)
            std_val = np.std(all_target_values)
            self.class_boundaries = np.linspace(mean_val - 2*std_val, mean_val + 2*std_val, self.n_classes + 1)

        # 创建样本和标签
        self.samples = []
        self.labels = []

        for i in range(len(self.data_x) - self.seq_len - self.pred_len + 1):
            # 输入序列
            x = self.data_x[i:i + self.seq_len]

            # 计算target值
            future_values = self.data_y[i + self.seq_len:i + self.seq_len + self.pred_len, 0]
            target_value = np.mean(future_values)

            # 根据边界确定类别
            class_id = 0
            for j in range(len(self.class_boundaries) - 1):
                if self.class_boundaries[j] <= target_value < self.class_boundaries[j + 1]:
                    class_id = j
                    break
            # 处理边界情况
            if target_value >= self.class_boundaries[-1]:
                class_id = self.n_classes - 1
            elif target_value < self.class_boundaries[0]:
                class_id = 0

            self.samples.append(x)
            self.labels.append(class_id)

        self.samples = np.array(self.samples, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)

        print(f"Real classification labels created: {len(self.samples)} samples, {self.n_classes} classes")
        print(f"Class distribution: {np.bincount(self.labels)}")
        print(f"Class boundaries: {self.class_boundaries}")

    def __getitem__(self, index):
        # 直接获取单个样本
        seq_x = self.samples[index]
        seq_y = self.samples[index]

        # 创建时间特征
        time_features = np.ones((len(seq_x), 4))  # [month, day, hour, weekday]
        seq_x_mark = time_features
        seq_y_mark = time_features
        label = self.labels[index]

        return torch.tensor(seq_x, dtype=torch.float32), \
               torch.tensor(seq_y, dtype=torch.float32), \
               torch.tensor(seq_x_mark, dtype=torch.float32), \
               torch.tensor(seq_y_mark, dtype=torch.float32), \
               torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.samples)


def data_provider_classification_fixed_real(args, flag):
    """修复版分类数据提供器"""
    dataset = Dataset_Classification_Fixed_Real(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=args.timeenc,
        freq=args.freq,
        n_classes=args.n_classes,
        classification_method=args.classification_method
    )

    print(f"{flag} dataset loaded: {len(dataset)} samples")
    if len(dataset) > 0:
        print(f"{flag} dataset: {len(dataset.samples)} samples")

    # 设置合适的batch size和num_workers
    batch_size = getattr(args, 'batch_size', 32)
    num_workers = getattr(args, 'num_workers', 0)
    shuffle = (flag == 'train')

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False
    )

    return dataset, data_loader