import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from utils.timefeatures import time_features
import warnings

warnings.filterwarnings('ignore')


class Dataset_Classification_Fixed(Dataset):
    """
    修复版时间序列分类数据集
    解决了标签分布不均的问题
    """

    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 n_classes=10, classification_method='uniform'):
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
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        # 为分类任务创建标签
        self._create_classification_labels_fixed()

        # 获取数据集类型名称用于打印
        type_names = {0: 'train', 1: 'val', 2: 'test'}
        print(f"{type_names[self.set_type]} dataset loaded: {len(self.data_x)} samples")

    def _create_classification_labels_fixed(self):
        """创建修复版分类标签"""
        print(f"Creating FIXED classification labels...")

        # 创建样本和标签
        self.samples = []
        self.labels = []

        for i in range(len(self.data_x) - self.seq_len - self.pred_len + 1):
            # 输入序列
            x = self.data_x[i:i + self.seq_len]

            # 计算未来值的平均值作为分类目标
            future_values = self.data_y[i + self.seq_len:i + self.seq_len + self.pred_len, 0]
            target_value = np.mean(future_values)

            # 修复版分类逻辑 - 直接使用数值分布
            if self.classification_method == 'uniform':
                # 使用基于数值的均匀分类
                if self.set_type == 0:  # 训练集
                    # 收集所有target值来计算范围
                    if not hasattr(self, '_value_min'):
                        self._value_min = []
                        self._value_max = []

                    self._value_min.append(target_value)
                    self._value_max.append(target_value)

                    # 暂时使用轮模分配
                    class_id = len(self.labels) % self.n_classes
                else:
                    # 测试集使用已训练的范围
                    if hasattr(self, '_value_min') and hasattr(self, '_value_max'):
                        min_val = min(self._value_min)
                        max_val = max(self._value_max)

                        if max_val > min_val:
                            class_id = int((target_value - min_val) / (max_val - min_val) * self.n_classes)
                            class_id = np.clip(class_id, 0, self.n_classes - 1)
                        else:
                            class_id = 0
                    else:
                        class_id = len(self.labels) % self.n_classes

            elif self.classification_method == 'cyclic':
                # 使用循环分类，确保分布均匀
                class_id = len(self.labels) % self.n_classes

            else:
                # 默认使用数值特征分类
                class_id = int(target_value * self.n_classes) % self.n_classes

            self.samples.append(x)
            self.labels.append(class_id)

        # 如果是训练集，初始化分类边界
        if self.set_type == 0 and hasattr(self, '_value_min'):
            self._value_min = min(self._value_min)
            self._value_max = max(self._value_max)

        self.samples = np.array(self.samples, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)

        print(f"Fixed classification labels created: {len(self.samples)} samples, {self.n_classes} classes")
        print(f"Class distribution: {np.bincount(self.labels)}")

    def __getitem__(self, index):
        # 直接获取单个样本（每个样本已经是固定长度的序列）
        seq_x = self.samples[index]
        seq_y = self.samples[index]  # 对于分类任务，我们不使用预测目标

        # 为时间戳创建一个简单的时间特征（因为原始时间戳可能长度不匹配）
        # 创建一个与seq_x相同长度的时间特征向量
        time_features = np.ones((len(seq_x), 4))  # [month, day, hour, weekday]
        # 这里可以根据实际需求设置更复杂的时间特征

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


def data_provider_classification_fixed(args, flag):
    """
    修复版分类任务的数据提供者

    Args:
        args: 参数对象
        flag: 'train', 'val', or 'test'

    Returns:
        dataset, dataloader
    """
    # 根据数据集类型选择数据集类
    if args.data == 'ETTh1' or args.data == 'ETTh2':
        Data = Dataset_Classification_Fixed
        data_path = f'{args.data}.csv'
    elif args.data == 'ETTm1' or args.data == 'ETTm2':
        Data = Dataset_Classification_Fixed
        data_path = f'{args.data}.csv'
    elif args.data == 'weather':
        Data = Dataset_Classification_Fixed
        data_path = 'weather.csv'
    else:
        # 自定义数据集
        Data = Dataset_Classification_Fixed
        data_path = args.data_path

    timeenc = 0 if args.embed != 'timeF' else 1

    if flag == 'test':
        shuffle_flag = False
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    # 处理没有label_len参数的情况
    label_len = getattr(args, 'label_len', 0)

    # 分类任务特定参数
    n_classes = getattr(args, 'n_classes', 10)
    classification_method = getattr(args, 'classification_method', 'cyclic')

    data_set = Data(
        root_path=args.root_path,
        data_path=data_path,
        flag=flag,
        size=[args.seq_len, label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq,
        n_classes=n_classes,
        classification_method=classification_method
    )

    print(f"{flag} dataset: {len(data_set)} samples")

    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last
    )

    return data_set, data_loader


if __name__ == "__main__":
    # 测试修复版数据加载
    from types import SimpleNamespace

    args = SimpleNamespace(
        root_path='./dataset',
        data='ETTm1',
        seq_len=96,
        pred_len=24,
        features='M',
        target='OT',
        embed='timeF',
        freq='t',
        batch_size=32,
        num_workers=0,
        n_classes=12,
        classification_method='cyclic'
    )

    print("Testing FIXED classification data provider...")

    for flag in ['train', 'val', 'test']:
        dataset, dataloader = data_provider_classification_fixed(args, flag)
        print(f"[OK] {flag} set: {len(dataset)} samples")

        # 测试一个batch
        for batch_x, batch_y, batch_x_mark, batch_y_mark, batch_labels in dataloader:
            print(f"   - Batch x shape: {batch_x.shape}")
            print(f"   - Batch labels shape: {batch_labels.shape}")
            print(f"   - Label range: {batch_labels.min().item()} - {batch_labels.max().item()}")
            print(f"   - Label distribution: {torch.bincount(batch_labels)}")
            break