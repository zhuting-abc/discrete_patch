import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from utils.timefeatures import time_features
import warnings

warnings.filterwarnings('ignore')


class Dataset_Classification(Dataset):
    """
    时间序列分类数据集
    将连续时间序列转换为分类任务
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
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

        # 为分类任务创建标签
        self._create_classification_labels()

        # 获取数据集类型名称用于打印
        type_names = {0: 'train', 1: 'val', 2: 'test'}
        print(f"{type_names[self.set_type]} dataset loaded: {len(self.data_x)} samples")

    def _create_classification_labels(self):
        """创建分类标签"""
        # 使用预测窗口的未来值作为分类依据
        if self.set_type == 0:  # 训练集
            # 使用训练集的所有数据来计算分类边界
            all_future_values = []
            for i in range(len(self.data_x) - self.pred_len):
                # 获取预测窗口的平均值
                future_values = self.data_y[i + self.seq_len - self.pred_len:i + self.seq_len, 0]
                avg_value = np.mean(future_values)
                all_future_values.append(avg_value)

            all_future_values = np.array(all_future_values)

            # 根据方法创建分类边界
            if self.classification_method == 'quantile':
                # 基于分位数 - 添加小值避免重复分位数
                quantiles = np.linspace(0, 1, self.n_classes + 1)
                self.class_bins = np.quantile(all_future_values, quantiles)
                # 检查并修复重复的边界
                unique_bins = np.unique(self.class_bins)
                if len(unique_bins) < len(self.class_bins):
                    # 如果有重复，使用均匀分布
                    min_val, max_val = all_future_values.min(), all_future_values.max()
                    self.class_bins = np.linspace(min_val, max_val, self.n_classes + 1)
                    print(f"Warning: Quantile bins had duplicates, using uniform distribution instead")
            elif self.classification_method == 'uniform':
                # 基于均匀分布
                min_val, max_val = all_future_values.min(), all_future_values.max()
                self.class_bins = np.linspace(min_val, max_val, self.n_classes + 1)
            elif self.classification_method == 'kmeans':
                # 基于K-means聚类
                from sklearn.cluster import KMeans
                kmeans = KMeans(n_clusters=self.n_classes, random_state=42)
                kmeans.fit(all_future_values.reshape(-1, 1))
                self.class_centers = np.sort(kmeans.cluster_centers_.flatten())
                # 创建边界
                self.class_bins = np.concatenate([
                    [all_future_values.min()],
                    (self.class_centers[:-1] + self.class_centers[1:]) / 2,
                    [all_future_values.max()]
                ])

        # 创建样本和标签
        self.samples = []
        self.labels = []

        for i in range(len(self.data_x) - self.seq_len - self.pred_len + 1):
            # 输入序列
            x = self.data_x[i:i + self.seq_len]

            # 计算未来值的平均值作为分类目标
            future_values = self.data_y[i + self.seq_len:i + self.seq_len + self.pred_len, 0]
            target_value = np.mean(future_values)

            # 将目标值转换为类别
            if hasattr(self, 'class_bins'):
                # 使用更稳定的分类方式
                class_id = np.searchsorted(self.class_bins, target_value, side='right') - 1
                class_id = np.clip(class_id, 0, self.n_classes - 1)
            else:
                # 如果没有分类边界，使用简单的均匀分箱
                class_id = int(target_value * self.n_classes) % self.n_classes

            self.samples.append(x)
            self.labels.append(class_id)

        self.samples = np.array(self.samples, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.int64)

        print(f"Classification labels created: {len(self.samples)} samples, {self.n_classes} classes")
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


def data_provider_classification(args, flag):
    """
    分类任务的数据提供者

    Args:
        args: 参数对象
        flag: 'train', 'val', or 'test'

    Returns:
        dataset, dataloader
    """
    # 根据数据集类型选择数据集类
    if args.data == 'ETTh1' or args.data == 'ETTh2':
        Data = Dataset_Classification
        data_path = f'{args.data}.csv'
    elif args.data == 'ETTm1' or args.data == 'ETTm2':
        Data = Dataset_Classification
        data_path = f'{args.data}.csv'
    elif args.data == 'weather':
        Data = Dataset_Classification
        data_path = 'weather.csv'
    else:
        # 自定义数据集
        Data = Dataset_Classification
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
    classification_method = getattr(args, 'classification_method', 'quantile')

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


# 数据集字典
data_dict_classification = {
    'ETTh1': Dataset_Classification,
    'ETTh2': Dataset_Classification,
    'ETTm1': Dataset_Classification,
    'ETTm2': Dataset_Classification,
    'weather': Dataset_Classification,
    'custom': Dataset_Classification,
}


def get_classification_dataset_info(args):
    """获取分类数据集信息"""
    # 创建临时数据集来获取信息
    temp_dataset = Dataset_Classification(
        root_path=args.root_path,
        data_path=f'{args.data}.csv' if args.data != 'custom' else args.data_path,
        flag='train',
        size=[args.seq_len, 0, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=0,
        freq=args.freq,
        n_classes=getattr(args, 'n_classes', 10),
        classification_method=getattr(args, 'classification_method', 'quantile')
    )

    info = {
        'n_samples': len(temp_dataset.samples),
        'n_classes': getattr(args, 'n_classes', 10),
        'seq_len': args.seq_len,
        'n_features': temp_dataset.samples.shape[-1],
        'class_distribution': np.bincount(temp_dataset.labels).tolist()
    }

    return info


if __name__ == "__main__":
    # 测试数据加载
    from types import SimpleNamespace

    args = SimpleNamespace(
        root_path='./dataset',
        data='ETTh1',
        seq_len=96,
        pred_len=24,
        features='M',
        target='OT',
        embed='timeF',
        freq='h',
        batch_size=32,
        num_workers=0,
        n_classes=10,
        classification_method='quantile'
    )

    print("🧪 Testing classification data provider...")

    for flag in ['train', 'val', 'test']:
        dataset, dataloader = data_provider_classification(args, flag)
        print(f"✅ {flag} set: {len(dataset)} samples")

        # 测试一个batch
        for batch_x, batch_y, batch_x_mark, batch_y_mark, batch_labels in dataloader:
            print(f"   - Batch x shape: {batch_x.shape}")
            print(f"   - Batch labels shape: {batch_labels.shape}")
            print(f"   - Label range: {batch_labels.min().item()} - {batch_labels.max().item()}")
            break

    # 获取数据集信息
    info = get_classification_dataset_info(args)
    print(f"📊 Dataset info: {info}")