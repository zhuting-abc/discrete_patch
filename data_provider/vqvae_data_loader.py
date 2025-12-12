import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
import warnings

warnings.filterwarnings('ignore')


class VQVAE_Dataset(Dataset):
    """
    Dataset class for VQ-VAE training on time series data
    """
    def __init__(self, root_path, flag='train', size=None,
                 features='M', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 seq_len=None):
        """
        Args:
            root_path: Path to the data directory
            flag: 'train', 'val', or 'test'
            size: [seq_len, label_len, pred_len] - for compatibility
            features: 'M' (multivariate), 'S' (univariate), or 'MS' (multivariate+univariate)
            data_path: Name of the data file
            target: Target column name
            scale: Whether to scale the data
            timeenc: Time encoding method
            freq: Frequency of time series
            seq_len: Sequence length for VQ-VAE (if None, use full length)
        """
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 96  # Default sequence length for VQ-VAE
        else:
            self.seq_len = size[0] if size[0] is not None else 96

        if seq_len is not None:
            self.seq_len = seq_len

        # init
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

        # Handle dataset splits
        if 'ETTh' in self.data_path:
            # ETTh dataset splits
            border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
            border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        elif 'ETTm' in self.data_path:
            # ETTm dataset splits
            border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
            border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        else:
            # Custom dataset splits (70/20/10)
            num_train = int(len(df_raw) * 0.7)
            num_test = int(len(df_raw) * 0.2)
            num_vali = len(df_raw) - num_train - num_test
            border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
            border2s = [num_train, num_train + num_vali, len(df_raw)]

        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        # Select features
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]  # All columns except 'date'
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]
        else:
            raise ValueError(f"Unknown features type: {self.features}")

        # Scale data
        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # Extract time features (optional, for compatibility)
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            if 'minute' in df_stamp.date.iloc[0].strftime('%Y-%m-%d %H:%M:%S'):
                df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
        else:
            data_stamp = np.zeros((len(df_stamp), 4))  # Dummy time features

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]  # For VQ-VAE, input = target
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        # Return overlapping sequences
        s_begin = index
        s_end = s_begin + self.seq_len

        # Ensure we don't go out of bounds
        if s_end > len(self.data_x):
            s_end = len(self.data_x)
            s_begin = s_end - self.seq_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[s_begin:s_end]  # For VQ-VAE reconstruction
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[s_begin:s_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class VQVAE_Windowed_Dataset(Dataset):
    """
    Windowed dataset for VQ-VAE with larger context windows
    """
    def __init__(self, root_path, flag='train', size=None,
                 features='M', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h',
                 window_size=512, overlap=256):
        """
        Args:
            window_size: Size of each window
            overlap: Overlap between consecutive windows
        """
        self.window_size = window_size
        self.overlap = overlap
        self.base_dataset = VQVAE_Dataset(
            root_path=root_path, flag=flag, size=size,
            features=features, data_path=data_path,
            target=target, scale=scale, timeenc=timeenc, freq=freq
        )
        self.data_x = self.base_dataset.data_x
        self.data_y = self.base_dataset.data_y
        self.data_stamp = self.base_dataset.data_stamp
        self.scaler = self.base_dataset.scaler

        # Calculate window positions
        self.windows = []
        start = 0
        while start + window_size <= len(self.data_x):
            self.windows.append((start, start + window_size))
            start += window_size - overlap

    def __getitem__(self, index):
        start, end = self.windows[index]
        seq_x = self.data_x[start:end]
        seq_y = self.data_y[start:end]
        seq_x_mark = self.data_stamp[start:end]
        seq_y_mark = self.data_stamp[start:end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.windows)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


def vqvae_data_provider(args, flag):
    """
    Data provider for VQ-VAE training
    """
    timeenc = 0 if args.embed != 'timeF' else 1

    if flag == 'val':
        shuffle_flag = False
        drop_last = True
        batch_size = args.batch_size
    elif flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
    else:  # train
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size

    # Choose dataset type
    if hasattr(args, 'use_windowed') and args.use_windowed:
        dataset = VQVAE_Windowed_Dataset(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=args.scale,
            timeenc=timeenc,
            freq=args.freq,
            window_size=getattr(args, 'window_size', 512),
            overlap=getattr(args, 'overlap', 256)
        )
    else:
        dataset = VQVAE_Dataset(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            scale=args.scale,
            timeenc=timeenc,
            freq=args.freq,
            seq_len=args.seq_len
        )

    print(f"{flag} dataset size: {len(dataset)}")

    data_loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last
    )

    return dataset, data_loader


# Example usage
if __name__ == "__main__":
    # Test the dataset
    class Args:
        root_path = "./ETT-small/"
        data_path = "ETTh1.csv"
        features = "M"
        target = "OT"
        scale = True
        embed = "timeF"
        freq = "h"
        seq_len = 96
        label_len = 48
        pred_len = 96
        batch_size = 32
        num_workers = 0

    args = Args()

    # Test train dataset
    train_data, train_loader = vqvae_data_provider(args, 'train')
    print(f"Train dataset length: {len(train_data)}")

    # Get a sample
    sample = next(iter(train_loader))
    batch_x, batch_y, batch_x_mark, batch_y_mark = sample
    print(f"Sample shapes:")
    print(f"  batch_x: {batch_x.shape}")
    print(f"  batch_y: {batch_y.shape}")
    print(f"  batch_x_mark: {batch_x_mark.shape}")
    print(f"  batch_y_mark: {batch_y_mark.shape}")