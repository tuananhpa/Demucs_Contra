from torch.utils.data import DataLoader

import config
from data_loader.augment import Remix, DataAugment
from data_loader.dataset import AudioDatasetMusDB, CollateRemix

aug = DataAugment(**config.AUGMENT_PARAMS) if config.AUGMENT_PARAMS else None


train_dataset = AudioDatasetMusDB(
    root_dir=config.DATA_ROOT,
    augment=aug,
    sources=config.SOURCES,
    subset='train',
    segment=config.SEGMENT,
    stride=config.STRIDE,
    max_tracks=config.MAX_TRACKS_TRAIN
)

valid_dataset = AudioDatasetMusDB(
    root_dir=config.DATA_ROOT,
    augment=None,
    sources=config.SOURCES,
    subset='valid', 
    segment=config.SEGMENT,
    stride=config.STRIDE,
    max_tracks=config.MAX_TRACKS_TEST
)

test_dataset = AudioDatasetMusDB(
    root_dir=config.DATA_ROOT,
    augment=None,
    sources=config.SOURCES,
    subset='test', 
    segment=config.SEGMENT,
    stride=config.STRIDE,
    max_tracks=config.MAX_TRACKS_TEST
)

remix_module = Remix(group_size=config.GROUP_SIZE)
train_collate_fn = CollateRemix(remix=remix_module, normalize=False)
test_collate_fn = CollateRemix(remix=None, normalize=False) 

train_loader = DataLoader(
    train_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True,
    num_workers=config.NUM_WORKERS,
    persistent_workers=config.PERSISTENT_WORKERS,
    collate_fn=train_collate_fn,
    drop_last=True
)
val_loader = DataLoader(
    valid_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False,
    num_workers=config.NUM_WORKERS,
    persistent_workers=config.PERSISTENT_WORKERS,
    collate_fn=test_collate_fn,
    drop_last=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=False,
    num_workers=config.NUM_WORKERS,
    persistent_workers=config.PERSISTENT_WORKERS,
    collate_fn=test_collate_fn,
    drop_last=True
)
