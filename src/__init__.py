"""돼지 자세 분류용 데이터 파이프라인 패키지.

주요 공개 API::

    from src.dataloader import build_dataloaders, DataLoaders
    from src.dataset import PigCropDataset, CLASS_NAMES, FINE_TO_COARSE
    from src.transforms import build_train_transform, build_val_transform
    from src.splits import parse_image_metadata, random_split, image_split, camera_split
    from src.config import Config, load_config, save_config
"""

from .dataset import (
    CLASS_NAMES,
    FINE_TO_COARSE,
    FINE_TO_COARSE_S2,
    FINE_TO_LATERAL_S3,
    FINE_TO_LYING_S2,
    FINE_TO_LYING_S3,
    PigCropDataset,
)
from .dataloader import DataLoaders, build_dataloaders
from .splits import camera_split, image_split, parse_image_metadata, random_split
from .transforms import build_train_transform, build_val_transform
from .config import Config, load_config, save_config
from .tta import tta_predict, AVAILABLE_METHODS

__all__ = [
    # dataset
    "PigCropDataset",
    "CLASS_NAMES",
    "FINE_TO_COARSE",
    "FINE_TO_COARSE_S2",
    "FINE_TO_LYING_S2",
    "FINE_TO_LYING_S3",
    "FINE_TO_LATERAL_S3",
    # transforms
    "build_train_transform",
    "build_val_transform",
    # splits
    "parse_image_metadata",
    "random_split",
    "image_split",
    "camera_split",
    # dataloader
    "build_dataloaders",
    "DataLoaders",
    # config
    "Config",
    "load_config",
    "save_config",
    # tta
    "tta_predict",
    "AVAILABLE_METHODS",
]
