"""DataLoader 팩토리 모듈.

단일 함수 호출로 train/val/test DataLoader를 생성한다.
split 전략, bbox 확장 비율, weighted sampling 등
모든 실험 파라미터를 이 함수에서 통합 제어한다.
"""

import random
from collections import namedtuple
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import PigCropDataset
from .splits import camera_split, image_split, parse_image_metadata, random_split
from .transforms import build_train_transform, build_val_transform


def _seed_worker(worker_id: int) -> None:
    """DataLoader worker별로 numpy/python random RNG를 시드한다.

    PyTorch는 각 worker의 torch RNG를 자동으로 다르게 시드해주지만,
    numpy/python random은 그렇지 않다. ``np.random``을 사용하는 augmentation
    (예: dataset-level hflip)이 모든 worker에서 동일한 시퀀스를 생성하는
    well-known gotcha를 방지한다.

    PyTorch docs: https://pytorch.org/docs/stable/notes/randomness.html#dataloader
    """
    seed = torch.initial_seed() % 2**32  # PyTorch가 worker별로 다르게 설정한 값
    np.random.seed(seed)
    random.seed(seed)

DataLoaders = namedtuple("DataLoaders", ["train", "val", "test"])
"""학습·검증·테스트 DataLoader를 묶는 named tuple.

Attributes
----------
train : DataLoader
    학습용 DataLoader.
val : DataLoader
    검증용 DataLoader.
test : DataLoader
    테스트(추론)용 DataLoader.
"""


def build_dataloaders(
    data_dir: str | Path,
    train_csv: str | Path,
    test_csv: str | Path,
    split_strategy: Literal["random", "image", "camera"] = "image",
    val_frac: float = 0.15,
    val_cam_keys: Optional[list[str]] = None,
    pad_ratio: float = 0.0,
    img_size: int = 224,
    use_weighted_sampler: bool = False,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42,
    use_hflip: bool = False,
    hier_structure: int = 1,
) -> DataLoaders:
    """train/val/test DataLoader를 생성해 반환한다.

    CSV 로드 → 메타데이터 파싱 → split → Dataset 생성 → DataLoader 생성의
    전체 파이프라인을 한 번에 처리한다.

    Parameters
    ----------
    data_dir : str | Path
        데이터 루트 디렉토리. ``train1_images/``, ``train2_images/``,
        ``test_images/`` 하위 디렉토리가 있어야 한다.
    train_csv : str | Path
        학습 CSV 경로. ``"data/train1.csv"`` 또는 ``"data/train2.csv"``.
    test_csv : str | Path
        테스트 CSV 경로. ``"data/test.csv"``.
    split_strategy : {"random", "image", "camera"}, optional
        데이터 분할 전략. 기본값 ``"image"``.

        - ``"random"``: 인스턴스 단위 랜덤 split (inflated, sanity check용).
        - ``"image"``: 이미지 단위 split (Honest IID).
        - ``"camera"``: 카메라 단위 OOD split (test 조건 모사).
    val_frac : float, optional
        validation 비율. ``"random"``·``"image"`` split에서 사용.
        ``"camera"`` split에서는 무시된다. 기본값 0.15.
    val_cam_keys : list[str] | None, optional
        ``"camera"`` split에서 validation으로 분리할 카메라 키 리스트.
        ``None``이면 기본값 ``["1_orb_cam2", "2_orb_cam1"]`` 사용.
        ``"random"``·``"image"`` split에서는 무시된다.
    pad_ratio : float, optional
        bbox 확장 비율.
        ``0.0`` = 타이트 crop, ``0.1`` = 10% 확장. 기본값 ``0.0``.
    img_size : int, optional
        모델 입력 이미지 크기(정사각형). 기본값 224.
    use_weighted_sampler : bool, optional
        ``True``면 클래스 역빈도 가중치 기반 WeightedRandomSampler를 사용해
        클래스 불균형을 보정한다. 기본값 ``False``.
    batch_size : int, optional
        배치 크기. 기본값 32.
    num_workers : int, optional
        DataLoader 워커 수. MPS(Apple Silicon) 환경에서는 ``0``으로 설정.
        기본값 4.
    pin_memory : bool, optional
        DataLoader pin_memory 옵션. CUDA 환경에서는 ``True``,
        MPS 환경에서는 ``False`` 권장. 기본값 ``True``.
    seed : int, optional
        split과 sampler의 재현성을 위한 random seed. 기본값 42.

    Returns
    -------
    DataLoaders
        ``(train, val, test)`` named tuple.

        - ``DataLoaders.train``: 학습용 DataLoader (drop_last=True).
        - ``DataLoaders.val``: 검증용 DataLoader (shuffle=False).
        - ``DataLoaders.test``: 테스트용 DataLoader (shuffle=False).

    Examples
    --------
    >>> loaders = build_dataloaders(
    ...     data_dir="data",
    ...     train_csv="data/train1.csv",
    ...     test_csv="data/test.csv",
    ...     split_strategy="camera",
    ...     pad_ratio=0.10,
    ...     use_weighted_sampler=True,
    ...     batch_size=32,
    ...     num_workers=0,
    ...     pin_memory=False,
    ... )
    >>> for batch in loaders.train:
    ...     imgs   = batch["image"]         # (B, 3, 224, 224)
    ...     labels = batch["label"]         # (B,)  5-class
    ...     coarse = batch["coarse_label"]  # (B,)  4-class
    ...     camkey = batch["cam_key"]       # list[str]

    Notes
    -----
    train DataLoader는 ``drop_last=True`` 로 설정된다.
    SupCon loss 등 고정 배치 크기가 필요한 loss에서 안전하게 사용할 수 있다.

    ``use_weighted_sampler=True``이면 WeightedRandomSampler가 shuffle을 대신하므로,
    train DataLoader에서 ``shuffle`` 인자는 사용되지 않는다.
    """
    data_dir = Path(data_dir)
    train_csv = Path(train_csv)
    test_csv = Path(test_csv)

    # CSV 로드
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    train_df["class_id"] = train_df["class_id"].astype(int)

    # 메타데이터 파싱 (pen_id, cam_type, cam_num, cam_key, image_group)
    train_df = parse_image_metadata(train_df)
    test_df = parse_image_metadata(test_df)

    # 데이터 분할
    if split_strategy == "random":
        trn_df, val_df = random_split(train_df, val_frac=val_frac, seed=seed)
    elif split_strategy == "image":
        trn_df, val_df = image_split(train_df, val_frac=val_frac, seed=seed)
    elif split_strategy == "camera":
        trn_df, val_df = camera_split(train_df, val_cam_keys=val_cam_keys)
    else:
        raise ValueError(
            f"알 수 없는 split_strategy: '{split_strategy}'. "
            "'random', 'image', 'camera' 중 하나를 선택하세요."
        )

    # Transform 빌드
    train_tfm = build_train_transform(img_size=img_size)
    val_tfm = build_val_transform(img_size=img_size)

    # Dataset 인스턴스화
    ds_train = PigCropDataset(
        trn_df,
        data_dir,
        mode="train",
        pad_ratio=pad_ratio,
        train_transform=train_tfm,
        val_transform=val_tfm,
        use_hflip=use_hflip,
        hier_structure=hier_structure,
    )
    ds_val = PigCropDataset(
        val_df,
        data_dir,
        mode="val",
        pad_ratio=pad_ratio,
        train_transform=train_tfm,
        val_transform=val_tfm,
        use_hflip=False,  # val에는 절대 적용 안 함
        hier_structure=hier_structure,
    )
    ds_test = PigCropDataset(
        test_df,
        data_dir,
        mode="test",
        pad_ratio=pad_ratio,
        train_transform=train_tfm,
        val_transform=val_tfm,
        use_hflip=False,
        hier_structure=hier_structure,
    )

    # WeightedRandomSampler (클래스 불균형 보정)
    sampler: Optional[WeightedRandomSampler] = None
    shuffle_train = True
    if use_weighted_sampler:
        class_counts = trn_df["class_id"].value_counts().sort_index().to_dict()
        num_classes = int(trn_df["class_id"].max()) + 1
        freq = np.array(
            [class_counts.get(i, 1) for i in range(num_classes)],
            dtype=np.float64,
        )
        inv_freq = 1.0 / np.maximum(freq, 1.0)
        sample_weights = trn_df["class_id"].map(lambda c: inv_freq[int(c)]).values
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle_train = False  # sampler와 shuffle은 동시에 사용 불가

    _loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        worker_init_fn=_seed_worker if num_workers > 0 else None,
    )

    dl_train = DataLoader(
        ds_train,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle_train if sampler is None else False,
        drop_last=True,
        **_loader_kwargs,
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **_loader_kwargs,
    )
    dl_test = DataLoader(
        ds_test,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **_loader_kwargs,
    )

    return DataLoaders(train=dl_train, val=dl_val, test=dl_test)
