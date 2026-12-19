"""돼지 자세 분류용 PyTorch Dataset 모듈."""

import math
import re
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import albumentations as A

from .transforms import build_train_transform, build_val_transform

# ---------------------------------------------------------------------------
# 클래스 상수
# ---------------------------------------------------------------------------

CLASS_NAMES: list[str] = [
    "Lateral_lying_left",  # 0
    "Lateral_lying_right",  # 1
    "Sitting",  # 2
    "Standing",  # 3
    "Sternal_lying",  # 4
]
"""5개 자세 클래스 이름 리스트. 인덱스가 class_id에 대응된다."""

FINE_TO_COARSE: dict[int, int] = {
    0: 0,  # Lateral_lying_left  → lateral (coarse 0)
    1: 0,  # Lateral_lying_right → lateral (coarse 0)
    2: 2,  # Sitting             → sitting (coarse 2)
    3: 3,  # Standing            → standing (coarse 3)
    4: 1,  # Sternal_lying       → sternal (coarse 1)
}
"""fine label(5-class) → coarse label(4-class) 매핑 (Structure 1).

Coarse 클래스:
- 0: lateral (left + right 통합)
- 1: sternal
- 2: sitting
- 3: standing
"""

FINE_TO_COARSE_S2: dict[int, int] = {
    0: 2,  # Lateral_lying_left  → lying (coarse 2)
    1: 2,  # Lateral_lying_right → lying (coarse 2)
    2: 0,  # Sitting             → sitting (coarse 0)
    3: 1,  # Standing            → standing (coarse 1)
    4: 2,  # Sternal_lying       → lying (coarse 2)
}
"""fine label(5-class) → coarse label(3-class) 매핑 (Structure 2 & 3).

Coarse 클래스:
- 0: sitting
- 1: standing
- 2: lying (lateral left + lateral right + sternal 통합)
"""

FINE_TO_LYING_S2: dict[int, int] = {0: 0, 1: 1, 4: 2}
"""Structure 2 lying sub-label 매핑 (lying 샘플에만 적용).

lying 클래스: {0: Lat_L, 1: Lat_R, 2: Sternal}.
"""

FINE_TO_LYING_S3: dict[int, int] = {0: 1, 1: 1, 4: 0}
"""Structure 3 lying sub-label 매핑 (lying 샘플에만 적용).

lying 클래스: {0: Sternal, 1: Lateral}.
"""

FINE_TO_LATERAL_S3: dict[int, int] = {0: 0, 1: 1}
"""Structure 3 lateral sub-label 매핑 (lateral 샘플에만 적용).

lateral 클래스: {0: Left, 1: Right}.
"""

_COARSE_BY_STRUCTURE: dict[int, dict[int, int]] = {
    1: FINE_TO_COARSE,     # 4-class: {0:Lateral, 1:Sternal, 2:Sitting, 3:Standing}
    2: FINE_TO_COARSE_S2,  # 3-class: {0:Sitting, 1:Standing, 2:Lying}
    3: FINE_TO_COARSE_S2,  # 3-class: structure 2와 동일
}
"""계층 구조(hier_structure)별 fine→coarse 매핑 조회 테이블."""

_BBOX_PATTERN = re.compile(r"[\[\]]")


def _parse_bbox(bbox_str: str) -> tuple[float, float, float, float]:
    """bbox 문자열을 ``(x, y, w, h)`` float 튜플로 파싱한다.

    Parameters
    ----------
    bbox_str : str
        CSV에 저장된 bbox 문자열. 예) ``"[1031.5,368.0,349.0,435.0]"``

    Returns
    -------
    tuple[float, float, float, float]
        ``(x, y, w, h)`` 좌상단 좌표와 너비·높이.

    Raises
    ------
    ValueError
        파싱 결과가 4개 숫자가 아닐 때.
    """
    s = _BBOX_PATTERN.sub("", bbox_str).replace(",", " ")
    parts = s.split()
    if len(parts) != 4:
        raise ValueError(f"잘못된 bbox 형식: '{bbox_str}'")
    return tuple(map(float, parts))  # type: ignore[return-value]


class PigCropDataset(Dataset):
    """돼지 인스턴스 bbox crop 기반 Dataset.

    CSV의 각 row가 하나의 돼지 인스턴스에 대응한다.
    ``__getitem__``은 bbox 영역을 crop한 뒤 transform을 적용하고,
    dict 형태로 반환한다.

    Parameters
    ----------
    df : pd.DataFrame
        인스턴스 정보 DataFrame. 필수 컬럼:
        ``row_id``, ``image_id``, ``bbox``.
        학습/검증 모드에서는 ``class_id``도 필요.
        ``cam_key`` 컬럼이 있으면 batch dict에 포함된다.
    data_dir : str | Path
        데이터 루트 디렉토리. 아래 하위 디렉토리가 있어야 한다:
        ``train1_images/``, ``train2_images/``, ``test_images/``.
    mode : {"train", "val", "test"}, optional
        동작 모드. 기본값 ``"train"``.
    pad_ratio : float, optional
        bbox 확장 비율. ``0.0`` = 타이트 crop, ``0.1`` = 10% 확장.
        **음수 값(예: -0.1)** 도 지원하며 이 경우 crop을 축소한다 (90% 크기).
        기본값 ``0.0``.
    train_transform : A.Compose | None, optional
        학습용 albumentations Compose. ``None``이면 기본값 사용.
    val_transform : A.Compose | None, optional
        검증/테스트용 albumentations Compose. ``None``이면 기본값 사용.
    use_hflip : bool, optional
        학습 시 50% 확률로 horizontal flip 적용 여부. 기본값 ``False``.
        flip 시 Lateral_lying_left(0) ↔ Lateral_lying_right(1) label swap.
        coarse_label / lying_label / lateral_label은 swap된 fine label로
        재계산되므로 자동으로 일관성 유지된다.
        ``mode='train'`` + ``use_hflip=True`` 일 때만 적용된다.
    hier_structure : int, optional
        계층 분류 구조 번호 (1 / 2 / 3). 기본값 ``1``.

        - ``1``: coarse 4-class {Lateral, Sternal, Sitting, Standing}.
          batch에 ``coarse_label``만 추가.
        - ``2``: coarse 3-class {Sitting, Standing, Lying}.
          batch에 ``coarse_label`` + ``lying_label`` (3-class) 추가.
        - ``3``: coarse 3-class {Sitting, Standing, Lying}.
          batch에 ``coarse_label`` + ``lying_label`` (2-class) + ``lateral_label`` (2-class) 추가.

    Notes
    -----
    이미지 경로 해석 우선순위: train2_images → train1_images.
    Hflip은 albumentations 전 numpy 단계에서 처리되며 label swap을 자동 수행한다.
    Lying/lateral이 아닌 샘플의 ``lying_label``/``lateral_label``은 sentinel ``0``이며
    loss 계산 시 마스킹이 필수다.
    """

    # Lateral left ↔ right label swap 매핑
    _HFLIP_LABEL_SWAP: dict[int, int] = {0: 1, 1: 0}

    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: str | Path,
        mode: Literal["train", "val", "test"] = "train",
        pad_ratio: float = 0.0,
        train_transform: Optional[A.Compose] = None,
        val_transform: Optional[A.Compose] = None,
        use_hflip: bool = False,
        hier_structure: int = 1,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.pad_ratio = float(pad_ratio)
        self.train_transform = train_transform or build_train_transform()
        self.val_transform = val_transform or build_val_transform()
        self.use_hflip = use_hflip
        if hier_structure not in (1, 2, 3):
            raise ValueError(
                f"hier_structure은 1, 2, 3 중 하나여야 합니다: {hier_structure!r}"
            )
        self.hier_structure = hier_structure

        if mode in ("train", "val") and "class_id" not in df.columns:
            raise ValueError(
                f"mode='{mode}'일 때는 DataFrame에 'class_id' 컬럼이 필요합니다."
            )

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, image_id: str) -> Path:
        """image_id에 대응하는 실제 파일 경로를 반환한다.

        test 모드: ``test_images/`` 만 탐색.
        train/val 모드: ``train2_images/`` 우선, 없으면 ``train1_images/`` 탐색.
        """
        if self.mode == "test":
            p = self.data_dir / "test_images" / image_id
            if p.exists():
                return p
            raise FileNotFoundError(f"테스트 이미지를 찾을 수 없습니다: {image_id}")

        # train / val
        p2 = self.data_dir / "train2_images" / image_id
        if p2.exists():
            return p2
        p1 = self.data_dir / "train1_images" / image_id
        if p1.exists():
            return p1
        raise FileNotFoundError(f"학습 이미지를 찾을 수 없습니다: {image_id}")

    def _load_crop(self, row: pd.Series) -> np.ndarray:
        """bbox 기준으로 이미지를 crop해 RGB numpy 배열로 반환한다.

        Notes
        -----
        ``pad_ratio > 0`` 이면 bbox 사방을 ``pad_ratio * max(w, h)`` 만큼 확장한다.
        ``pad_ratio < 0`` 이면 ``pad_ratio * min(w, h)`` 만큼 **축소**한다 (음수이므로 안쪽으로).
        이미지 경계를 넘지 않도록 clipping한다.
        """
        img_path = self._resolve_path(str(row["image_id"]))
        img = Image.open(img_path).convert("RGB")
        W, H = img.size

        x, y, w, h = _parse_bbox(str(row["bbox"]))
        # negative pad_ratio 지원 — 축소 시 short side를 기준으로 안전하게 줄임
        pad = self.pad_ratio * (min(w, h) if self.pad_ratio < 0 else max(w, h))

        x1 = max(0, int(math.floor(x - pad)))
        y1 = max(0, int(math.floor(y - pad)))
        x2 = min(W, int(math.ceil(x + w + pad)))
        y2 = min(H, int(math.ceil(y + h + pad)))

        crop = img.crop((x1, y1, x2, y2))
        return np.array(crop)

    def __getitem__(self, idx: int) -> dict:
        """인덱스에 해당하는 인스턴스를 dict로 반환한다.

        Returns
        -------
        dict
            **train / val 모드**:

            - ``"image"``: ``(3, H, W)`` float32 tensor
            - ``"label"``: 5-class fine label (LongTensor scalar)
            - ``"coarse_label"``: coarse label. structure 1=4-class, structure 2/structure 3=3-class.
            - ``"lying_label"``: **structure 2/structure 3에서만**. structure 2=3-class, structure 3=2-class.
              lying이 아닌 샘플은 sentinel ``0``이므로 마스크 필수.
            - ``"lateral_label"``: **structure 3에서만**. 2-class {0:Left, 1:Right}.
              lateral이 아닌 샘플은 sentinel ``0``이므로 마스크 필수.
            - ``"row_id"`` (str), ``"cam_key"`` (str)

            **test 모드** (label 키 없음):

            - ``"image"``, ``"row_id"``, ``"cam_key"``
        """
        row = self.df.iloc[idx]
        crop_np = self._load_crop(row)

        cam_key = str(row["cam_key"]) if "cam_key" in self.df.columns else ""
        row_id = str(row["row_id"])

        # Horizontal flip (train split + use_hflip=True 일 때만)
        # albumentations transform 전 numpy 단계에서 수행하며,
        # Lateral_lying_left(0) ↔ Lateral_lying_right(1) label을 swap한다.
        flipped = False
        if self.mode == "train" and self.use_hflip and np.random.rand() < 0.5:
            crop_np = crop_np[:, ::-1, :].copy()
            flipped = True

        if self.mode == "train":
            tensor = self.train_transform(image=crop_np)["image"]
        else:
            tensor = self.val_transform(image=crop_np)["image"]

        if self.mode == "test":
            return {
                "image": tensor,
                "row_id": row_id,
                "cam_key": cam_key,
            }

        label = int(row["class_id"])
        if flipped:
            label = self._HFLIP_LABEL_SWAP.get(label, label)

        coarse = _COARSE_BY_STRUCTURE[self.hier_structure][label]
        result: dict = {
            "image": tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "coarse_label": torch.tensor(coarse, dtype=torch.long),
            "row_id": row_id,
            "cam_key": cam_key,
        }

        # structure 2: lying_label 추가 (lying 샘플만 유효, 나머지는 sentinel 0)
        if self.hier_structure == 2:
            result["lying_label"] = torch.tensor(
                FINE_TO_LYING_S2.get(label, 0), dtype=torch.long
            )
        # structure 3: lying_label + lateral_label 추가
        elif self.hier_structure == 3:
            result["lying_label"] = torch.tensor(
                FINE_TO_LYING_S3.get(label, 0), dtype=torch.long
            )
            result["lateral_label"] = torch.tensor(
                FINE_TO_LATERAL_S3.get(label, 0), dtype=torch.long
            )

        return result
