"""데이터 분할 전략 모듈.

image_id에서 메타데이터를 파싱하고,
세 가지 split 전략(random / image / camera)을 제공한다.
"""

import re
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

# Training Set 1의 카메라별 인스턴스 수
# 1_orb_cam1 (~722), 1_orb_cam2 (~1,488), 1_tur_cam2 (~8,194)
# 2_orb_cam1 (~2,817), 2_tur_cam1 (~9,713)
_DEFAULT_VAL_CAM_KEYS: list[str] = ["1_orb_cam2", "2_orb_cam1"]

_CAM_KEY_PATTERN = re.compile(r"pen(\d+)_([a-z]+)_cam(\d+)_")


def parse_image_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """image_id 컬럼에서 카메라·축사 메타데이터를 파싱해 새 컬럼으로 추가한다.

    원본 DataFrame을 변경하지 않고 복사본을 반환한다.
    이미 메타데이터 컬럼이 존재하면 덮어씌운다 (idempotent).

    Parameters
    ----------
    df : pd.DataFrame
        ``image_id`` 컬럼이 있는 DataFrame.
        예) ``pen1_orb_cam2_20250108_085204.jpg``

    Returns
    -------
    pd.DataFrame
        아래 컬럼이 추가된 DataFrame 복사본.

        - ``pen_id`` (int): 축사 번호 (1 또는 2)
        - ``cam_type`` (str): 카메라 종류 (``"orb"`` 또는 ``"tur"``)
        - ``cam_num`` (int): 축사 내 카메라 번호
        - ``cam_key`` (str): 카메라 고유 식별자.
          형식: ``"{pen_id}_{cam_type}_cam{cam_num}"``.
          예) ``"1_orb_cam2"``
        - ``image_group`` (str): 확장자를 제거한 image_id 스템.
          같은 이미지에 속하는 인스턴스를 묶을 때 사용.

    Raises
    ------
    ValueError
        ``image_id`` 컬럼이 DataFrame에 없을 때.

    Notes
    -----
    파싱에 실패한 row의 ``pen_id``, ``cam_num``은 -1,
    ``cam_type``과 ``cam_key``는 ``"unk"``으로 설정된다.
    """
    if "image_id" not in df.columns:
        raise ValueError("DataFrame에 'image_id' 컬럼이 없습니다.")

    df = df.copy()

    def _parse(image_id: str) -> tuple[int, str, int, str, str]:
        m = _CAM_KEY_PATTERN.search(str(image_id))
        if m is None:
            return -1, "unk", -1, "unk", Path(image_id).stem
        pen_id = int(m.group(1))
        cam_type = m.group(2).lower()
        cam_num = int(m.group(3))
        cam_key = f"{pen_id}_{cam_type}_cam{cam_num}"
        return pen_id, cam_type, cam_num, cam_key, Path(image_id).stem

    parsed = df["image_id"].map(_parse)
    df["pen_id"] = parsed.map(lambda t: t[0])
    df["cam_type"] = parsed.map(lambda t: t[1])
    df["cam_num"] = parsed.map(lambda t: t[2])
    df["cam_key"] = parsed.map(lambda t: t[3])
    df["image_group"] = parsed.map(lambda t: t[4])

    return df


def random_split(
    df: pd.DataFrame,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """인스턴스 단위 랜덤 분할.

    같은 이미지에서 나온 인스턴스가 train/val에 섞일 수 있다.
    의도적으로 낙관적(inflated)인 baseline으로, 빠른 sanity check 용도로만 사용한다.

    Parameters
    ----------
    df : pd.DataFrame
        분할 대상 DataFrame.
    val_frac : float, optional
        validation 비율. 기본값 0.15.
    seed : int, optional
        재현성을 위한 random seed. 기본값 42.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(train_df, val_df)`` — 각각 ``reset_index(drop=True)`` 적용.

    Notes
    -----
    이 split은 같은 이미지의 인스턴스가 train/val에 동시에 들어갈 수 있어
    validation 성능이 과대평가될 수 있다.
    """
    trn_idx, val_idx = train_test_split(
        df.index,
        test_size=val_frac,
        random_state=seed,
    )
    trn = df.loc[trn_idx].reset_index(drop=True)
    val = df.loc[val_idx].reset_index(drop=True)
    return trn, val


def image_split(
    df: pd.DataFrame,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """이미지 단위 분할 (Honest IID split).

    같은 원본 이미지에 속하는 인스턴스는 반드시 같은 split에만 들어간다.
    카메라 타입 + dominant class를 기준으로 stratified split을 수행해
    class/camera 분포를 최대한 유지한다.

    Parameters
    ----------
    df : pd.DataFrame
        ``image_group``, ``cam_key``, ``class_id`` 컬럼이 있는 DataFrame.
        :func:`parse_image_metadata` 호출 후 사용할 것.
    val_frac : float, optional
        validation 비율. 기본값 0.15.
    seed : int, optional
        재현성을 위한 random seed. 기본값 42.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(train_df, val_df)`` — 각각 ``reset_index(drop=True)`` 적용.

    Raises
    ------
    ValueError
        필수 컬럼(``image_group``, ``cam_key``, ``class_id``)이 없을 때.

    Notes
    -----
    Stratification key는 ``"{cam_key}_{dominant_class_id}"`` 형식이다.
    이미지당 인스턴스 수가 평균 7.4개이므로, val_frac=0.15는
    약 3,000~3,500개 인스턴스를 validation에 배정한다 (train1 기준).
    """
    required = {"image_group", "cam_key", "class_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"필수 컬럼이 없습니다: {missing}. "
            "parse_image_metadata()를 먼저 호출하세요."
        )

    # 이미지별 요약: dominant class + cam_key
    img_summary = (
        df.groupby("image_group")
        .agg(
            dominant_class=("class_id", lambda s: int(s.value_counts().idxmax())),
            cam_key=("cam_key", "first"),
        )
        .reset_index()
    )
    # cam_type(orb/tur) x dominant_class 조합으로 stratify.
    # cam_key(5가지) x class(5가지) = 최대 25 strata인데 일부 조합이 이미지 1장뿐일 수 있어
    # StratifiedShuffleSplit이 실패하므로 cam_type(2가지)로 축소한다.
    img_summary["cam_type_"] = img_summary["cam_key"].str.extract(r"_([a-z]+)_cam")[0]
    img_summary["stratum"] = (
        img_summary["cam_type_"].astype(str)
        + "_"
        + img_summary["dominant_class"].astype(str)
    )

    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, va_idx = next(sss.split(img_summary["image_group"], img_summary["stratum"]))

    tr_imgs = set(img_summary.iloc[tr_idx]["image_group"].tolist())
    va_imgs = set(img_summary.iloc[va_idx]["image_group"].tolist())

    trn = df[df["image_group"].isin(tr_imgs)].reset_index(drop=True)
    val = df[df["image_group"].isin(va_imgs)].reset_index(drop=True)
    return trn, val


def camera_split(
    df: pd.DataFrame,
    val_cam_keys: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """카메라 단위 OOD 분할.

    특정 카메라로 찍힌 인스턴스 전체를 validation으로 분리한다.
    test set이 학습 시 보지 못한 카메라에서 찍혔다는 대회 조건을 모사하는
    가장 현실적인 split 전략이다.

    Parameters
    ----------
    df : pd.DataFrame
        ``cam_key`` 컬럼이 있는 DataFrame.
        :func:`parse_image_metadata` 호출 후 사용할 것.
    val_cam_keys : list[str] | None, optional
        validation으로 분리할 카메라 식별자 리스트.
        ``None``이면 기본값 ``["1_orb_cam2", "2_orb_cam1"]`` 사용.

        기본값 선택 근거:
        - 두 pen에서 각 1개 orb 카메라 → val에 두 pen 모두 포함
        - val: ~4,305 인스턴스 (18.8%), train: ~18,629 인스턴스
        - train에는 orb 1개 + turret 2개 남아 multi-view diversity 유지

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(train_df, val_df)`` — 각각 ``reset_index(drop=True)`` 적용.

    Raises
    ------
    ValueError
        ``cam_key`` 컬럼이 없을 때, 또는 지정한 cam_key가
        DataFrame에 존재하지 않을 때.

    Notes
    -----
    이 split에서는 val_frac 파라미터가 없으며, val 크기는
    선택된 카메라의 인스턴스 수에 의해 결정된다.
    """
    if "cam_key" not in df.columns:
        raise ValueError(
            "'cam_key' 컬럼이 없습니다. parse_image_metadata()를 먼저 호출하세요."
        )

    if val_cam_keys is None:
        val_cam_keys = _DEFAULT_VAL_CAM_KEYS

    available = set(df["cam_key"].unique())
    unknown = set(val_cam_keys) - available
    if unknown:
        raise ValueError(
            f"지정한 cam_key가 데이터에 없습니다: {unknown}. "
            f"사용 가능한 cam_key: {sorted(available)}"
        )

    val_mask = df["cam_key"].isin(val_cam_keys)
    trn = df[~val_mask].reset_index(drop=True)
    val = df[val_mask].reset_index(drop=True)
    return trn, val
