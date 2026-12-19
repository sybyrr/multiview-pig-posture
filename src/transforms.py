"""이미지 augmentation 파이프라인 모듈.

albumentations 기반으로 학습/검증용 transform을 제공한다.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_train_transform(
    img_size: int = 224,
    color_jitter_p: float = 0.8,
    brightness: float = 0.20,
    contrast: float = 0.20,
    saturation: float = 0.15,
    hue: float = 0.05,
    grayscale_p: float = 0.10,
    blur_p: float = 0.10,
    blur_limit: tuple[int, int] = (3, 7),
    affine_p: float = 0.35,
    affine_translate: float = 0.05,
    affine_rotate: tuple[float, float] = (-10.0, 10.0),
    affine_scale: tuple[float, float] = (0.9, 1.1),
    coarse_dropout_p: float = 0.25,
    coarse_dropout_num_holes: tuple[int, int] = (1, 4),
    coarse_dropout_height: tuple[float, float] = (0.05, 0.15),
    coarse_dropout_width: tuple[float, float] = (0.05, 0.15),
) -> A.Compose:
    """학습용 augmentation 파이프라인을 생성한다.

    이미지를 정사각형으로 패딩(aspect ratio 유지)한 뒤
    색상·기하학·노이즈 계열 augmentation을 적용하고 ImageNet 정규화한다.

    Parameters
    ----------
    img_size : int, optional
        출력 이미지 크기(정사각형). 기본값 224.
    color_jitter_p : float, optional
        ColorJitter 적용 확률. 기본값 0.8.
    brightness : float, optional
        밝기 변화 범위 (±brightness). 기본값 0.20.
    contrast : float, optional
        대비 변화 범위. 기본값 0.20.
    saturation : float, optional
        채도 변화 범위. 기본값 0.15.
    hue : float, optional
        색조 변화 범위. 기본값 0.05.
    grayscale_p : float, optional
        흑백 변환 확률. 기본값 0.10.
    blur_p : float, optional
        가우시안 블러 적용 확률. 기본값 0.10.
    blur_limit : tuple[int, int], optional
        가우시안 블러 커널 크기 범위. 기본값 (3, 7).
    affine_p : float, optional
        어파인 변환 적용 확률. 기본값 0.35.
    affine_translate : float, optional
        어파인 이동 비율 (±translate_percent). 기본값 0.05.
    affine_rotate : tuple[float, float], optional
        회전 각도 범위 (degrees). 기본값 (-10.0, 10.0).
    affine_scale : tuple[float, float], optional
        스케일 범위. 기본값 (0.9, 1.1).
    coarse_dropout_p : float, optional
        CoarseDropout 적용 확률. 기본값 0.25.
    coarse_dropout_num_holes : tuple[int, int], optional
        드롭아웃 구멍 수 범위 (min, max). 기본값 (1, 4).
    coarse_dropout_height : tuple[float, float], optional
        드롭아웃 구멍 높이 비율 범위 (이미지 높이 대비). 기본값 (0.05, 0.15).
    coarse_dropout_width : tuple[float, float], optional
        드롭아웃 구멍 너비 비율 범위 (이미지 너비 대비). 기본값 (0.05, 0.15).

    Returns
    -------
    A.Compose
        ``{"image": np.ndarray}`` 형태로 호출하는 albumentations Compose 파이프라인.
        출력 tensor shape: ``(3, img_size, img_size)``, dtype: float32.

    Notes
    -----
    **Horizontal flip 미포함**: Lateral_lying_left(0)와 Lateral_lying_right(1)는
    수평 반전 시 label을 맞바꿔야 하므로, flip은 이 transform에 포함하지 않는다.
    flip augmentation이 필요하다면 :class:`~src.dataset.PigCropDataset`의
    ``use_hflip`` 옵션을 사용한다 (label swap을 함께 처리한다).
    """
    return A.Compose(
        [
            # 정사각형 패딩 (aspect ratio 유지, 검은색 패딩)
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=0,  # cv2.BORDER_CONSTANT
                fill=0,  # 검은색 패딩 (albumentations 2.x API)
            ),
            # 색상 augmentation
            A.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue,
                p=color_jitter_p,
            ),
            A.ToGray(p=grayscale_p),
            A.GaussianBlur(blur_limit=blur_limit, p=blur_p),
            # 기하학 augmentation
            A.Affine(
                translate_percent={
                    "x": (-affine_translate, affine_translate),
                    "y": (-affine_translate, affine_translate),
                },
                rotate=affine_rotate,
                scale=affine_scale,
                p=affine_p,
            ),
            # 노이즈/드롭아웃
            A.CoarseDropout(
                num_holes_range=coarse_dropout_num_holes,
                hole_height_range=coarse_dropout_height,
                hole_width_range=coarse_dropout_width,
                p=coarse_dropout_p,
            ),
            # 정규화 + tensor 변환
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_val_transform(img_size: int = 224) -> A.Compose:
    """검증/테스트용 결정론적 transform 파이프라인을 생성한다.

    augmentation 없이 정사각형 패딩과 ImageNet 정규화만 수행한다.
    TTA(Test Time Augmentation)에서도 이 transform을 base로 사용한다.

    Parameters
    ----------
    img_size : int, optional
        출력 이미지 크기(정사각형). 기본값 224.

    Returns
    -------
    A.Compose
        ``{"image": np.ndarray}`` 형태로 호출하는 albumentations Compose 파이프라인.
        출력 tensor shape: ``(3, img_size, img_size)``, dtype: float32.

    Notes
    -----
    TTA를 위한 다른 pad_ratio 적용은 :class:`~src.dataset.PigCropDataset`의
    ``pad_ratio`` 파라미터로 제어하며, transform 파이프라인에서는 처리하지 않는다.
    """
    return A.Compose(
        [
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(
                min_height=img_size,
                min_width=img_size,
                border_mode=0,
                fill=0,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
