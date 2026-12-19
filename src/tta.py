"""Test-Time Augmentation (TTA) 모듈.

추론 시 여러 augmentation 변형의 softmax 확률을 평균해
예측 안정성을 높인다.

지원하는 TTA 변형:
- original: 원본 이미지 (항상 포함)
- hflip: 수평 반전 (Lateral_lying_left ↔ Lateral_lying_right 확률 swap)
- vflip: 수직 반전
- rotate180: 180° 회전 (hflip + vflip)
- multiscale: 여러 스케일로 리사이즈 후 예측 평균
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


# Lateral_lying_left(0) ↔ Lateral_lying_right(1) swap 인덱스
# 5-class 순서: [Lat_L=0, Lat_R=1, Sitting=2, Standing=3, Sternal=4]
_HFLIP_SWAP_IDX = [1, 0, 2, 3, 4]

# 지원하는 TTA 메서드 목록
AVAILABLE_METHODS = ("hflip", "vflip", "rotate180", "multiscale")


# ---------------------------------------------------------------------------
# 확률 예측 헬퍼
# ---------------------------------------------------------------------------

def _predict_probs_flat(
    model: torch.nn.Module,
    images: torch.Tensor,
) -> torch.Tensor:
    """flat head 모델의 5-class softmax 확률을 반환한다."""
    logits = model(images)
    return F.softmax(logits, dim=1)


def _predict_probs_hier(
    model: torch.nn.Module,
    images: torch.Tensor,
    hier_structure: int,
) -> torch.Tensor:
    """hierarchical head 모델의 5-class softmax 확률을 반환한다."""
    logits = model(images)
    p_c = F.softmax(logits["coarse"], dim=1)

    if hier_structure == 1:
        p_l = F.softmax(logits["lateral"], dim=1)
        p5 = torch.stack(
            [
                p_c[:, 0] * p_l[:, 0],  # Lat_L
                p_c[:, 0] * p_l[:, 1],  # Lat_R
                p_c[:, 2],              # Sitting
                p_c[:, 3],              # Standing
                p_c[:, 1],              # Sternal
            ],
            dim=1,
        )
    elif hier_structure == 2:
        p_ly = F.softmax(logits["lying"], dim=1)
        p5 = torch.stack(
            [
                p_c[:, 2] * p_ly[:, 0],  # Lat_L
                p_c[:, 2] * p_ly[:, 1],  # Lat_R
                p_c[:, 0],               # Sitting
                p_c[:, 1],               # Standing
                p_c[:, 2] * p_ly[:, 2],  # Sternal
            ],
            dim=1,
        )
    elif hier_structure == 3:
        p_ly = F.softmax(logits["lying"], dim=1)
        p_l = F.softmax(logits["lateral"], dim=1)
        p5 = torch.stack(
            [
                p_c[:, 2] * p_ly[:, 1] * p_l[:, 0],  # Lat_L
                p_c[:, 2] * p_ly[:, 1] * p_l[:, 1],  # Lat_R
                p_c[:, 0],                             # Sitting
                p_c[:, 1],                             # Standing
                p_c[:, 2] * p_ly[:, 0],                # Sternal
            ],
            dim=1,
        )
    else:
        raise ValueError(f"지원하지 않는 hier_structure: {hier_structure}")

    return p5


def _get_probs(
    model: torch.nn.Module,
    images: torch.Tensor,
    is_hierarchical: bool,
    hier_structure: int,
) -> torch.Tensor:
    """모델 타입에 따라 5-class softmax 확률을 반환한다."""
    if is_hierarchical:
        return _predict_probs_hier(model, images, hier_structure)
    return _predict_probs_flat(model, images)


# ---------------------------------------------------------------------------
# TTA augmentation 적용 함수들
# ---------------------------------------------------------------------------

def _apply_hflip(images: torch.Tensor) -> torch.Tensor:
    """수평 반전."""
    return torch.flip(images, dims=[-1])


def _apply_vflip(images: torch.Tensor) -> torch.Tensor:
    """수직 반전."""
    return torch.flip(images, dims=[-2])


def _apply_rotate180(images: torch.Tensor) -> torch.Tensor:
    """180° 회전 (hflip + vflip)."""
    return torch.flip(images, dims=[-2, -1])


def _apply_multiscale(
    images: torch.Tensor, scale: float
) -> torch.Tensor:
    """스케일 변환.

    이미지를 scale 배율로 리사이즈한 뒤 원래 크기로 복원한다.
    scale > 1.0: 확대 후 center crop 효과 (중심부 확대)
    scale < 1.0: 축소 후 padding 효과 (더 넓은 context)
    """
    _, _, H, W = images.shape
    new_H = int(round(H * scale))
    new_W = int(round(W * scale))

    scaled = F.interpolate(
        images, size=(new_H, new_W), mode="bilinear", align_corners=False
    )

    if scale >= 1.0:
        y0 = (new_H - H) // 2
        x0 = (new_W - W) // 2
        return scaled[:, :, y0 : y0 + H, x0 : x0 + W]
    else:
        pad_y = (H - new_H) // 2
        pad_x = (W - new_W) // 2
        pad_y2 = H - new_H - pad_y
        pad_x2 = W - new_W - pad_x
        return F.pad(scaled, (pad_x, pad_x2, pad_y, pad_y2), value=0.0)


def _swap_probs_for_hflip(probs: torch.Tensor) -> torch.Tensor:
    """hflip 시 Lat_L(0) ↔ Lat_R(1) 확률 swap."""
    return probs[:, _HFLIP_SWAP_IDX]


# ---------------------------------------------------------------------------
# 단일 pass 추론 (한 가지 변형으로 전체 데이터 순회)
# ---------------------------------------------------------------------------

def _run_single_pass(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    is_hierarchical: bool,
    hier_structure: int,
    use_amp: bool,
    aug_fn: Callable[[torch.Tensor], torch.Tensor] | None,
    swap_lr: bool,
    desc: str,
) -> tuple[list[str], torch.Tensor]:
    """하나의 augmentation 변형으로 전체 test_loader를 순회하며 확률을 수집한다.

    Returns
    -------
    tuple[list[str], torch.Tensor]
        (row_ids, probs) — probs shape: (N_total, 5)
    """
    row_ids: list[str] = []
    probs_chunks: list[torch.Tensor] = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc=desc, dynamic_ncols=True):
            images = batch["image"].to(device, non_blocking=True)

            if aug_fn is not None:
                images = aug_fn(images)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                probs = _get_probs(model, images, is_hierarchical, hier_structure)

            if swap_lr:
                probs = _swap_probs_for_hflip(probs)

            probs_chunks.append(probs.cpu())
            row_ids.extend(list(batch["row_id"]))

    return row_ids, torch.cat(probs_chunks, dim=0)


# ---------------------------------------------------------------------------
# 메인 TTA 함수
# ---------------------------------------------------------------------------

def tta_predict(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    is_hierarchical: bool = False,
    hier_structure: int = 1,
    use_amp: bool = False,
    methods: Sequence[str] = ("hflip",),
    multiscale_factors: Sequence[float] = (0.875, 1.125),
    merge: str = "mean",
) -> tuple[list[str], list[int]]:
    """TTA를 적용해 테스트 세트 예측을 수행한다.

    각 augmentation 변형마다 별도 pass로 전체 데이터를 순회하며,
    개별 progress bar를 표시한다.

    Parameters
    ----------
    model : torch.nn.Module
        평가 모드(.eval())로 설정된 모델.
    test_loader : DataLoader
        테스트 DataLoader.
    device : torch.device
        추론 디바이스.
    is_hierarchical : bool, optional
        hierarchical head 모델 여부. 기본값 False.
    hier_structure : int, optional
        계층 구조 번호 (1/2/3). is_hierarchical=True일 때만 사용.
        기본값 1.
    use_amp : bool, optional
        AMP autocast 사용 여부. 기본값 False.
    methods : Sequence[str], optional
        적용할 TTA 메서드 리스트. 기본값 ``("hflip",)``.
        사용 가능: ``"hflip"``, ``"vflip"``, ``"rotate180"``, ``"multiscale"``.
    multiscale_factors : Sequence[float], optional
        multiscale TTA에서 사용할 스케일 팩터 리스트.
        1.0은 original과 동일하므로 자동 제외된다.
        기본값 ``(0.875, 1.125)``.
    merge : str, optional
        확률 집계 방식. ``"mean"`` 또는 ``"max"``. 기본값 ``"mean"``.

    Returns
    -------
    tuple[list[str], list[int]]
        (row_ids, predictions) 튜플.
    """
    for m in methods:
        if m not in AVAILABLE_METHODS:
            raise ValueError(
                f"지원하지 않는 TTA 메서드: {m!r}. "
                f"사용 가능: {AVAILABLE_METHODS}"
            )

    ms_factors = [s for s in multiscale_factors if s != 1.0] if "multiscale" in methods else []

    # (aug_fn, swap_lr, label) 형태로 pass 목록 구성
    passes: list[tuple[Callable | None, bool, str]] = []
    passes.append((None, False, "original"))

    if "hflip" in methods:
        passes.append((_apply_hflip, True, "hflip"))
    if "vflip" in methods:
        passes.append((_apply_vflip, False, "vflip"))
    if "rotate180" in methods:
        passes.append((_apply_rotate180, True, "rotate180"))
    for s in ms_factors:
        passes.append((lambda img, _s=s: _apply_multiscale(img, _s), False, f"scale={s}"))

    n_passes = len(passes)
    model.eval()

    print(f"TTA: {n_passes}개 변형 추론 시작 — {[p[2] for p in passes]}")

    all_probs: list[torch.Tensor] = []
    row_ids: list[str] = []

    for i, (aug_fn, swap_lr, label) in enumerate(passes):
        desc = f"  [{i + 1}/{n_passes}] {label}"
        rid, probs = _run_single_pass(
            model=model,
            test_loader=test_loader,
            device=device,
            is_hierarchical=is_hierarchical,
            hier_structure=hier_structure,
            use_amp=use_amp,
            aug_fn=aug_fn,
            swap_lr=swap_lr,
            desc=desc,
        )
        all_probs.append(probs)
        if i == 0:
            row_ids = rid

    # 확률 집계: (n_passes, N_total, 5)
    stacked = torch.stack(all_probs, dim=0)
    if merge == "max":
        probs_merged = stacked.max(dim=0).values
    else:
        probs_merged = stacked.mean(dim=0)

    preds = probs_merged.argmax(dim=1).numpy().tolist()

    print(f"TTA 완료: {n_passes}개 변형 × {len(preds)} 샘플 → merge={merge}")
    return row_ids, preds
