# Multi-view Pig Posture Recognition

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

돼지우리에 설치된 카메라 사진을 보고 돼지의 자세를 5가지로 분류하는 모델을 만든 프로젝트입니다. 모델이 학습할 때 보지 못한 카메라의 사진에서도 자세를 잘 맞히는 것이 목표입니다.
고려대학교 COSE471 데이터과학 수업의 파이널 프로젝트로, 3명이 한 팀으로 [Kaggle 대회](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition)에 참가했습니다.

## 결과

| 모델 | Validation macro-F1 | Kaggle macro-F1 |
|---|:---:|:---:|
| Baseline (ConvNeXt, random split) | 0.926 | 0.513 |
| 새 baseline (카메라 단위 split, 학습 사진 60장 추가, weighted sampling, 좌우 반전) | 0.556 | 0.636 |
| ConvNeXt V2 + 계층 분류 head | 0.676 | 0.709 |
| + TTA (test-time augmentation) | – | 0.720 |
| + 5-fold ensemble | – | 0.780 |
| + 밝기 augmentation (최종) | – | **0.792** |

- Macro-F1은 5개 class의 F1 score를 같은 비중으로 평균한 값이며, 대회의 평가 지표입니다.
- 모델마다 validation set을 나눈 방식이 달라서 validation 점수끼리는 직접 비교할 수 없습니다. "–"는 기록이 남아 있지 않은 점수입니다.
- 최종 모델에 쓴 밝기 augmentation 코드는 아직 이 저장소에 없습니다.

<details>
<summary><b>Class별 validation F1</b></summary>
<br>

| 모델 | Lateral left | Lateral right | Sitting | Standing | Sternal |
|---|:---:|:---:|:---:|:---:|:---:|
| Baseline (random split) | 0.95 | 0.94 | 0.82 | 0.99 | 0.94 |
| 새 baseline (카메라 단위 split) | 0.78 | 0.45 | 0.06 | 0.86 | 0.63 |
| ConvNeXt V2 + 계층 분류 head | 0.87 | 0.67 | 0.21 | 0.90 | 0.73 |

</details>

## 핵심 Challenge

아래는 분류할 5가지 자세입니다. 돼지의 위치(bounding box)는 대회에서 제공하므로, 모델은 잘라 낸 사진 속 돼지의 자세만 예측합니다.

| | Lateral left<br>(왼쪽으로 누움) | Lateral right<br>(오른쪽으로 누움) | Sitting<br>(앉음) | Standing<br>(섬) | Sternal<br>(엎드림) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **학습 사진** | <img src="assets/train_left.jpg" width="130" alt="train, lateral left"> | <img src="assets/train_right.jpg" width="130" alt="train, lateral right"> | <img src="assets/train_sitting.jpg" width="130" alt="train, sitting"> | <img src="assets/train_standing.jpg" width="130" alt="train, standing"> | <img src="assets/train_sternal.jpg" width="130" alt="train, sternal"> |
| **Test 사진** | <img src="assets/test_left.jpg" width="130" alt="test, lateral left"> | <img src="assets/test_right.jpg" width="130" alt="test, lateral right"> | <img src="assets/test_sitting.jpg" width="130" alt="test, sitting"> | <img src="assets/test_standing.jpg" width="130" alt="test, standing"> | <img src="assets/test_sternal.jpg" width="130" alt="test, sternal"> |

- **학습과 test의 카메라 차이:** 기본 학습 데이터는 카메라 5대로 찍었고, test data는 다른 카메라 3대로 찍었습니다. 촬영 각도와 밝기가 카메라마다 다르고, test 사진에는 학습 데이터에 없는 돼지가 나옵니다.
- **하루 두 번으로 제한된 제출:** Kaggle에는 예측 결과를 하루에 두 번만 제출할 수 있었습니다. 제출하지 않고도 어떤 모델이 더 나은지 판단하려면 믿을 만한 validation score가 필요했습니다. 그런데 처음 만든 baseline은 validation score가 0.926인데도 Kaggle 점수는 0.513이었습니다.
- **Class 불균형:** 기본 학습 데이터에서 Sitting은 680개뿐이고, Standing은 그 약 14배인 9,617개입니다. Macro-F1은 모든 class를 같은 비중으로 평균하므로, 모델이 Sitting을 못 맞히면 점수가 크게 떨어집니다.

## 핵심 설계

### 학습

- **카메라 단위 validation set:** 처음 baseline에서는 돼지를 무작위로 나눠서(random split), 같은 사진에 찍힌 돼지들이 train set과 validation set에 함께 들어갔습니다. 그래서 일부 카메라를 골라 그 카메라의 사진을 모두 validation set에만 넣었습니다. 모델을 처음 보는 카메라로 평가하게 되면서, validation score와 Kaggle 점수의 차이가 0.41에서 0.08로 줄었습니다.
- **Test 카메라로 찍은 사진 60장:** 대회는 기본 학습 데이터에 이 60장을 더한 데이터도 제공합니다. 같은 baseline을 이 데이터로 학습하자 Kaggle 점수가 0.513에서 0.564로 올랐습니다.
- **계층 분류 head:** 5가지 자세를 한 번에 고르는 대신, 비슷한 자세끼리 묶어 세 단계로 나눠 분류합니다. Backbone은 ConvNeXt V2 Tiny입니다.

  | 단계 | 구분하는 자세 | 학습에 쓰는 돼지 |
  |:---:|---|---|
  | 1 | Sitting / Standing / Lying | 모든 돼지 |
  | 2 | Sternal / Lateral | 누운 돼지 |
  | 3 | Left / Right | 옆으로 누운 돼지 |

  각 단계의 cross-entropy loss를 더해 세 head를 함께 학습합니다.

- **Label을 함께 바꾸는 좌우 반전:** 왼쪽으로 누운 돼지의 사진을 좌우로 뒤집으면 오른쪽으로 누운 돼지가 됩니다. 그래서 사진을 뒤집을 때 Left와 Right label도 서로 바꿨습니다.
- **Weighted sampling:** Sitting처럼 데이터가 적은 class의 사진을 더 자주 뽑아 학습했습니다.
- **밝기 augmentation:** Test 사진이 학습 사진보다 대체로 밝아서, 학습 사진의 밝기를 높이는 방향으로만 무작위로 바꿨습니다.
- **5-fold 학습:** 기본 학습 데이터를 찍은 카메라 5대를 한 대씩 번갈아 validation set으로 두고 모델 5개를 학습했습니다.

### 추론

- **Soft routing:** 1단계에서 자세 하나를 확정하면, 그 예측이 틀렸을 때 다음 단계에서 바로잡을 수 없습니다. 그래서 각 단계의 확률 $`p_1, p_2, p_3`$을 곱해 5개 class의 확률을 구하고, 확률이 가장 높은 class를 고릅니다.

```math
\begin{aligned}
P(\text{Lateral left}) &= p_1(\text{Lying})\,p_2(\text{Lateral})\,p_3(\text{Left}) \\
P(\text{Lateral right}) &= p_1(\text{Lying})\,p_2(\text{Lateral})\,p_3(\text{Right}) \\
P(\text{Sternal}) &= p_1(\text{Lying})\,p_2(\text{Sternal}) \\
P(\text{Sitting}) &= p_1(\text{Sitting}), \quad P(\text{Standing}) = p_1(\text{Standing})
\end{aligned}
```

- **TTA (Test-Time Augmentation):** 같은 사진을 좌우로 뒤집는 등 조금씩 바꿔 여러 번 예측하고, 그 확률을 평균합니다. 뒤집은 사진에서 나온 Left와 Right의 확률은 서로 바꿔서 더합니다.
- **5-fold ensemble:** 5-fold로 학습한 모델 5개의 확률을 평균해 최종 자세를 정합니다.

모델과 학습 코드는 [`notebooks/`](notebooks), 데이터 처리와 TTA 코드는 [`src/`](src), 설정값은 [`config/`](config)에 있습니다.

## Contribution & Limitations

**Contribution**

- 우리 팀은 Kaggle macro-F1을 baseline의 0.513에서 최종 0.792로 올렸습니다.

**Limitations**

- **Sitting 데이터 부족:** Sitting은 기본 학습 데이터의 3%뿐입니다. ConvNeXt V2 + 계층 분류 head 모델에서도 Sitting의 validation F1은 0.21로, 5개 class 중 가장 낮습니다.
- **Validation score의 신뢰성:** 5-fold로 학습한 모델 5개의 Kaggle 점수는 0.530부터 0.760까지 크게 달랐습니다. 카메라마다 모델이 헷갈리는 자세가 다른데, validation score만으로는 이를 미리 알 수 없었습니다.
- **Test 카메라로 찍은 학습 사진 부족:** Test 카메라로 찍은 학습 사진은 60장으로, 전체 학습 사진의 약 2%입니다. 이 사진이 너무 적어서 모델을 test 환경에 충분히 맞추지 못했습니다.

## 실행법

NVIDIA GPU와 CUDA용 PyTorch가 필요합니다. [Kaggle 대회 페이지](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition/data)에서 데이터를 받아 `data/` 폴더에 아래처럼 넣습니다.

```text
data/
├── train1_images/
├── train2_images/
├── test_images/
├── train2.csv
├── test.csv
└── sample_submission.csv
```

```bash
pip install -r requirements.txt

# 단일 모델: ConvNeXt V2 + 계층 분류 head
jupyter nbconvert --to notebook --execute --inplace notebooks/train_single_model.ipynb

# 5-fold 학습과 ensemble (TTA 포함)
jupyter nbconvert --to notebook --execute --inplace notebooks/train_kfold_ensemble.ipynb
```

학습된 모델과 제출용 CSV는 `checkpoints/final/`에 저장됩니다.
[`config/kfold_ensemble.yaml`](config/kfold_ensemble.yaml)은 단일 모델의 설정을 바탕으로 다시 작성한 파일이라, 실행 결과가 위 표의 점수와 다를 수 있습니다.

## 참고자료

- 대회와 데이터: A. Bhujel, M. Bashar, J. Siegford, B. Madonna, D. Morris, [Multi-view Pig Posture Recognition](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition), Kaggle, 2026
- 예시 사진: [Viewpoint-Aware Pig Posture Recognition Dataset](https://huggingface.co/datasets/anilbhujel/viewpoint-aware-pig-posture-recognition) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), 돼지가 있는 부분을 잘라서 사용)
- Backbone: [ConvNeXt](https://arxiv.org/abs/2201.03545), [ConvNeXt V2](https://arxiv.org/abs/2301.00808)
- 사전학습 가중치: [timm/convnextv2_tiny.fcmae_ft_in22k_in1k](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k) (CC BY-NC 4.0)
