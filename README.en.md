# Multi-view Pig Posture Recognition

[![English](https://img.shields.io/badge/Language-English-blue)](README.en.md)
[![Korean](https://img.shields.io/badge/Language-Korean-red)](README.md)

This project trains a model that classifies a pig's posture into five classes from barn camera images. The goal is for the model to work on images from cameras it never saw during training.
It was the final project for COSE471 Data Science at Korea University. We entered the [Kaggle competition](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition) as a team of three.

## Results

| Model | Validation macro-F1 | Kaggle macro-F1 |
|---|:---:|:---:|
| Baseline (ConvNeXt, random split) | 0.926 | 0.513 |
| New baseline (camera-based split, 60 extra training images, weighted sampling, horizontal flip) | 0.556 | 0.636 |
| ConvNeXt V2 + hierarchical head | 0.676 | 0.709 |
| + TTA (test-time augmentation) | – | 0.720 |
| + 5-fold ensemble | – | 0.780 |
| + Brightness augmentation (final) | – | **0.792** |

- Macro-F1, the competition metric, is the unweighted average of the F1 scores of the five classes.
- The models do not share the same validation split, so their validation scores cannot be compared directly. "–" means that no score was recorded.
- The brightness augmentation code used in the final model is not in this repository yet.

<details>
<summary><b>Validation F1 per class</b></summary>
<br>

| Model | Lateral left | Lateral right | Sitting | Standing | Sternal |
|---|:---:|:---:|:---:|:---:|:---:|
| Baseline (random split) | 0.95 | 0.94 | 0.82 | 0.99 | 0.94 |
| New baseline (camera-based split) | 0.78 | 0.45 | 0.06 | 0.86 | 0.63 |
| ConvNeXt V2 + hierarchical head | 0.87 | 0.67 | 0.21 | 0.90 | 0.73 |

</details>

## Key Challenges

These are the five postures to classify. The competition provides the bounding box of every pig, so the model only predicts the posture of the pig in each cropped image.

| | Lateral left<br>(on its left side) | Lateral right<br>(on its right side) | Sitting | Standing | Sternal<br>(on its chest) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **Training images** | <img src="assets/train_left.jpg" width="130" alt="train, lateral left"> | <img src="assets/train_right.jpg" width="130" alt="train, lateral right"> | <img src="assets/train_sitting.jpg" width="130" alt="train, sitting"> | <img src="assets/train_standing.jpg" width="130" alt="train, standing"> | <img src="assets/train_sternal.jpg" width="130" alt="train, sternal"> |
| **Test images** | <img src="assets/test_left.jpg" width="130" alt="test, lateral left"> | <img src="assets/test_right.jpg" width="130" alt="test, lateral right"> | <img src="assets/test_sitting.jpg" width="130" alt="test, sitting"> | <img src="assets/test_standing.jpg" width="130" alt="test, standing"> | <img src="assets/test_sternal.jpg" width="130" alt="test, sternal"> |

- **Different cameras for training and test:** Five cameras recorded the basic training set, and three other cameras recorded the test set. Viewing angle and brightness vary by camera, and the pigs in the test images do not appear in the training set.
- **Two submissions per day:** Kaggle accepted only two submissions per day, so we needed a validation score we could trust to compare models without submitting them. However, our first baseline had a validation score of 0.926 and a Kaggle score of only 0.513.
- **Class imbalance:** The basic training set has 680 Sitting examples and 9,617 Standing examples, a ratio of about 1 to 14. Macro-F1 weights every class equally, so failing on Sitting lowers the score considerably.

## Method

### Training

- **Camera-based validation set:** Our first baseline split the pigs at random, so pigs from the same image ended up in both the training and validation sets. We instead chose some of the cameras and used all of their images only for validation. With the model evaluated on cameras it has not seen, the gap between the validation and Kaggle scores fell from 0.41 to 0.08.
- **60 images from the test cameras:** The competition also provides a version of the training set with these 60 extra images. Training the same baseline on it raised the Kaggle score from 0.513 to 0.564.
- **Hierarchical head:** Instead of choosing among five postures at once, the model groups similar postures and classifies them in three stages. The backbone is ConvNeXt V2 Tiny.

  | Stage | Postures to separate | Pigs used for training |
  |:---:|---|---|
  | 1 | Sitting / Standing / Lying | All pigs |
  | 2 | Sternal / Lateral | Lying pigs |
  | 3 | Left / Right | Pigs lying on their side |

  The three heads are trained together on the sum of the cross-entropy losses of the stages.

- **Horizontal flip with label swap:** Flipping an image of a pig lying on its left side turns it into a pig lying on its right side. We therefore swap the Left and Right labels whenever an image is flipped.
- **Weighted sampling:** Images from small classes such as Sitting are drawn more often during training.
- **Brightness augmentation:** The test images are generally brighter than the training images, so we randomly changed the brightness of the training images only upward.
- **5-fold training:** We trained five models, each using a different one of the five basic training cameras as the validation set.

### Inference

- **Soft routing:** If stage 1 commits to a single posture, later stages cannot correct a wrong choice. We instead multiply the stage probabilities $`p_1, p_2, p_3`$ to get the probability of each of the five classes, and pick the highest.

```math
\begin{aligned}
P(\text{Lateral left}) &= p_1(\text{Lying})\,p_2(\text{Lateral})\,p_3(\text{Left}) \\
P(\text{Lateral right}) &= p_1(\text{Lying})\,p_2(\text{Lateral})\,p_3(\text{Right}) \\
P(\text{Sternal}) &= p_1(\text{Lying})\,p_2(\text{Sternal}) \\
P(\text{Sitting}) &= p_1(\text{Sitting}), \quad P(\text{Standing}) = p_1(\text{Standing})
\end{aligned}
```

- **TTA (Test-Time Augmentation):** The model predicts several slightly changed versions of the same image, such as a horizontal flip, and we average the probabilities. For flipped images, the Left and Right probabilities are swapped before averaging.
- **5-fold ensemble:** The final posture comes from the average of the probabilities of the five models from 5-fold training.

The model and training code is in [`notebooks/`](notebooks), data processing and TTA are in [`src/`](src), and the settings are in [`config/`](config).

## Contributions & Limitations

**Contributions**

- Our team raised the Kaggle macro-F1 from 0.513 with the baseline to 0.792 with the final model.

**Limitations**

- **Too little Sitting data:** Sitting makes up only 3% of the basic training set. Even for the ConvNeXt V2 + hierarchical head model, its validation F1 is 0.21, the lowest of the five classes.
- **Reliability of the validation score:** The Kaggle scores of the five models from 5-fold training ranged from 0.530 to 0.760. The postures a model confuses depend on the camera, and the validation score alone did not reveal this in advance.
- **Too few training images from the test cameras:** There are only 60 of them, about 2% of all training images, which was not enough to adapt the model to the test environment.

## Usage

You need an NVIDIA GPU and a CUDA build of PyTorch. Download the data from the [Kaggle competition page](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition/data) and place it in `data/` as follows.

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

# Single model: ConvNeXt V2 + hierarchical head
jupyter nbconvert --to notebook --execute --inplace notebooks/train_single_model.ipynb

# 5-fold training and ensemble (with TTA)
jupyter nbconvert --to notebook --execute --inplace notebooks/train_kfold_ensemble.ipynb
```

Trained models and submission CSV files are saved in `checkpoints/final/`.
We rewrote [`config/kfold_ensemble.yaml`](config/kfold_ensemble.yaml) based on the single-model settings, so its results may differ from the scores in the table above.

## References

- Competition and data: A. Bhujel, M. Bashar, J. Siegford, B. Madonna, D. Morris, [Multi-view Pig Posture Recognition](https://www.kaggle.com/competitions/multi-view-pig-posture-recognition), Kaggle, 2026
- Example images: [Viewpoint-Aware Pig Posture Recognition Dataset](https://huggingface.co/datasets/anilbhujel/viewpoint-aware-pig-posture-recognition) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped around the pigs)
- Backbone: [ConvNeXt](https://arxiv.org/abs/2201.03545), [ConvNeXt V2](https://arxiv.org/abs/2301.00808)
- Pretrained weights: [timm/convnextv2_tiny.fcmae_ft_in22k_in1k](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k) (CC BY-NC 4.0)
