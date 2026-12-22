# Social Media-Based Travel Trend Prediction with Deepfake Content Filtering

Two tools for travellers: one forecasts when Indian destinations are popular, the other checks whether a travel photo is real or AI-generated, and marks edited regions.

> **Status:** both modules work as notebooks. Joining them into one Streamlit app is still planned.

## What changed from the synopsis
- Trend data is **Google Trends only** (no social posts or sentiment scoring).
- The detector works on **images only** (no video).
- CIFAKE was replaced by **ArtiFact plus our own travel photos**.
- Added: locating the AI-edited part of a photo.

## Notebooks
| Notebook | Purpose |
|---|---|
| `social_media_trend_forecasting.ipynb` | Forecasting and month-wise recommendations |
| `deepfake_phase_a_xception.ipynb` | Xception training (run first) |
| `deepfake_phase_b_clip_analysis.ipynb` | CLIP detector and evaluation (run after restarting the session) |
| `ai_region_unet.ipynb` | Locates edited regions with a U-Net |
| `ai_region_fusion.ipynb` | Fuses U-Net and TruFor |

## 1. Travel trend forecasting
Five years of weekly Google Trends data (India), converted to 60 monthly values for 99 destinations. Models are compared with walk-forward validation, and the last 12 months are held out for the final test.

The selected model is the **average of a global gradient-boosting model and the seasonal average**:

| Test method | Mean normalised error (lower is better) |
|---|---|
| **Global GBM + seasonal average** | **0.176** |
| Prophet + seasonal average | 0.179 |
| Seasonal naive (baseline) | 0.187 |
| SARIMA | 0.232 |

It finds 73% of each destination's three busiest months. The gain over the baseline is small.

## 2. Real vs AI-generated detection
Training data: a sample of [ArtiFact](https://www.kaggle.com/datasets/awsaf49/artifact-dataset) (11,200 training images) plus our own photos (612 for development, 100 locked for testing).

| Model | Accuracy on 100 locked photos | AUC |
|---|---|---|
| Xception, ArtiFact only | 56% | 0.544 |
| Xception + own photos | 74% | 0.810 |
| Xception, native 224 px patches + own photos | 85% | 0.913 |
| CLIP + logistic regression, ArtiFact only | 52% | 0.634 |
| **CLIP + logistic regression + own photos (final)** | **98%** (95% CI 93–99) | 0.995 |
| Same, also trained on degraded copies | 95% | 0.994 |

Adding our own photos made the largest difference: ArtiFact alone does not transfer to them.

![Accuracy comparison](figures/accuracy_bars.png)
![ROC curves](figures/roc_locked_test.png)

## 3. Locating the edited region
Tested on 50 generated edits (A) and 40 real edits (B), images as stored.

| Method | Test set | IoU | Edits found | Untouched photos flagged |
|---|---|---|---|---|
| U-Net (3 seeds) | A | 0.50 | 34% | 4% |
| U-Net (3 seeds) | B | 0.54 | 20% | 0% |
| U-Net + TruFor fusion (1 seed) | A | 0.58 | 54% | 4% |
| U-Net + TruFor fusion (1 seed) | B | 0.48 | 28% | 3% |

An extra rule for tiny edits was tried but raised false alarms to 11%, so it is not part of the headline results.

## How to run
1. Open a notebook in Google Colab (GPU needed for the image notebooks).
2. Put your data in a Drive folder named `deepfake_project`.
3. Set Kaggle credentials as Colab secrets or environment variables, never in the code.
4. Run the cells in order.

Datasets, personal photos and trained models are **not included**. TruFor is downloaded at run time and has its own licence.

## Limitations
- Search interest is not a visitor count and ignores weather and road conditions.
- The detector's test set is small (100 photos) and comes from the same collection as the training photos, so accuracy on other sources is likely lower.
- CLIP accuracy falls with image damage: 74% at JPEG quality 50 and 68% with added noise.
- Region localisation misses many edits, especially small ones.

## Disclaimer
Student research prototype. Do not treat its outputs as verified travel advice or proof that an image is genuine.
