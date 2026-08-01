# Thyroid Ultrasound Synthetic Image Generation — Scripts

Generative pipeline for synthetic thyroid ultrasound images (TN3K dataset),
built to test whether synthetic data improves nodule segmentation performance.

## Pipeline order

1. **Thyroid_DDPM_test.py** — trains the unconditional DDPM (quick test variant, training only).
2. **Thyroid_DDPM.py** — full unconditional DDPM: training + generation + visualization.
3. **Thyroid_DDPM_generate_only.py** — generates images from an already-trained unconditional checkpoint (no retraining).
4. **Thyroid_generate_128_for_comparison.py** — regenerates from the 128x128 checkpoint specifically, for the resolution comparison.
5. **Thyroid_DDPM_generate_1000.py** — generates a larger sample (1000 images) for a statistically stable FID score.

## FID evaluation

6. **Thyroid_FID.py** / **Thyroid_FID_128.py** / **Thyroid_FID_256.py** / **Thyroid_FID_1000.py** —
   compute Fréchet Inception Distance between generated and real TN3K images, at different
   resolutions/sample sizes.

## Conditional generation (image + mask pairs)

7. **Thyroid_DDPM_Conditional.py** — trains a mask-conditioned DDPM: given a real TN3K mask,
   generates a matching synthetic ultrasound image. Produces (image, mask) pairs usable for
   segmentation training.
8. **Thyroid_DDPM_Conditional_generate_more.py** — generates additional paired samples from an
   already-trained conditional checkpoint (no retraining).

## Segmentation validation (the core experiment)

9. **Thyroid_Segmentation_Validation.py** — trains a U-Net segmentation model under 3 scenarios:
   (A) real data only, (B) real + 25% synthetic, (C) real + 50% synthetic. Reports Dice/IoU on a
   held-out real validation set.
10. **Thyroid_Segmentation_LowData.py** — same idea, but simulating a data-scarce regime: (D) only
    20% of real training data, (E) 20% real + all available synthetic pairs.

## Key results

- FID (lower = better): 145.03 at 128x128 → 102.06 at 256x256
- Segmentation Dice/IoU: synthetic data improved results in every full-data scenario tested (B),
  and helped most in the low-data regime (E), where annotated real data is scarcest — the
  scenario closest to real clinical deployment constraints.

## Dataset

[TN3K — Thyroid Nodule Region Segmentation Dataset](https://www.kaggle.com/datasets/tjahan/tn3k-thyroid-nodule-region-segmentation-dataset)
(2,879 training image/mask pairs used; test split not used since public masks aren't included).
