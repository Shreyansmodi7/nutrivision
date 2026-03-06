# NutriVision Research Report Template

## 1. Problem Statement
- Objective: estimate nutrition, oil content, calories, health class, and portion advice from a food platter image.
- Why it matters.

## 2. System Design
- Input/Output definition.
- Pipeline modules and assumptions.
- Explainable factors (confidence, uncertainty, rule weights).

## 3. Dataset
- Public dataset used (Food-101 subset).
- Mapping from dataset labels to app labels.
- Split protocol (70/15/15, seed=42).

## 4. Models and Training
- Model A: MobileNetV3-small transfer learning.
- Model B: EfficientNetB0 transfer learning.
- Training setup (epochs, optimizer, augmentations, early stopping).

## 5. Evaluation and Results
- Top-1, Top-3, macro-precision, macro-recall, macro-F1.
- Per-class recall.
- Confusion matrix.
- Selected best model and rationale.

## 6. Oil Estimation Method
- Hybrid logic: visual cues + food prior + cooking multiplier.
- Uncertainty bands and consistency score.

## 7. Limitations
- No laboratory oil ground truth.
- Serving size is class prior, not exact plate volume.
- Domain shift (camera, lighting, mixed dishes).

## 8. Future Work
- Segmentation for multi-item plate decomposition.
- Depth/volume estimation for better serving quantity.
- Collected real-world labeled oil dataset.

## 9. Conclusion
- Summary of outcomes.
- Practical use and next milestone.
