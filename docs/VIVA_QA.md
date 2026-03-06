# NutriVision Viva Q&A

## Q1: What did you build?
I built a web app that estimates food class, calories, nutrition, oil content, health category, and portion control recommendation from a food image.

## Q2: Why hybrid instead of pure deep learning?
Nutrition and oil labels are scarce for direct supervision, so I combine transfer-learning classification with structured nutrition priors and visual oil heuristics.

## Q3: How do you estimate oil?
I combine image-based cues (warmth/highlights/oil color/texture) with food-profile priors (fat, cooking method, and oil level), then report uncertainty.

## Q4: How do you classify healthy/unhealthy?
A weighted scoring system uses calories, fat ratio, protein, fiber, and oil burden, then maps score to Healthy/Moderate/Unhealthy with factor explanations.

## Q5: How do you validate the model?
I train two transfer models on a Food-101 subset and compare Top-1, Top-3, macro-F1, precision, recall, and confusion matrix before selecting the best.

## Q6: What are limitations?
No lab-ground-truth oil labels, class-level serving assumptions, and possible domain shift for mixed dishes or unusual camera conditions.

## Q7: Next step?
Plate segmentation, portion volume estimation, and a custom labeled dataset with measured oil values.
