"""
Food classification service using a ViT fine-tuned on Food-101.

Primary model: nateraw/food  (Vision Transformer, fine-tuned on the full
Food-101 dataset — 101 real food categories including samosa, caesar_salad,
chicken_curry, biryani, etc.).

Fallback: improved visual feature analysis (HSV + texture + spatial) when
the ViT model is unavailable or returns very low confidence.

Architecture:
    Input(224x224x3)
    → ViTPatchEmbeddings → 12 TransformerEncoder layers
    → CLS token → Linear(101)  ← softmax over Food-101 classes
"""

from __future__ import annotations

import io
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from nutrition_db import FOOD_DATA, FOOD_CLASSES

# Suppress TF/Keras so transformers uses PyTorch only
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

IMG_SIZE = 224

# ─────────────────────────────────────────────────────────────────────────────
# Mapping from Food-101 class labels → our nutrition database food names.
# Food-101 has 101 real food categories — much better than ImageNet for food.
# ─────────────────────────────────────────────────────────────────────────────
FOOD101_TO_DB = {
    # === Salads — all map to Caesar Salad (our closest green salad entry) ===
    "caesar_salad":            "Caesar Salad",
    "caprese_salad":           "Caesar Salad",
    "seaweed_salad":           "Caesar Salad",
    "greek_salad":             "Caesar Salad",
    "garden_salad":            "Caesar Salad",
    "salad":                   "Caesar Salad",
    "green_salad":             "Caesar Salad",
    "mixed_salad":             "Caesar Salad",
    "edamame":                 "Caesar Salad",     # green fresh
    "hummus":                  "Caesar Salad",
    "guacamole":               "Caesar Salad",

    # === Fruit-based foods → Fruit Salad ===
    "fruit_salad":             "Fruit Salad",
    "strawberry_shortcake":    "Fruit Salad",      # strawberry-dominant
    "panna_cotta":             "Fruit Salad",      # often served with fruit
    "fresh_fruit":             "Fruit Salad",
    "fruit_bowl":              "Fruit Salad",

    # === Indian curries / butter chicken ===
    "chicken_curry":           "Butter Chicken",
    "beef_curry":              "Butter Chicken",
    "tikka_masala":            "Paneer Butter Masala",
    "butter_chicken":          "Butter Chicken",
    "indian_curry":            "Butter Chicken",
    "curry":                   "Butter Chicken",
    "masala":                  "Paneer Butter Masala",

    # === Samosa and fried pastries ===
    "samosa":                  "Samosa",
    "dumplings":               "Samosa",
    "gyoza":                   "Samosa",
    "spring_rolls":            "Spring Roll",

    # === Rice dishes ===
    "fried_rice":              "Fried Rice",
    "bibimbap":                "Fried Rice",
    "paella":                  "Biryani",
    "risotto":                 "Biryani",

    # === Western mains ===
    "waffles":                 "Waffles",
    "pancakes":                "Pancakes",
    "pizza":                   "Pizza",
    "hamburger":               "Burger",
    "hot_dog":                 "Hot Dog",
    "french_fries":            "French Fries",
    "onion_rings":             "French Fries",
    "chicken_wings":           "Chicken Wings",
    "fried_chicken":           "Fried Chicken",
    "steak":                   "Steak",
    "grilled_salmon":          "Grilled Salmon",
    "sushi":                   "Sushi",
    "tacos":                   "Tacos",
    "burritos":                "Tacos",
    "nachos":                  "Tacos",
    "chicken_quesadilla":      "Tacos",
    "spaghetti_bolognese":     "Spaghetti Bolognese",
    "spaghetti_carbonara":     "Pasta Alfredo",
    "lasagna":                 "Pasta Alfredo",
    "macaroni_and_cheese":     "Pasta Alfredo",
    "gnocchi":                 "Pasta Alfredo",
    "ramen":                   "Pad Thai",
    "pad_thai":                "Pad Thai",
    "pho":                     "Pad Thai",

    # === Eggs ===
    "eggs_benedict":           "Omelette",
    "omelete":                 "Omelette",
    "omelette":                "Omelette",
    "deviled_eggs":            "Omelette",

    # === Sandwiches ===
    "club_sandwich":           "Sandwich",
    "grilled_cheese_sandwich": "Sandwich",
    "pulled_pork_sandwich":    "Sandwich",
    "lobster_roll_sandwich":   "Sandwich",
    "bruschetta":              "Sandwich",
    "croque_madame":           "Sandwich",

    # === Soups ===
    "lobster_bisque":          "Soup",
    "clam_chowder":            "Soup",
    "french_onion_soup":       "Soup",
    "miso_soup":               "Soup",

    # === Seafood ===
    "oysters":                 "Grilled Salmon",
    "shrimp_and_grits":        "Grilled Salmon",
    "crab_cakes":              "Grilled Salmon",
    "ceviche":                 "Grilled Salmon",
    "scallops":                "Grilled Salmon",

    # === Meats ===
    "beef_carpaccio":          "Steak",
    "filet_mignon":            "Steak",
    "prime_rib":               "Steak",
    "pork_chop":               "Steak",
    "baby_back_ribs":          "Steak",
    "foie_gras":               "Steak",
    "beef_tartare":            "Steak",
    "peking_duck":             "Tandoori Chicken",

    # === Desserts ===
    "ice_cream":               "Ice Cream",
    "frozen_yogurt":           "Ice Cream",
    "chocolate_cake":          "Chocolate Cake",
    "red_velvet_cake":         "Chocolate Cake",
    "cup_cakes":               "Chocolate Cake",
    "tiramisu":                "Chocolate Cake",
    "chocolate_mousse":        "Chocolate Cake",
    "cheesecake":              "Cheesecake",
    "carrot_cake":             "Cheesecake",
    "apple_pie":               "Cheesecake",
    "cannoli":                 "Cheesecake",
    "macarons":                "Cheesecake",
    "creme_brulee":            "Cheesecake",
    "donuts":                  "Gulab Jamun",
    "churros":                 "Gulab Jamun",
    "baklava":                 "Gulab Jamun",

    # === Other ===
    "cheese_plate":            "Yogurt",
    "falafel":                 "Vada",
    "takoyaki":                "Vada",
    "poutine":                 "French Fries",
    "escargots":               None,
}


class FoodClassifier:
    """
    Food image classifier using a ViT fine-tuned on Food-101.

    Primary:  nateraw/food  (ViT — Vision Transformer, 101 classes)
    Fallback: Improved visual feature analysis (HSV + texture + spatial)
    """

    def __init__(self):
        self.model = None
        self.extractor = None
        self.id2label: Dict[int, str] = {}
        self.food_classes = FOOD_CLASSES
        self._food_meta = self._build_food_meta()
        self._load_model()

    def _build_food_meta(self) -> Dict:
        meta = {}
        for row in FOOD_DATA:
            name = row[0]
            meta[name] = {
                "category": row[1],
                "calories_per_100g": float(row[2]),
                "protein_g": float(row[3]),
                "carbs_g": float(row[4]),
                "fat_g": float(row[5]),
                "fiber_g": float(row[6]),
                "oil_content_estimate": row[7],
                "cooking_method": row[9],
                "serving_size_g": float(row[8]),
            }
        return meta

    def _load_model(self):
        """Load Food-101 ViT model via HuggingFace transformers (PyTorch)."""
        try:
            import torch
            from transformers import ViTForImageClassification, ViTFeatureExtractor

            print("[MODEL] Loading nateraw/food ViT (Food-101, 101 classes)...")
            self.extractor = ViTFeatureExtractor.from_pretrained("nateraw/food")
            self.model = ViTForImageClassification.from_pretrained("nateraw/food")
            self.model.eval()
            self.id2label = self.model.config.id2label
            print(f"[MODEL] ViT Food-101 loaded! {len(self.id2label)} food classes.")
        except Exception as e:
            print(f"[MODEL] Failed to load ViT food model: {e}")
            print("[MODEL] Falling back to visual-only analysis.")
            self.model = None

    def _get_raw_image_array(self, image_bytes: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        return np.array(img, dtype=np.float32) / 255.0

    # ──────────────────────────────────────────────────────────────────────────
    # Visual analysis helpers (fallback)
    # ──────────────────────────────────────────────────────────────────────────

    def _hsv_features(self, img: np.ndarray) -> Dict[str, float]:
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        maxc = np.max(img, axis=2)
        minc = np.min(img, axis=2)
        delta = maxc - minc + 1e-7
        v = maxc
        s = np.where(maxc > 0, (maxc - minc) / (maxc + 1e-7), 0.0)
        h = np.zeros_like(maxc)
        mr = (maxc == r) & ((maxc - minc) > 0)
        mg = (maxc == g) & ((maxc - minc) > 0)
        mb = (maxc == b) & ((maxc - minc) > 0)
        h[mr] = ((g[mr] - b[mr]) / delta[mr]) % 6
        h[mg] = (b[mg] - r[mg]) / delta[mg] + 2
        h[mb] = (r[mb] - g[mb]) / delta[mb] + 4
        h = h / 6.0
        sm = s > 0.15
        return {
            "mean_s": float(np.mean(s)),
            "mean_v": float(np.mean(v)),
            "red_frac":    float(np.mean(((h < 0.08) | (h > 0.92)) & sm)),
            "orange_frac": float(np.mean((h > 0.05) & (h < 0.17) & sm)),
            "yellow_frac": float(np.mean((h > 0.12) & (h < 0.20) & sm)),
            "green_frac":  float(np.mean((h > 0.22) & (h < 0.45) & (s > 0.12))),
            "brown_frac":  float(np.mean((h > 0.05) & (h < 0.15) & (s > 0.20) & (v < 0.72))),
            "white_frac":  float(np.mean((s < 0.22) & (v > 0.72))),
            "dark_frac":   float(np.mean(v < 0.22)),
            "deep_green_frac":  float(np.mean((h > 0.28) & (h < 0.40) & (s > 0.30) & (v > 0.15))),
            "light_green_frac": float(np.mean((h > 0.22) & (h < 0.38) & (s > 0.08) & (s < 0.50))),
        }

    def _texture_entropy(self, img: np.ndarray) -> float:
        gray = np.mean(img, axis=2)
        patch = 8
        variances = []
        for i in range(0, IMG_SIZE - patch, patch):
            for j in range(0, IMG_SIZE - patch, patch):
                variances.append(float(np.var(gray[i:i+patch, j:j+patch])))
        return float(np.mean(variances))

    def _spatial(self, img: np.ndarray) -> Dict[str, float]:
        cy, cx = IMG_SIZE // 2, IMG_SIZE // 2
        r_inner = IMG_SIZE // 4
        ys, xs = np.ogrid[:IMG_SIZE, :IMG_SIZE]
        inner = ((ys - cy)**2 + (xs - cx)**2) <= r_inner**2
        ci_r = float(np.mean(img[:, :, 0][inner]))
        ci_g = float(np.mean(img[:, :, 1][inner]))
        ci_b = float(np.mean(img[:, :, 2][inner]))
        return {
            "center_warmth":   ci_r - ci_b,
            "center_greenness": ci_g - (ci_r + ci_b) / 2,
            "center_orange":   max(0, ci_r - ci_g) * 0.5 + max(0, ci_r - ci_b) * 0.5,
        }

    def _visual_scores(self, image_bytes: bytes) -> Dict[str, float]:
        """Per-food visual scoring — used as fallback when ViT is unavailable."""
        img = self._get_raw_image_array(image_bytes)
        r_ch, g_ch, b_ch = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        brightness  = float(np.mean(img))
        warmth      = float(np.mean(r_ch) - np.mean(b_ch))
        greenness   = float(np.mean(g_ch) - (np.mean(r_ch) + np.mean(b_ch)) / 2)
        redness     = float(np.mean(r_ch))
        saturation  = float(np.mean(np.max(img, axis=2) - np.min(img, axis=2)))
        yellowness  = (float(np.mean(r_ch)) + float(np.mean(g_ch))) / 2 - float(np.mean(b_ch))
        texture_var = self._texture_entropy(img)
        green_dom   = float(np.mean((g_ch > r_ch) & (g_ch > b_ch)))

        strong_green      = greenness > 0.04 or green_dom > 0.30
        very_strong_green = greenness > 0.07 or green_dom > 0.45

        hsv = self._hsv_features(img)
        sp  = self._spatial(img)

        h_orange = hsv["orange_frac"]; h_brown = hsv["brown_frac"]
        h_yellow = hsv["yellow_frac"]; h_green = hsv["green_frac"]
        h_red    = hsv["red_frac"];    h_white = hsv["white_frac"]
        h_dark   = hsv["dark_frac"];   h_sat   = hsv["mean_s"]
        h_deep_g = hsv["deep_green_frac"]; h_light_g = hsv["light_green_frac"]
        c_warm   = sp["center_warmth"]; c_green = sp["center_greenness"]
        c_orange = sp["center_orange"]

        def clamp(x): return max(0.0, x)
        sc: Dict[str, float] = {}

        # ── Samosa ─── golden-brown, crispy (high texture entropy)
        s = h_brown*6 + h_orange*3 + h_yellow*2 + warmth*2.5 + texture_var*80 + c_warm*3
        if very_strong_green: s = 0.0
        elif strong_green: s *= 0.1
        sc["Samosa"] = clamp(s)

        # ── French Fries ─── yellow/brown, very crispy
        s = h_yellow*5 + h_brown*4 + warmth*2 + texture_var*60
        if very_strong_green: s = 0.0
        elif strong_green: s *= 0.1
        sc["French Fries"] = clamp(s)

        # ── Vada ─ dark fried ball
        s = h_brown*5 + h_dark*2 + texture_var*50 + warmth*1.5
        if very_strong_green: s = 0.0
        sc["Vada"] = clamp(s)

        # ── Spring Roll ─── yellow-brown, crispy shell
        s = h_yellow*4 + h_brown*3 + texture_var*40 + warmth*1.5
        if very_strong_green: s = 0.0
        sc["Spring Roll"] = clamp(s)

        # ── Dosa ─── yellow-brown, pan-fried flat
        s = h_yellow*3 + h_brown*2 + warmth*1 + texture_var*30
        if brightness < 0.3 or brightness > 0.8: s *= 0.5
        if very_strong_green: s = 0.0
        sc["Dosa"] = clamp(s)

        # ── Paneer Butter Masala ─── uniform orange-red sauce, cream swirl, paneer cubes
        # KEY: PBM is a UNIFORM orange-red sauce. It NEVER has significant independent green.
        # Use distinct_hue_count = how many separate hue bands are each > 5% of image.
        # Butter chicken / PBM: orange+red bands overlap → count as 1-2.  Fruit salad: 4+.
        distinct_hue_count = (
            (1 if h_red    > 0.05 else 0) +
            (1 if h_orange > 0.05 else 0) +
            (1 if h_yellow > 0.05 else 0) +
            (1 if h_green  > 0.05 else 0)
        )
        s = h_orange*7 + h_red*4 + redness*3 + c_orange*8 + c_warm*4 + h_white*10
        if h_orange > 0.08 and h_white > 0.06: s += 8
        if h_orange > 0.15: s += 4
        # Suppression conditions
        if strong_green: s = 0.0                    # global green dominance
        elif h_green > 0.08: s = 0.0               # large green area (kiwi), not just garnish
        elif h_red > 0.08 and h_green > 0.04: s = 0.0  # red+green together = fruit
        elif distinct_hue_count >= 3: s = 0.0       # 3+ distinct hues = NOT a uniform curry
        elif brightness < 0.22: s = 0.0
        sc["Paneer Butter Masala"] = clamp(s)

        # ── Butter Chicken ─── orange-dominant, may have tiny green garnish, less white than PBM
        s = h_orange*6 + h_red*4 + redness*2.5 + c_orange*6 + c_warm*3 + h_white*2
        if h_orange > 0.10: s += 3
        # Suppression: butter chicken CAN have red+orange+tiny garnish (3 hues total)
        # Only suppress for 4+ distinct hues (= clearly a fruit bowl) or large green areas
        if strong_green: s = 0.0
        elif h_green > 0.12: s = 0.0                # substantial kiwi/vegetable green
        elif distinct_hue_count >= 4: s = 0.0       # 4 distinct hue groups = fruit not curry
        elif brightness < 0.22: s = 0.0
        # Exception: if orange is truly dominant (>40%), it's almost certainly a curry
        if h_orange > 0.40 and h_green < 0.12 and not strong_green:
            s = h_orange*6 + h_red*4 + redness*2.5 + c_orange*6 + c_warm*3 + h_white*2
            if h_orange > 0.10: s += 3
        sc["Butter Chicken"] = clamp(s)

        # ── Dal Tadka ─── yellow-orange lentil
        s = h_yellow*5 + h_orange*3 + h_brown*2 + warmth*1.5
        if 0.30 < brightness < 0.65 and warmth > 0.03: s += 2
        if strong_green: s *= 0.3
        sc["Dal Tadka"] = clamp(s)

        # ── Fish Curry ────
        s = h_orange*4 + h_red*3 + h_brown*2 + warmth*1.5
        if strong_green: s *= 0.4
        sc["Fish Curry"] = clamp(s)

        # ── Chole ────
        s = h_brown*5 + h_orange*3 + warmth*1.5
        if strong_green: s *= 0.3
        sc["Chole"] = clamp(s)

        # ── Rajma ────
        sc["Rajma"] = clamp(h_brown*4 + h_red*2 + warmth*1)

        # ── Curry Rice ────
        sc["Curry Rice"] = clamp(h_yellow*3 + h_orange*2 + h_white*2 + warmth*1)

        # ── Caesar Salad ─── light-green, mixed texture, NOT deep uniform green
        # Key signals: green pixels dominant, lighter saturation, mixed colours
        s = h_light_g * 10 + greenness * 8 + green_dom * 7 + h_green * 5
        s -= h_deep_g * 6            # penalise deep green (= Palak Paneer)
        s += texture_var * 20        # croutons/mixed leaves add texture
        if strong_green and h_deep_g < 0.12: s += 8   # clear green → salad
        if very_strong_green and h_deep_g < 0.15: s += 8
        if h_sat < 0.30: s += 3     # light/pale greens = fresh salad not palak
        if greenness > 0.03: s += 4
        sc["Caesar Salad"] = clamp(s)

        # ── Palak Paneer ─── UNIFORM deep dark saturated green
        s = h_deep_g * 12 + h_green * 5 + greenness * 4 - h_light_g * 4
        if h_deep_g > 0.10 and h_sat > 0.30: s += 8
        if h_white > 0.05: s += 3   # paneer white cubes
        sc["Palak Paneer"] = clamp(s)

        # ── Fruit Salad ─── HIGH colour variety + bright vivid MIXED colours
        # CRITICAL: kiwi-green (h_green > 0.08) is THE defining fruit salad signal.
        # A tiny garnish on butter chicken gives h_green ~0.06.
        # A kiwi slice covering 15%+ of the bowl gives h_green > 0.15.
        # So we require h_green > 0.08 for ALL major bonuses.
        # An orange-dominant curry (h_orange > 0.35) without real green → ZERO.
        color_variety = h_red + h_orange + h_yellow + h_green
        s = color_variety * 2 + saturation * 1  # very small base (same for curries and fruits)
        # ── Major bonuses only when SIGNIFICANT green present (h_green > 0.08) ──
        if h_green > 0.08:
            s += color_variety * 9
            s += saturation * 6
        if h_green > 0.08 and h_red > 0.03 and h_orange > 0.03:
            s += 30   # kiwi + strawberry + mango = only fruit salad
        if h_green > 0.08 and h_red > 0.03:
            s += 12   # kiwi + strawberry
        if h_green > 0.08 and h_orange > 0.04:
            s += 10   # kiwi + mango
        if h_red > 0.04 and h_yellow > 0.04 and h_green > 0.08:
            s += 6    # strawberry + banana (only with kiwi)
        if color_variety > 0.15 and h_green > 0.08:
            s += 15
        if color_variety > 0.20 and h_green > 0.10:
            s += 12
        if brightness > 0.35 and saturation > 0.20 and h_green > 0.08:
            s += 4
        # ── Hard suppression rules ────────────────────────────────────────────
        # No real green (just a garnish) = NOT fruit salad
        if h_green < 0.06:
            s *= 0.08    # crush to near zero
        # Orange-dominant without real green = curry (butter chicken, palak paneer)
        if h_orange > 0.35 and h_green < 0.08:
            s *= 0.05
        sc["Fruit Salad"] = clamp(s)


        # ── Grilled Vegetables ────
        sc["Grilled Vegetables"] = clamp(h_green*4 + h_orange*2 + greenness*3 + texture_var*15)

        # ── Aloo Gobi ────
        s = h_yellow*5 + h_white*3 + warmth*1
        if strong_green: s *= 0.5
        sc["Aloo Gobi"] = clamp(s)

        # ── Biryani ─── saffron yellow + brown flecks
        s = h_yellow*5 + h_orange*3 + h_brown*2 + warmth*1.5
        if 0.35 < brightness < 0.70: s += 2
        if texture_var > 0.001: s += 1.5
        if strong_green: s *= 0.5
        sc["Biryani"] = clamp(s)

        # ── Fried Rice ────
        sc["Fried Rice"] = clamp(h_yellow*4 + h_brown*3 + warmth*1.5 + texture_var*20)

        # ── Rice Bowl ────
        s = h_white*5 + brightness*2 - saturation*1
        if brightness > 0.6: s += 2
        sc["Rice Bowl"] = clamp(s)

        # ── Idli ─── white round steamed, almost no colour
        s = h_white*8 + brightness*2 - saturation*3 - warmth*2
        if brightness > 0.65 and saturation < 0.15: s += 5
        sc["Idli"] = clamp(s)

        # ── Upma / Poha ────
        sc["Upma"] = clamp(h_white*4 + h_yellow*2 + brightness*1 - saturation*1.5)
        sc["Poha"] = clamp(h_yellow*3 + h_white*2 + warmth*0.5)

        # ── Roti ────
        s = h_white*3 + h_brown*2 + warmth*1
        if 0.4 < brightness < 0.75: s += 1.5
        if very_strong_green: s = 0.0
        sc["Roti"] = clamp(s)

        # ── Naan ────
        s = h_white*3 + h_brown*2.5 + h_dark*1 + warmth*1
        if very_strong_green: s = 0.0
        sc["Naan"] = clamp(s)

        # ── Tandoori Chicken ─── dark red/charred
        s = h_red*6 + h_dark*3 + redness*3 + texture_var*20
        if brightness < 0.45 and warmth > 0.05: s += 2
        if strong_green: s *= 0.2
        sc["Tandoori Chicken"] = clamp(s)

        # ── Pav Bhaji ────
        sc["Pav Bhaji"] = clamp(h_orange*3 + h_red*2 + h_brown*2 + warmth*1)

        # ── Gulab Jamun ─── dark brown sweet
        s = h_brown*5 + h_dark*2 + warmth*1
        if brightness < 0.5 and warmth > 0.05: s += 2
        if strong_green: s = 0.0
        sc["Gulab Jamun"] = clamp(s)

        # ── Paneer Tikka ────
        s = h_orange*3 + h_brown*3 + h_red*2 + h_white*2 + texture_var*15
        if strong_green: s *= 0.3
        sc["Paneer Tikka"] = clamp(s)

        # ── Pizza ────
        s = h_orange*3 + h_yellow*3 + h_red*2 + texture_var*20
        if 0.3 < brightness < 0.7 and warmth > 0.02: s += 1.5
        sc["Pizza"] = clamp(s)

        # ── Burger ────
        s = h_brown*4 + h_yellow*2 + warmth*1.5 + texture_var*20
        if strong_green: s *= 0.4
        sc["Burger"] = clamp(s)

        # ── Hot Dog ────
        sc["Hot Dog"] = clamp(h_brown*3 + h_red*2 + warmth*1)

        # ── Tacos ────
        sc["Tacos"] = clamp(h_yellow*3 + h_brown*2 + h_green*1 + warmth*1 + texture_var*15)

        # ── Spaghetti Bolognese ────
        sc["Spaghetti Bolognese"] = clamp(h_red*4 + h_brown*3 + h_yellow*2 + texture_var*10)

        # ── Pasta Alfredo ────
        sc["Pasta Alfredo"] = clamp(h_white*4 + h_yellow*3 + brightness*1 + texture_var*10)

        # ── Pad Thai ────
        sc["Pad Thai"] = clamp(h_yellow*4 + h_orange*2 + warmth*1.5 + texture_var*10)

        # ── Steak ────
        s = h_brown*4 + h_dark*3 + redness*1.5
        if brightness < 0.45: s += 1.5
        if strong_green: s *= 0.2
        sc["Steak"] = clamp(s)

        # ── Fried Chicken ────
        s = h_brown*4 + h_yellow*2 + warmth*2 + texture_var*40
        if very_strong_green: s = 0.0
        sc["Fried Chicken"] = clamp(s)

        # ── Chicken Wings ────
        s = h_brown*4 + h_orange*3 + warmth*2 + texture_var*35
        if very_strong_green: s = 0.0
        sc["Chicken Wings"] = clamp(s)

        # ── Grilled Salmon ────
        s = h_orange*3 + h_red*2 + warmth*1
        if brightness > 0.4 and warmth > 0.04: s += 1.5
        if strong_green: s *= 0.4
        sc["Grilled Salmon"] = clamp(s)

        # ── Omelette ────
        s = h_yellow*5 + warmth*2 + brightness*1
        if 0.45 < brightness < 0.80: s += 1.5
        if strong_green: s *= 0.5
        sc["Omelette"] = clamp(s)

        # ── Waffles ────
        sc["Waffles"] = clamp(h_yellow*3 + h_brown*2 + warmth*1.5 + texture_var*25)

        # ── Pancakes ────
        sc["Pancakes"] = clamp(h_yellow*3 + h_brown*2 + warmth*1 + texture_var*10 + (1 if brightness > 0.45 else 0))

        # ── Mashed Potatoes ────
        s = h_white*5 + brightness*1.5 - saturation*1.5
        if brightness > 0.55 and saturation < 0.20: s += 2
        sc["Mashed Potatoes"] = clamp(s)

        # ── Sandwich ────
        sc["Sandwich"] = clamp(h_yellow*2 + h_brown*2 + h_green*1 + warmth*1 + texture_var*10)

        # ── Sushi ────
        s = h_white*4 + h_green*2 - warmth*1
        if brightness > 0.5 and saturation < 0.25: s += 1.5
        sc["Sushi"] = clamp(s)

        # ── Soup ────
        sc["Soup"] = clamp(brightness*0.5 - saturation*0.5 + (h_orange*2 + h_brown*2 if warmth > 0.03 else 0))

        # ── Ice Cream ────
        s = h_white*4 + brightness*2 - warmth*0.5
        if h_sat > 0.3: s += h_red*2 + h_orange*1
        sc["Ice Cream"] = clamp(s)

        # ── Chocolate Cake ────
        s = h_dark*5 + h_brown*4
        if brightness < 0.35: s += 3
        if strong_green: s = 0.0
        sc["Chocolate Cake"] = clamp(s)

        # ── Cheesecake ────
        s = h_white*4 + brightness*1.5 + h_yellow*1
        if brightness > 0.5: s += 1.5
        sc["Cheesecake"] = clamp(s)

        # ── Yogurt / Chai ────
        sc["Yogurt"] = clamp(h_white*5 + brightness*1.5 - saturation*2 + (2 if brightness > 0.6 and saturation < 0.15 else 0))
        sc["Chai"]   = clamp(h_brown*2 + h_orange*1 + warmth*0.5)

        for food in self.food_classes:
            if food not in sc:
                sc[food] = 0.01
        return sc

    # ──────────────────────────────────────────────────────────────────────────
    # ViT inference
    # ──────────────────────────────────────────────────────────────────────────

    def _vit_scores(self, image_bytes: bytes) -> Dict[str, float]:
        """
        Run ViT fine-tuned on Food-101 and map predictions → our food database.
        Returns {food_db_name: softmax_probability}.
        """
        import torch

        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = self.extractor(images=img, return_tensors="pt")

        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs  = torch.softmax(logits, dim=-1)[0].numpy()

        food_scores: Dict[str, float] = {}
        top_raw: List[Tuple[str, float]] = []

        for idx, prob in enumerate(probs):
            label = self.id2label.get(idx, "").lower().replace(" ", "_")
            top_raw.append((label, float(prob)))
            db_food = FOOD101_TO_DB.get(label)
            if db_food and db_food in self.food_classes:
                food_scores[db_food] = food_scores.get(db_food, 0) + float(prob)

        # Log top-5
        top5 = sorted(top_raw, key=lambda x: x[1], reverse=True)[:5]
        print(f"[ViT-Food101] Top-5: {top5}")
        print(f"[ViT-Food101] Mapped DB scores: {dict(sorted(food_scores.items(), key=lambda x: x[1], reverse=True)[:5])}")

        return food_scores

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def predict(self, image_bytes: bytes) -> Dict:
        """
        Classify food image.
        1. ViT Food-101 (primary)  — maps to 101 real food classes
        2. Visual fallback          — when ViT unavailable or low confidence
        """
        visual_scores = self._visual_scores(image_bytes)
        vit_scores: Dict[str, float] = {}
        model_type = "ViT Food-101 + Visual Analysis"
        vit_max = 0.0

        if self.model is not None:
            try:
                vit_scores = self._vit_scores(image_bytes)
                if vit_scores:
                    vit_max = max(vit_scores.values())
            except Exception as e:
                print(f"[ViT] Inference error: {e}")
                model_type = "Visual Feature Analysis (ViT error)"

        # ── Blending weights ──────────────────────────────────────────────────
        # The ViT is trained on actual food images — trust it heavily.
        # Use visual only to supplement when ViT confidence is low.
        if vit_max >= 0.40:
            vit_weight = 10.0
            vis_weight = 0.5
            tier = "strong"
        elif vit_max >= 0.15:
            vit_weight = 6.0
            vis_weight = 1.5
            tier = "medium"
        elif vit_max >= 0.05:
            vit_weight = 3.0
            vis_weight = 3.0
            tier = "balanced"
        else:
            # ViT has no confident answer → rely on visual
            vit_weight = 0.5
            vis_weight = 5.0
            tier = "visual-only"
            model_type = "Visual Feature Analysis (ViT uncertain)"

        print(f"[COMBINE] Tier={tier} vit_max={vit_max:.4f} vit_w={vit_weight} vis_w={vis_weight}")

        # ── Combine ───────────────────────────────────────────────────────────
        combined: Dict[str, float] = {}
        for food in self.food_classes:
            vit_s = vit_scores.get(food, 0.0)
            vis_s = visual_scores.get(food, 0.0)
            combined[food] = vit_s * vit_weight + vis_s * vis_weight

        total = sum(combined.values()) or 1.0
        sorted_foods = sorted(combined.items(), key=lambda x: x[1], reverse=True)

        top_predictions = []
        for food, score in sorted_foods[:5]:
            conf = round((score / total) * 100, 1)
            top_predictions.append({"food_name": food, "confidence": conf})

        best = top_predictions[0]
        low_confidence = best["confidence"] < 8.0

        return {
            "food_name": best["food_name"],
            "confidence": best["confidence"],
            "top_predictions": top_predictions,
            "model_type": model_type,
            "input_shape": f"{IMG_SIZE}x{IMG_SIZE}x3",
            "low_confidence": low_confidence,
            "confidence_note": (
                "Prediction confidence is low; nutrition/oil estimates may be less reliable."
                if low_confidence
                else "ViT Food-101 prediction confidence is acceptable."
            ),
            "model_version": "vit-food101-v1",
        }

    def get_model_info(self) -> Dict:
        return {
            "model_type": "ViT fine-tuned on Food-101 (nateraw/food)",
            "architecture": "Vision Transformer — 12 encoder layers, 196 patches",
            "model_version": "vit-food101-v1",
            "checkpoint_loaded": self.model is not None,
            "input_shape": f"{IMG_SIZE}x{IMG_SIZE}x3",
            "total_params": sum(p.numel() for p in self.model.parameters()) if self.model else 0,
            "class_coverage_count": len(self.food_classes),
            "food101_mappings": len(FOOD101_TO_DB),
        }
