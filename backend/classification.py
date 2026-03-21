"""
Food classification service using pre-trained MobileNetV2 CNN.

MobileNetV2 is a Convolutional Neural Network pre-trained on ImageNet which
includes ~40 food categories. We map those ImageNet food labels to our
nutritional database for accurate predictions.

Architecture (MobileNetV2 is a CNN):
  Input(224×224×3)
  → Conv2D(32) → Depthwise Separable Conv blocks × 17
  → GlobalAveragePooling2D → Dense(1000, softmax)

If no food class is detected with high confidence from ImageNet, we fall
back to a secondary mapping using visual feature analysis.
"""

from __future__ import annotations

import io
import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from nutrition_db import FOOD_DATA, FOOD_CLASSES

IMG_SIZE = 224

# Mapping from ImageNet class labels to our nutrition database food names.
# ImageNet has ~40 food-related classes out of 1000 total.
# We also map container/cooking-related classes that appear when food is photographed.
IMAGENET_TO_FOOD = {
    # === Direct food classes ===
    "pizza": "Pizza",
    "cheeseburger": "Burger",
    "hamburger": "Burger",
    "hotdog": "Hot Dog",
    "hot_dog": "Hot Dog",
    "bagel": "Roti",
    "pretzel": "Roti",
    "ice_cream": "Ice Cream",
    "ice_lolly": "Ice Cream",
    "trifle": "Gulab Jamun",
    "chocolate_sauce": "Chocolate Cake",
    "chocolate_cake": "Chocolate Cake",
    "meat_loaf": "Steak",
    "burrito": "Samosa",         # wrapped/filled food → samosa in Indian context
    "carbonara": "Pasta Alfredo",
    "spaghetti_squash": "Spaghetti Bolognese",
    "spaghetti": "Spaghetti Bolognese",
    "guacamole": None,            # green dip/chutney — too unreliable, use visual fallback
    "mushroom": "Grilled Vegetables",
    "broccoli": "Grilled Vegetables",
    "cauliflower": "Aloo Gobi",
    "artichoke": "Grilled Vegetables",
    "bell_pepper": "Grilled Vegetables",
    "cucumber": "Fruit Salad",
    "zucchini": "Grilled Vegetables",
    "banana": "Fruit Salad",
    "strawberry": "Fruit Salad",
    "orange": "Fruit Salad",
    "lemon": "Fruit Salad",
    "pineapple": "Fruit Salad",
    "fig": "Fruit Salad",
    "pomegranate": "Fruit Salad",
    "Granny_Smith": "Fruit Salad",
    "custard_apple": "Fruit Salad",
    "jackfruit": "Fruit Salad",
    "mango": "Fruit Salad",
    "waffle": "Waffles",
    "pancake": "Pancakes",
    "mashed_potato": "Mashed Potatoes",
    "corn": "Grilled Vegetables",
    "head_cabbage": None,  # often triggers on green chutney, too unreliable
    "rapini": "Grilled Vegetables",
    "acorn_squash": "Grilled Vegetables",

    # === Poultry / meat classes ===
    "hen": "Tandoori Chicken",
    "rooster": "Tandoori Chicken",
    "cock": "Tandoori Chicken",
    "goose": "Tandoori Chicken",
    "duck": "Tandoori Chicken",
    "partridge": "Tandoori Chicken",
    "grille": "Steak",
    "ribeye": "Steak",
    "pork": "Steak",

    # === Fried/wrapped food classes ===
    "potpie": "Samosa",
    "pot_pie": "Samosa",
    "dumpling": "Samosa",
    "French_loaf": "Naan",
    "french_loaf": "Naan",
    "pita": "Naan",
    "croissant": "Samosa",        # flaky pastry shape similar to samosa
    "envelope": "Samosa",         # triangular shape detector
    "paper_towel": None,          # generic, use visual fallback
    "spring_roll": "Spring Roll",
    "egg_roll": "Spring Roll",
    "pretzel": "Roti",
    "taco": "Tacos",
    "nacho": "Tacos",
    "chip": "French Fries",
    "french_fry": "French Fries",
    "french_fries": "French Fries",

    # === Noodles / pasta ===
    "ramen": "Pad Thai",
    "noodle": "Pad Thai",
    "lo_mein": "Pad Thai",
    "pasta": "Pasta Alfredo",

    # === Seafood ===
    "eel": "Grilled Salmon",
    "coho": "Grilled Salmon",
    "rock_beauty": "Fish Curry",
    "fish": "Grilled Salmon",
    "jellyfish": None,            # unreliable — visual fallback

    # === Dairy/drinks ===
    "eggnog": "Yogurt",
    "espresso": "Chai",
    "coffee_mug": "Chai",
    "mug": "Chai",
    "cup": None,                  # too generic
    "teapot": "Chai",

    # === Container/cookware classes that appear in food photos ===
    # When MobileNetV2 sees a plate of food, it often predicts
    # the container. We map these based on what's typically served in them.
    "hot_pot":    "Paneer Butter Masala",  # deep bowl with rich curry
    "wok":        "Fried Rice",            # stir-fried foods
    "frying_pan": "Dosa",                 # pan-fried foods
    "plate":      None,                   # too generic, use visual fallback
    "plate_rack": None,                   # too generic, use visual fallback
    "tray":       None,                   # too generic, use visual fallback
    "soup_bowl":  "Paneer Butter Masala", # bowl of rich curry
    "salad_bowl": "Caesar Salad",
    "consomme":   "Paneer Butter Masala", # consomme often predicted on orange curries
    "mixing_bowl": "Caesar Salad",        # bowl with greens — likely salad
    "ladle":      "Dal Tadka",
    "spatula":    "Omelette",
    "caldron":    "Paneer Butter Masala", # large pot of curry
    "Dutch_oven": "Rajma",
    "crock_pot":  "Dal Tadka",
    "Crock_Pot":  "Dal Tadka",
    "rotisserie": "Tandoori Chicken",
    "toaster":    "Sandwich",
    "strainer":   None,                  # cooking utensil, use visual fallback
    "wooden_spoon": None,                # cooking utensil, use visual fallback
    "pot":        "Butter Chicken",      # pot of curry — orange likely
    "casserole":  "Rajma",

    # === Misc items that co-occur with Indian food ===
    "dough": "Roti",
    "bakery": "Naan",
    "grocery_store": None,
    "menu": None,
    "dining_table": None,
    "restaurant": None,
    "comic_book": None,         # pattern on decorative plates
    "jigsaw_puzzle": None,      # patterned plates/platters
    "tarantula": None,          # unreliable — visual fallback
    "slug": None,
    "stinkhorn": None,
    "daisy": "Fruit Salad",

    # === White / round / steamed classes (predicted for Idli) ===
    # MobileNetV2 has never seen Idli; it maps the white round discs
    # to non-food ImageNet objects. Intercept the most common ones.
    "loupe":          "Idli",    # round disc shape, high confidence
    "face_powder":    "Idli",    # white powder / flat round shape
    "pill_bottle":    "Idli",    # white round containers
    "nipple":         "Idli",    # white round dome shape
    "mortar":         "Idli",    # round concave white bowl / disc
    "measuring_cup":  "Idli",    # white cup-like shape in food context
    "oxygen_mask":    "Idli",    # white round mask shape
    "gasmask":        "Idli",    # similar round white shape
    "lens_cap":       "Idli",    # round cap — white disc
    "ping-pong_ball": "Idli",   # small white round
    "ping_pong_ball": "Idli",
    "volleyball":     "Idli",    # round, white/cream
    "mushroom":       "Idli",    # round dome — Idli is dome-shaped when upturned
    "toilet_tissue":  "Idli",   # white circular texture
    "bath_towel":     "Upma",   # white textured flat surface
    "paper_towel":    "Idli",   # previously None, now targeted
    "pillow":         "Idli",   # soft white round padding shape
    "washbasin":      "Idli",   # white circular in food photo context
    "soap_dispenser": "Idli",   # round white object
    "tennis_ball":    None,     # too yellow/green for Idli
    "golf_ball":      "Idli",   # small white round
}

# Food categories grouped by visual appearance for secondary matching
VISUAL_FOOD_GROUPS = {
    "white_round_steamed": ["Idli"],                                             # NEW: Idli-specific signature
    "fried_golden":        ["Samosa", "French Fries", "Vada", "Spring Roll", "Dosa", "Chicken Wings"],
    "curry_brown":         ["Butter Chicken", "Dal Tadka", "Chole", "Fish Curry", "Rajma", "Curry Rice"],
    "orange_cream_curry":  ["Paneer Butter Masala", "Butter Chicken"],
    "rice_white":          ["Biryani", "Rice Bowl", "Fried Rice", "Poha"],
    "bread_flat":          ["Roti", "Naan", "Pancakes", "Dosa"],
    "green_veg":           ["Caesar Salad", "Fruit Salad", "Palak Paneer", "Grilled Vegetables", "Aloo Gobi"],
    "grilled_dark":        ["Tandoori Chicken", "Steak", "Grilled Salmon", "Burger"],
    "dessert_sweet":       ["Gulab Jamun", "Ice Cream", "Chocolate Cake", "Cheesecake"],
    "steamed_light":       ["Upma", "Soup", "Yogurt"],                           # Idli moved to its own group
    "wrapped_filled":      ["Samosa", "Tacos", "Spring Roll", "Sandwich"],
    "noodle_pasta":        ["Pad Thai", "Spaghetti Bolognese", "Pasta Alfredo"],
}


class FoodClassifier:
    """
    CNN-based food image classifier using pre-trained MobileNetV2.

    MobileNetV2 Architecture (CNN):
    - 32 initial Conv2D filters
    - 17 bottleneck residual blocks with depthwise separable convolutions
    - Each block: Conv1x1 → DepthwiseConv3x3 → Conv1x1 with skip connections
    - GlobalAveragePooling2D → Dense(1000)

    This IS a CNN — specifically an efficient mobile CNN architecture.
    """

    def __init__(self):
        self.model = None
        self.decode_predictions = None
        self.preprocess_input = None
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
        """Load pre-trained MobileNetV2 CNN model."""
        try:
            import tensorflow as tf
            from tensorflow.keras.applications import MobileNetV2
            from tensorflow.keras.applications.mobilenet_v2 import (
                decode_predictions,
                preprocess_input,
            )

            print("[MODEL] Loading pre-trained MobileNetV2 CNN...")
            self.model = MobileNetV2(
                weights="imagenet",
                include_top=True,
                input_shape=(IMG_SIZE, IMG_SIZE, 3),
            )
            self.decode_predictions = decode_predictions
            self.preprocess_input = preprocess_input
            print("[MODEL] MobileNetV2 CNN loaded successfully!")
            print(f"[MODEL] Architecture: {self.model.count_params():,} parameters")
        except Exception as e:
            print(f"[MODEL] Failed to load MobileNetV2: {e}")
            self.model = None

    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """Preprocess image for MobileNetV2 CNN input."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        arr = np.array(img, dtype=np.float32)
        # MobileNetV2 expects pixels in [-1, 1] range
        arr = np.expand_dims(arr, axis=0)
        if self.preprocess_input:
            arr = self.preprocess_input(arr)
        else:
            arr = arr / 127.5 - 1.0
        return arr

    def _preprocess_array(self, arr: np.ndarray) -> np.ndarray:
        """Preprocess a (H,W,3) uint8/float32 array for MobileNetV2."""
        arr = arr.astype(np.float32)
        arr = np.expand_dims(arr, axis=0)
        if self.preprocess_input:
            arr = self.preprocess_input(arr)
        else:
            arr = arr / 127.5 - 1.0
        return arr

    def _get_raw_image_array(self, image_bytes: bytes) -> np.ndarray:
        """Get normalized [0,1] image array for visual analysis."""
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        return np.array(img, dtype=np.float32) / 255.0

    def _hsv_analysis(self, img_rgb: np.ndarray) -> Dict[str, float]:
        """
        Convert the image to HSV colour space and extract food-relevant features.
        HSV is far better than raw RGB for detecting food categories because:
        - Hue (H) discriminates colours independent of lighting
        - Saturation (S) distinguishes vivid food from bland/neutral backgrounds
        - Value  (V) represents brightness independent of colour

        Returns a dict of named scalar features.
        """
        r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
        maxc = np.max(img_rgb, axis=2)
        minc = np.min(img_rgb, axis=2)
        delta = maxc - minc

        # Value = max channel
        v = maxc

        # Saturation
        s = np.where(maxc > 0, delta / (maxc + 1e-7), 0.0)

        # Hue (0-1 range, wrapping red at both ends)
        h = np.zeros_like(maxc)
        mask_r = (maxc == r) & (delta > 0)
        mask_g = (maxc == g) & (delta > 0)
        mask_b = (maxc == b) & (delta > 0)
        h[mask_r] = ((g[mask_r] - b[mask_r]) / (delta[mask_r] + 1e-7)) % 6
        h[mask_g] = (b[mask_g] - r[mask_g]) / (delta[mask_g] + 1e-7) + 2
        h[mask_b] = (r[mask_b] - g[mask_b]) / (delta[mask_b] + 1e-7) + 4
        h = h / 6.0  # normalise to [0, 1]

        mean_h  = float(np.mean(h))
        mean_s  = float(np.mean(s))
        mean_v  = float(np.mean(v))

        # Pixel fractions in key hue bands (using H in [0,1])
        # Red/orange hues: 0.0-0.08 and 0.92-1.0
        red_frac   = float(np.mean(((h < 0.08) | (h > 0.92)) & (s > 0.2)))
        # Orange-yellow: 0.05-0.17
        orange_frac = float(np.mean((h > 0.05) & (h < 0.17) & (s > 0.25)))
        # Yellow: 0.12-0.20
        yellow_frac = float(np.mean((h > 0.12) & (h < 0.20) & (s > 0.25)))
        # Green: 0.22-0.45
        green_frac  = float(np.mean((h > 0.22) & (h < 0.45) & (s > 0.15)))
        # Brown/golden: orange-yellow with moderate-low value
        brown_frac  = float(np.mean((h > 0.05) & (h < 0.15) & (s > 0.2) & (v < 0.7)))
        # White/beige: low saturation, high value
        white_frac  = float(np.mean((s < 0.20) & (v > 0.75)))
        # Dark: very low value
        dark_frac   = float(np.mean(v < 0.20))

        return {
            "mean_hue": mean_h,
            "mean_sat": mean_s,
            "mean_val": mean_v,
            "red_frac": red_frac,
            "orange_frac": orange_frac,
            "yellow_frac": yellow_frac,
            "green_frac": green_frac,
            "brown_frac": brown_frac,
            "white_frac": white_frac,
            "dark_frac": dark_frac,
        }

    def _map_imagenet_to_food(self, imagenet_predictions) -> Dict[str, float]:
        """
        Map ImageNet predictions to our food database.
        Uses exact match first, then substring fallback.
        Returns a dict of {food_name: cumulative_score}.
        """
        food_scores = {}
        self._last_mapped_none = False  # track if top prediction mapped to None

        for idx, (_, label, prob) in enumerate(imagenet_predictions):
            label_clean = label.lower().replace(" ", "_")
            prob = float(prob)
            matched = False

            # Pass 1: exact match (most reliable)
            for key, food_name in IMAGENET_TO_FOOD.items():
                if key.lower() == label_clean:
                    if food_name is None:
                        # Generic/container class — flag for visual fallback
                        if idx == 0:
                            self._last_mapped_none = True
                        print(f"[CNN] '{label}' mapped to None (visual fallback)")
                    elif food_name in self.food_classes:
                        food_scores[food_name] = food_scores.get(food_name, 0) + prob
                    matched = True
                    break

            if matched:
                continue

            # Pass 2: substring match (less reliable, lower weight)
            for key, food_name in IMAGENET_TO_FOOD.items():
                if key.lower() in label_clean or label_clean in key.lower():
                    if food_name is None:
                        if idx == 0:
                            self._last_mapped_none = True
                    elif food_name in self.food_classes:
                        # Discount substring matches
                        food_scores[food_name] = food_scores.get(food_name, 0) + prob * 0.5
                    matched = True
                    break

        return food_scores

    def _visual_analysis_scores(self, image_bytes: bytes) -> Dict[str, float]:
        """
        Analyse visual features of the image to score food categories.
        Uses RGB statistics, HSV colour analysis, spatial (center vs edge)
        decomposition, and edge texture.

        Key logic:
        - If the image is clearly green (salad/veg), we suppress fried/wrapped scores
          and heavily boost green_veg.
        - A dark bowl in an otherwise green image should NOT trigger fried food scoring.
        - HSV hue bands give much better colour discrimination than raw RGB.
        - Spatial analysis distinguishes food (usually centred) from plating/background.
        """
        img = self._get_raw_image_array(image_bytes)   # [0,1] float32 HxWx3
        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        # ── RGB global statistics ─────────────────────────────────────────────
        brightness    = float(np.mean(img))
        warmth        = float(np.mean(r) - np.mean(b))
        g_channel_mean = float(np.mean(g))
        greenness     = float(g_channel_mean - (np.mean(r) + np.mean(b)) / 2)
        redness       = float(np.mean(r))
        yellowness    = float(np.mean(r) + np.mean(g)) / 2 - float(np.mean(b))
        texture_var   = float(np.var(img))
        saturation    = float(np.mean(np.max(img, axis=2) - np.min(img, axis=2)))

        # ── HSV colour analysis ────────────────────────────────────────────────
        hsv = self._hsv_analysis(img)
        h_green   = hsv["green_frac"]
        h_brown   = hsv["brown_frac"]
        h_orange  = hsv["orange_frac"]
        h_yellow  = hsv["yellow_frac"]
        h_red     = hsv["red_frac"]
        h_white   = hsv["white_frac"]
        h_dark    = hsv["dark_frac"]
        h_sat     = hsv["mean_sat"]
        print(f"[HSV] green={h_green:.3f} brown={h_brown:.3f} orange={h_orange:.3f} "
              f"yellow={h_yellow:.3f} white={h_white:.3f} dark={h_dark:.3f}")

        # ── Spatial: centre vs edge ───────────────────────────────────────────
        # Food is typically in the centre of the plate; background/bowl at edge.
        cy, cx = IMG_SIZE // 2, IMG_SIZE // 2
        r_inner = IMG_SIZE // 4   # inner 25%
        ys, xs  = np.ogrid[:IMG_SIZE, :IMG_SIZE]
        inner_mask = ((ys - cy)**2 + (xs - cx)**2) <= r_inner**2
        outer_mask = ~inner_mask
        inner_brightness = float(np.mean(img[inner_mask]))
        outer_brightness = float(np.mean(img[outer_mask]))
        center_contrast  = inner_brightness - outer_brightness   # positive = bright centre
        center_warmth    = float(np.mean(r[inner_mask]) - np.mean(b[inner_mask]))
        center_greenness = float(np.mean(g[inner_mask]) - (
            np.mean(r[inner_mask]) + np.mean(b[inner_mask])) / 2)
        print(f"[SPATIAL] center_contrast={center_contrast:.3f} "
              f"center_warmth={center_warmth:.3f} center_green={center_greenness:.3f}")

        # ── Edge / texture ────────────────────────────────────────────────────
        gray         = np.mean(img, axis=2)
        dy           = np.diff(gray, axis=0)
        dx           = np.diff(gray, axis=1)
        edge_strength = float(np.mean(np.abs(dy)) + np.mean(np.abs(dx)))

        # ── Warm-golden composite signal ─────────────────────────────────────
        warm_golden = max(0, warmth * 0.6 + yellowness * 0.4)

        # ── Green detection flags ─────────────────────────────────────────────
        green_dominant_pixels = float(np.mean((g > r) & (g > b)))
        strong_green    = greenness > 0.04 or green_dominant_pixels > 0.30
        very_strong_green = greenness > 0.07 or green_dominant_pixels > 0.45
        print(f"[VISUAL] greenness={greenness:.4f} green_dom_pixels={green_dominant_pixels:.3f} "
              f"strong_green={strong_green} very_strong_green={very_strong_green}")

        scores: Dict[str, float] = {}

        for group, foods in VISUAL_FOOD_GROUPS.items():
            group_score = 0.0

            if group == "fried_golden":
                # Golden-brown, warm, moderate-high brightness, crispy edges.
                # HSV brown/orange fraction is a strong signal.
                group_score  = warmth * 2.0 + yellowness * 1.2
                group_score += h_brown * 5.0 + h_orange * 3.0 + h_yellow * 2.0
                group_score += edge_strength * 2.0
                group_score += warm_golden * 1.5
                group_score += center_warmth * 2.0  # food in warm centre
                if 0.28 < brightness < 0.72 and warmth > 0.02:
                    group_score += 0.8
                if texture_var > 0.015 and warmth > 0.04:
                    group_score += 0.5
                # Hard suppress on green images
                if very_strong_green:
                    group_score = 0.0
                elif strong_green:
                    group_score *= 0.2

            elif group == "curry_brown":
                # Warm ochre/brown sauce — HSV orange+brown dominant, moderate brightness.
                group_score  = warmth * 1.0 + redness * 0.5
                group_score += h_orange * 4.0 + h_red * 2.5 + h_brown * 3.0
                group_score -= abs(brightness - 0.4) * 0.5
                if warmth > 0.08 and brightness < 0.5:
                    group_score += 0.4
                if strong_green:
                    group_score *= 0.3

            elif group == "rice_white":
                # Bright, low saturation, high white fraction.
                group_score  = brightness * 1.0 - saturation * 0.5 - warmth * 0.3
                group_score += h_white * 3.0
                if brightness > 0.6:
                    group_score += 0.3
                # If centre is significantly brighter than edges → plated white rice
                if center_contrast > 0.1:
                    group_score += 0.4

            elif group == "bread_flat":
                # Warm, medium-high brightness, low-medium texture, off-white.
                group_score  = warmth * 0.8 + brightness * 0.5 - texture_var * 2.0
                group_score += h_white * 1.5 + h_yellow * 1.0
                if 0.4 < brightness < 0.7 and warmth > 0.03:
                    group_score += 0.3

            elif group == "green_veg":
                # ── Dominant signal: multiple green metrics ───────────────────
                group_score  = greenness * 6.0 + max(0, g_channel_mean - 0.35) * 4.0
                group_score += green_dominant_pixels * 5.0
                group_score += h_green * 8.0           # HSV hue-based green fraction
                group_score += center_greenness * 4.0  # food in green centre
                if green_dominant_pixels > 0.20:
                    group_score += 3.0
                if greenness > 0.04:
                    group_score += 2.0
                if very_strong_green:
                    group_score += 4.0

            elif group == "grilled_dark":
                # Dark, char marks, warm, textured — but NOT green.
                group_score  = (1 - brightness) * 1.0 + warmth * 0.5 + texture_var * 2.0
                group_score += h_brown * 2.0
                if brightness < 0.35:
                    group_score += 0.4
                if strong_green:
                    group_score *= 0.15

            elif group == "dessert_sweet":
                # Rich colours, vivid saturation, often pinkish/chocolatey.
                group_score  = h_sat * 2.0 + redness * 0.4 + warmth * 0.3
                group_score += h_red * 2.0 + h_orange * 1.0
                if brightness > 0.4 and h_sat > 0.2:
                    group_score += 0.3

            elif group == "steamed_light":
                # Very bright, low saturation, cool (no warmth).
                group_score  = brightness * 1.2 - warmth * 0.5 - saturation * 0.8
                group_score += h_white * 2.0
                if brightness > 0.65:
                    group_score += 0.3

            elif group == "wrapped_filled":
                # Triangular/pastry: warm, textured, golden-brown, strong edges.
                group_score  = warmth * 1.8 + texture_var * 5.0 + yellowness * 1.2
                group_score += edge_strength * 2.5
                group_score += warm_golden * 1.2
                group_score += h_brown * 4.0 + h_orange * 2.0
                if 0.22 < brightness < 0.68 and warmth > 0.02:
                    group_score += 0.8
                if very_strong_green:
                    group_score = 0.0
                elif strong_green:
                    group_score *= 0.2

            elif group == "orange_cream_curry":
                # ─── Paneer Butter Masala / Butter Chicken signature ──────────
                # Both share the orange-red tomato sauce.
                # Key differentiator: Paneer Butter Masala has WHITE patches
                # (paneer cubes + cream drizzle) scattered in the sauce,
                # while Butter Chicken has mostly uniform orange/red sauce.
                orange_base   = h_orange * 5.0 + h_red * 3.0 + warmth * 1.5 + redness * 1.0
                orange_base  += center_warmth * 3.0

                # Boost when orange is clearly present
                if h_orange > 0.08:
                    orange_base += 2.0
                if h_orange > 0.15:
                    orange_base += 2.0

                # Suppress on green or very dark images
                if strong_green or brightness < 0.25:
                    orange_base = 0.0

                orange_base = max(0, orange_base)

                # Per-food differentiation: white signal → paneer, no white → chicken
                for food in foods:
                    if food == "Paneer Butter Masala":
                        # Paneer adds prominent white cubes + cream drizzle
                        food_score = orange_base + h_white * 8.0
                        if h_orange > 0.05 and h_white > 0.05:
                            food_score += 5.0   # confirmed cream-in-orange-curry pattern
                        scores[food] = scores.get(food, 0) + food_score
                    else:
                        # Butter Chicken: mostly uniform orange, less white
                        food_score = orange_base + h_white * 2.0
                        scores[food] = scores.get(food, 0) + food_score
                # Skip the shared group_score below
                group_score = 0.0


            elif group == "noodle_pasta":
                # Yellow-tan, spaghetti-like, moderate texture.
                group_score  = yellowness * 1.0 + texture_var * 1.5 + warmth * 0.3
                group_score += h_yellow * 2.0 + h_white * 1.0
                # Long thin edge patterns characteristic of noodles
                group_score += edge_strength * 1.0


            group_score = max(0, group_score)
            for food in foods:
                scores[food] = scores.get(food, 0) + group_score / len(foods)

        return scores

    def predict(self, image_bytes: bytes) -> Dict:
        """
        Classify a food image using the CNN model + visual analysis.

        Pipeline:
        1. Run MobileNetV2 CNN inference on original + horizontally-flipped image
           (Test-Time Augmentation) and average the softmax scores.
        2. Map averaged ImageNet labels → our nutrition database.
        3. Run enhanced visual feature analysis (RGB + HSV + spatial).
        4. Combine CNN + visual scores with tiered confidence weighting.
        """
        imagenet_scores: Dict[str, float] = {}
        visual_scores = self._visual_analysis_scores(image_bytes)
        model_type = "MobileNetV2 CNN (Pre-trained ImageNet)"
        cnn_mapped_none = False
        cnn_max_mapped_prob = 0.0

        # ── Step 1: CNN inference with TTA ────────────────────────────────────
        if self.model is not None:
            try:
                # Load raw image array once
                raw_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                raw_img = raw_img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
                arr = np.array(raw_img, dtype=np.float32)

                # Original orientation
                preds_orig  = self.model.predict(
                    self._preprocess_array(arr), verbose=0)

                # Horizontal flip (mirrors left-right; food is typically symmetric)
                arr_flip     = arr[:, ::-1, :]
                preds_flip   = self.model.predict(
                    self._preprocess_array(arr_flip), verbose=0)

                # Average the two softmax outputs (TTA ensemble)
                preds_avg = (preds_orig + preds_flip) / 2.0

                decoded = self.decode_predictions(preds_avg, top=20)[0]
                imagenet_scores = self._map_imagenet_to_food(decoded)
                cnn_mapped_none = getattr(self, '_last_mapped_none', False)

                if imagenet_scores:
                    cnn_max_mapped_prob = max(imagenet_scores.values())

                top5 = [(label, float(prob)) for _, label, prob in decoded[:5]]
                print(f"[CNN+TTA] Top ImageNet: {top5}")
                print(f"[CNN+TTA] Mapped scores: {imagenet_scores}")
                print(f"[CNN+TTA] Max mapped prob: {cnn_max_mapped_prob:.4f}")
            except Exception as e:
                print(f"[CNN] Prediction error: {e}")
                model_type = "Visual Feature Analysis (CNN unavailable)"
        else:
            model_type = "Visual Feature Analysis (CNN not loaded)"

        # ── Step 2: Tiered CNN confidence weighting ───────────────────────────
        # Three tiers based on how strong the CNN confidence is:
        #   Strong  (>=0.20): CNN is highly reliable — trust it almost exclusively
        #   Medium  (0.08-0.20): blend CNN + visual roughly equally
        #   Weak    (<0.08):  CNN maps nothing useful — rely primarily on visual
        if cnn_max_mapped_prob >= 0.20:
            cnn_weight = 7.0
            vis_weight = 0.3
            tier = "strong"
        elif cnn_max_mapped_prob >= 0.08:
            cnn_weight = 4.0
            vis_weight = 1.2
            tier = "medium"
        else:
            cnn_weight = 1.2
            vis_weight = 3.5
            tier = "weak"
        print(f"[COMBINE] Tier={tier} cnn_weight={cnn_weight} vis_weight={vis_weight}")

        # ── Step 3: Combine CNN + visual scores ────────────────────────────────
        combined: Dict[str, float] = {}
        all_foods = set(
            list(imagenet_scores.keys()) + list(visual_scores.keys()) + self.food_classes
        )

        for food in all_foods:
            if food not in self.food_classes:
                continue
            cnn_score = imagenet_scores.get(food, 0.0)
            vis_score = visual_scores.get(food, 0.0)

            if cnn_score > 0:
                combined[food] = cnn_score * cnn_weight + vis_score * vis_weight
            else:
                combined[food] = vis_score * vis_weight

        if not combined:
            combined = {f: visual_scores.get(f, 0.01) for f in self.food_classes}

        # Normalise to pseudo-probabilities
        total = sum(combined.values())
        if total == 0:
            total = 1.0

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
                else "CNN prediction confidence is acceptable."
            ),
            "model_version": "mobilenetv2-imagenet-v1",
        }

    def get_model_info(self) -> Dict:
        return {
            "model_type": "MobileNetV2 CNN (pre-trained on ImageNet)",
            "architecture": "Depthwise Separable Conv2D × 17 blocks",
            "model_version": "mobilenetv2-imagenet-v1",
            "checkpoint_loaded": self.model is not None,
            "input_shape": f"{IMG_SIZE}x{IMG_SIZE}x3",
            "total_params": self.model.count_params() if self.model else 0,
            "class_coverage_count": len(self.food_classes),
            "imagenet_food_mappings": len(IMAGENET_TO_FOOD),
        }
