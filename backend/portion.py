"""
Portion control recommendation service.
Generates concrete gram-reduction advice, calorie savings,
and healthier food alternatives for the detected food.
"""

from __future__ import annotations

from typing import Dict, List


# ── Healthier alternative suggestions ────────────────────────────────────────
# Maps each food in the nutrition database to a list of alternatives.
# Each alternative has: name, reason, and the benefit it offers.
FOOD_ALTERNATIVES: Dict[str, List[Dict[str, str]]] = {
    # Deep-fried / very high oil
    "Samosa": [
        {"name": "Baked Samosa",       "reason": "Same filling, zero deep-frying",       "benefit": "~70% less oil"},
        {"name": "Grilled Vegetables", "reason": "High fiber, no frying",                 "benefit": "Low calorie, high fiber"},
        {"name": "Idli",               "reason": "Steamed, gut-friendly, low-oil",        "benefit": "Very low oil"},
    ],
    "French Fries": [
        {"name": "Grilled Vegetables", "reason": "Baked/grilled with minimal oil",        "benefit": "~80% less fat"},
        {"name": "Fruit Salad",        "reason": "Natural sugars, high fiber",            "benefit": "No added fat"},
        {"name": "Mashed Potatoes",    "reason": "Less oil than deep-fried version",      "benefit": "Lower oil content"},
    ],
    "Vada": [
        {"name": "Idli",               "reason": "Steamed lentil cake, same ingredient",  "benefit": "Very low oil"},
        {"name": "Upma",               "reason": "Light sauté, filling and nutritious",   "benefit": "Low oil"},
        {"name": "Poha",               "reason": "Light, iron-rich breakfast",            "benefit": "Low fat"},
    ],
    "Spring Roll": [
        {"name": "Caesar Salad",       "reason": "Fresh raw vegetables",                  "benefit": "No frying"},
        {"name": "Grilled Vegetables", "reason": "Grilled, minimal oil",                  "benefit": "Low calorie"},
        {"name": "Idli",               "reason": "Steamed, low-oil snack",                "benefit": "Very low oil"},
    ],
    "Gulab Jamun": [
        {"name": "Fruit Salad",        "reason": "Natural sweetness, rich in vitamins",   "benefit": "No added sugar/oil"},
        {"name": "Yogurt",             "reason": "Probiotic, low calorie dessert",        "benefit": "Low sugar"},
        {"name": "Ice Cream",          "reason": "Lower sugar option vs. syrup-based",   "benefit": "Less oil than fried dessert"},
    ],
    "Chicken Wings": [
        {"name": "Tandoori Chicken",   "reason": "Grilled, no deep-frying",              "benefit": "~60% less oil"},
        {"name": "Grilled Salmon",     "reason": "Healthy omega-3 fats",                 "benefit": "Heart-healthy fats"},
        {"name": "Paneer Tikka",       "reason": "Grilled protein-rich snack",           "benefit": "Low oil"},
    ],
    "Fried Chicken": [
        {"name": "Tandoori Chicken",   "reason": "Clay-oven grilled, no batter",         "benefit": "~70% less fat"},
        {"name": "Grilled Salmon",     "reason": "Lean protein, healthy omega-3",        "benefit": "Heart-healthy"},
        {"name": "Paneer Tikka",       "reason": "High protein, grilled",                "benefit": "Low oil"},
    ],

    # High calorie / high oil Indian foods
    "Butter Chicken": [
        {"name": "Dal Tadka",          "reason": "Plant protein, low saturated fat",     "benefit": "High fiber, less oil"},
        {"name": "Palak Paneer",       "reason": "Iron-rich greens + protein",           "benefit": "More micronutrients"},
        {"name": "Tandoori Chicken",   "reason": "Grilled, no heavy cream sauce",        "benefit": "Low oil, high protein"},
    ],
    "Naan": [
        {"name": "Roti",               "reason": "Whole wheat, no butter/maida",         "benefit": "Higher fiber, less fat"},
        {"name": "Idli",               "reason": "Steamed, gut-friendly",                "benefit": "Low calorie"},
        {"name": "Rice Bowl",          "reason": "Steamed rice, low fat",                "benefit": "Simple carbs, low fat"},
    ],
    "Pav Bhaji": [
        {"name": "Upma",               "reason": "Light sauté, similar texture",         "benefit": "Less oil, high fiber"},
        {"name": "Poha",               "reason": "Iron-rich, lighter preparation",       "benefit": "Low fat"},
        {"name": "Aloo Gobi",          "reason": "Dry stir-fry, less butter",            "benefit": "Lower calorie"},
    ],
    "Biryani": [
        {"name": "Rice Bowl",          "reason": "Plain steamed rice, no added oil",     "benefit": "Less fat, simple"},
        {"name": "Poha",               "reason": "Lighter grain base",                   "benefit": "Lower calorie"},
        {"name": "Chole",              "reason": "High fiber legume option",             "benefit": "High protein & fiber"},
    ],
    "Dosa": [
        {"name": "Idli",               "reason": "Steamed version of same batter",       "benefit": "No oil"},
        {"name": "Upma",               "reason": "Equal serving, lighter",               "benefit": "Less oil"},
        {"name": "Roti",               "reason": "Whole wheat alternative",              "benefit": "High fiber"},
    ],

    # International high-calorie / fried
    "Pizza": [
        {"name": "Caesar Salad",       "reason": "Low calorie, high fiber",              "benefit": "~70% less calories"},
        {"name": "Grilled Vegetables", "reason": "Fresh and grilled, nutrient-dense",    "benefit": "Low calorie"},
        {"name": "Sandwich",           "reason": "Controlled portion, fresh bread",      "benefit": "Less saturated fat"},
    ],
    "Burger": [
        {"name": "Grilled Salmon",     "reason": "Grilled fish, healthy fats",           "benefit": "Heart-healthy protein"},
        {"name": "Steak",              "reason": "Grilled meat, no bun carbs",           "benefit": "High protein, less carbs"},
        {"name": "Sandwich",           "reason": "Lighter, more vegetable filling",      "benefit": "Less saturated fat"},
    ],
    "Hot Dog": [
        {"name": "Grilled Salmon",     "reason": "Lean protein alternative",             "benefit": "Healthier fats"},
        {"name": "Steak",              "reason": "Grilled, no processed meat",           "benefit": "No processed additives"},
        {"name": "Sandwich",           "reason": "Fresher filling option",               "benefit": "Less sodium"},
    ],
    "Pasta Alfredo": [
        {"name": "Spaghetti Bolognese","reason": "Tomato sauce vs heavy cream",          "benefit": "Less saturated fat"},
        {"name": "Pad Thai",           "reason": "Lighter stir-fried noodle dish",       "benefit": "Less cream, more fiber"},
        {"name": "Dal Tadka",          "reason": "High-protein legume dish",             "benefit": "High fiber"},
    ],
    "Pancakes": [
        {"name": "Omelette",           "reason": "High protein, low carb",               "benefit": "Sustaining, less sugar"},
        {"name": "Yogurt",             "reason": "Probiotic, low calorie",               "benefit": "Lower sugar"},
        {"name": "Fruit Salad",        "reason": "Natural sugars, vitamins",             "benefit": "No added fat"},
    ],
    "Waffles": [
        {"name": "Omelette",           "reason": "High protein, no added sugar",         "benefit": "Lower calorie"},
        {"name": "Yogurt",             "reason": "Probiotic-rich, light",                "benefit": "Low fat"},
        {"name": "Fruit Salad",        "reason": "Natural sweetness",                    "benefit": "No processed sugar"},
    ],
    "Chocolate Cake": [
        {"name": "Fruit Salad",        "reason": "Natural sugars, antioxidants",         "benefit": "No refined sugar/fat"},
        {"name": "Yogurt",             "reason": "Probiotic, low sugar dessert",        "benefit": "Low calorie"},
        {"name": "Ice Cream",          "reason": "Smaller portion satisfies sweet tooth","benefit": "Less fat than cake"},
    ],
    "Cheesecake": [
        {"name": "Yogurt",             "reason": "Creamy texture, far fewer calories",   "benefit": "Low fat, probiotic"},
        {"name": "Fruit Salad",        "reason": "Natural, refreshing dessert",          "benefit": "No added fat"},
        {"name": "Ice Cream",          "reason": "Lower portion satisfies craving",      "benefit": "Less saturated fat"},
    ],
    "Ice Cream": [
        {"name": "Yogurt",             "reason": "Cold, creamy, probiotic alternative",  "benefit": "Low fat, live cultures"},
        {"name": "Fruit Salad",        "reason": "Natural sweet and cold option",        "benefit": "No added sugar"},
    ],

    # Moderate — suggest slightly healthier swap
    "Omelette": [
        {"name": "Poha",               "reason": "Iron-rich, light carb option",         "benefit": "Less saturated fat"},
        {"name": "Upma",               "reason": "Fiber-rich grain alternative",         "benefit": "More complex carbs"},
    ],
    "Fried Rice": [
        {"name": "Rice Bowl",          "reason": "Steamed rice, no frying",              "benefit": "No added oil"},
        {"name": "Poha",               "reason": "Lighter grain option",                 "benefit": "Less fat"},
        {"name": "Upma",               "reason": "Semolina-based, fiber-rich",           "benefit": "Less oil"},
    ],
    "Curry Rice": [
        {"name": "Dal Tadka",          "reason": "Protein-rich legume curry",            "benefit": "High fiber"},
        {"name": "Rajma",              "reason": "High fiber kidney beans",              "benefit": "Lower GI"},
        {"name": "Rice Bowl",          "reason": "Plain rice, lower calorie base",       "benefit": "No curry oil"},
    ],
    "Tacos": [
        {"name": "Caesar Salad",       "reason": "Fresh vegetables, low calorie",        "benefit": "No frying"},
        {"name": "Grilled Vegetables", "reason": "Similar toppings, no fried shell",     "benefit": "Low calorie"},
        {"name": "Sandwich",           "reason": "Whole grain bread alternative",        "benefit": "More fiber"},
    ],
}


class PortionRecommender:
    def recommend(
        self,
        nutrition: Dict[str, float],
        health: Dict[str, object],
        food_data: Dict[str, object],
        oil_analysis: Dict[str, object],
    ) -> Dict[str, object]:
        cal          = float(nutrition["calories"])
        serving      = float(nutrition["serving_size_g"])
        oil_g        = float(oil_analysis["estimated_oil_grams"])
        classification = str(health["classification"])
        calorie_density = float(food_data["calories_per_100g"])
        food_name    = str(food_data.get("name", ""))

        portion_helpful = False
        target_factor   = 1.0
        notes: List[str] = []

        # ── Determine portion target ──────────────────────────────────────────
        if classification == "Unhealthy":
            portion_helpful = True
            target_factor   = 0.55
            notes.append("Reduce portion size and pair with high-fiber foods.")
            if oil_g >= 10:
                target_factor = 0.50
                notes.append("High oil burden detected; stronger portion reduction suggested.")
        elif classification == "Moderate":
            portion_helpful = True
            target_factor   = 0.75
            notes.append("Slight portion reduction can improve calorie balance.")
            if calorie_density >= 220:
                target_factor = 0.70
                notes.append("Calorie-dense profile detected; smaller serving is preferable.")
        else:
            portion_helpful = False
            target_factor   = 1.0
            notes.append("Current portion is acceptable for this nutrition profile.")

        if cal >= 500:
            portion_helpful  = True
            target_factor    = min(target_factor, 0.70)
            notes.append("Absolute calorie load is high; portion control recommended.")

        # ── Concrete gram and calorie numbers ────────────────────────────────
        suggested_serving  = max(40.0, round(serving * target_factor))
        suggested_calories = round(cal * (suggested_serving / max(serving, 1.0)), 1)
        calorie_savings    = round(cal - suggested_calories, 1)
        gram_reduction     = round(serving - suggested_serving, 1)

        # Build a specific gram-reduction statement
        portion_detail: str
        if gram_reduction > 0:
            portion_detail = (
                f"Reduce from {int(serving)}g → {int(suggested_serving)}g "
                f"(−{int(gram_reduction)}g) to save ~{int(max(calorie_savings, 0))} kcal."
            )
        else:
            portion_detail = (
                f"Current serving of {int(serving)}g is within a healthy range."
            )

        # ── Healthier food alternatives ───────────────────────────────────────
        alternatives: List[Dict[str, str]] = FOOD_ALTERNATIVES.get(food_name, [])

        # If no explicit mapping, provide generic alternatives based on category
        if not alternatives and classification in ("Unhealthy", "Moderate"):
            category = str(food_data.get("category", ""))
            if "fried" in category or "deep" in str(food_data.get("cooking_method", "")):
                alternatives = [
                    {"name": "Grilled Vegetables", "reason": "Grilled instead of fried", "benefit": "Low calorie"},
                    {"name": "Caesar Salad",        "reason": "Fresh, uncooked option",   "benefit": "High fiber"},
                ]
            elif "dessert" in category:
                alternatives = [
                    {"name": "Fruit Salad", "reason": "Natural sweetness", "benefit": "No added sugar"},
                    {"name": "Yogurt",      "reason": "Probiotic-rich",    "benefit": "Low fat"},
                ]
            elif "curry" in category or "rice" in str(food_data.get("cooking_method", "")):
                alternatives = [
                    {"name": "Dal Tadka",  "reason": "High fiber legume",   "benefit": "High protein"},
                    {"name": "Rajma",      "reason": "Plant protein",        "benefit": "High fiber"},
                ]

        return {
            "portion_control_helpful": portion_helpful,
            "current_serving_g":       serving,
            "suggested_serving_g":     suggested_serving,
            "gram_reduction":          max(gram_reduction, 0.0),
            "current_calories":        cal,
            "suggested_calories":      suggested_calories,
            "calorie_savings":         max(calorie_savings, 0.0),
            "portion_detail":          portion_detail,
            "recommendations":         notes,
            "alternatives":            alternatives[:3],   # return top 3
            "decision_factors": {
                "health_classification":  classification,
                "oil_grams":              oil_g,
                "calorie_density_per_100g": calorie_density,
                "target_factor":          target_factor,
            },
        }
