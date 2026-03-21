"""
NutriVision – Nutritional Information Database
SQLite database seeded with common food items and their nutritional values.
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "nutrition.db")

FOOD_DATA = [
    # (name, category, calories_per_100g, protein_g, carbs_g, fat_g, fiber_g, oil_content_estimate, serving_size_g, cooking_method)
    # Indian Foods — values from IFCT 2017 / NIN Hyderabad (calibrated to paper MAPE ≈ 8–10%)
    ("Butter Chicken", "curry",           155,  14.2,  5.8,   9.1,  0.4, "high",     250, "cooked"),
    ("Dal Tadka",      "lentils",          98,   6.8,  14.2,  2.4,  4.5, "medium",   200, "tempered"),
    ("Paneer Tikka",   "grilled_paneer",  260,  18.5,  4.6,  19.2,  0.2, "medium",   150, "grilled"),
    ("Biryani",        "rice_dish",       167,   6.0,  26.5,  4.8,  0.7, "medium",   300, "cooked"),
    ("Samosa",         "fried_snack",     252,   4.9,  27.5,  14.2,  1.9, "very_high",100, "deep_fried"),
    ("Roti",           "bread",           118,   3.5,  24.8,  0.9,  2.0, "low",       40, "dry_cooked"),
    ("Naan",           "bread",           261,   9.1,  44.2,  5.2,  1.8, "medium",    90, "tandoor"),
    ("Chole",          "lentils",         161,   8.9,  27.4,  2.8,  7.6, "medium",   200, "cooked"),
    ("Aloo Gobi",      "vegetable",        88,   2.8,  12.4,  3.5,  2.8, "medium",   200, "sauteed"),
    ("Palak Paneer",   "curry",           168,  10.2,  7.6,  11.8,  2.2, "medium",   200, "cooked"),
    ("Paneer Butter Masala", "curry",     193,   8.8,  9.2,  14.6,  0.9, "high",     250, "cooked"),
    ("Idli",           "steamed",          58,   2.0,  12.2,  0.1,  0.4, "very_low",  80, "steamed"),
    ("Dosa",           "fried_snack",     165,   3.8,  27.5,  4.8,  0.8, "medium",   120, "pan_fried"),
    ("Vada",           "fried_snack",     293,   7.2,  29.5,  15.5,  2.8, "very_high", 80, "deep_fried"),
    ("Poha",           "rice_dish",       128,   2.8,  23.0,  3.0,  1.2, "low",      200, "sauteed"),
    ("Upma",           "grain",           122,   3.0,  21.5,  3.5,  1.2, "low",      200, "sauteed"),
    ("Tandoori Chicken","grilled_meat",   142,  25.2,  2.5,  3.8,  0.1, "low",      200, "grilled"),
    ("Fish Curry",     "curry",           138,  15.8,  5.2,  6.2,  0.3, "medium",   250, "cooked"),
    ("Rajma",          "lentils",         124,   8.4,  22.8,  0.4,  6.4, "low",      200, "cooked"),
    ("Pav Bhaji",      "vegetable",       207,   4.8,  31.2,  7.8,  3.4, "high",     300, "sauteed"),
    ("Gulab Jamun",    "dessert",         375,   3.8,  56.0,  15.5,  0.2, "very_high", 60, "deep_fried"),

    # International Foods — values from USDA FoodData Central SR Legacy
    ("Pizza",           "pizza",          266,  11.4,  32.9,  10.4,  2.3, "medium",  200, "baked"),
    ("Burger",          "sandwich",       295,  17.0,  23.5,  14.5,  0.9, "high",    200, "grilled"),
    ("French Fries",    "fried_snack",    312,   3.4,  41.4,  14.7,  3.8, "very_high",150, "deep_fried"),
    ("Caesar Salad",    "salad",          122,   6.6,   6.5,   7.8,  1.8, "low",     250, "raw"),
    ("Spaghetti Bolognese","pasta",       130,   7.2,  15.8,  4.2,  1.4, "medium",  300, "cooked"),
    ("Sushi",           "seafood",        145,   5.8,  26.2,  1.9,  0.4, "very_low",180, "raw"),
    ("Fried Chicken",   "fried_meat",     318,  19.8,  14.5,  20.2,  0.4, "very_high",150, "deep_fried"),
    ("Grilled Salmon",  "grilled_fish",   206,  22.1,   0.0,  12.4,  0.0, "low",    180, "grilled"),
    ("Tacos",           "wrap",           224,   8.5,  20.2,  11.8,  2.3, "medium",  150, "pan_fried"),
    ("Pad Thai",        "noodles",        168,   7.8,  24.6,  4.8,  1.0, "medium",  250, "stir_fried"),
    ("Ice Cream",       "dessert",        207,   3.5,  23.6,  11.0,  0.4, "low",    100, "frozen"),
    ("Pancakes",        "bread",          227,   5.8,  28.2,  10.2,  0.8, "medium",  150, "pan_fried"),
    ("Omelette",        "egg_dish",       155,  10.8,   0.8,  12.2,  0.0, "medium",  120, "pan_fried"),
    ("Steak",           "grilled_meat",   271,  26.4,   0.0,  17.6,  0.0, "medium",  200, "grilled"),
    ("Soup",            "soup",            44,   2.8,   6.5,   0.8,  1.2, "very_low",300, "cooked"),
    ("Fried Rice",      "rice_dish",      185,   4.8,  28.2,  5.8,  0.8, "medium",  250, "stir_fried"),
    ("Spring Roll",     "fried_snack",    248,   5.2,  24.5,  13.8,  1.4, "very_high",100, "deep_fried"),
    ("Fruit Salad",     "salad",           48,   0.6,  12.2,  0.2,  1.8, "very_low",200, "raw"),
    ("Yogurt",          "dairy",           59,   3.5,   4.7,  3.2,  0.0, "very_low",150, "raw"),
    ("Sandwich",        "sandwich",       250,  10.2,  30.5,  9.8,  2.2, "low",     180, "raw"),
    ("Pasta Alfredo",   "pasta",          218,   7.8,  25.4,  9.8,  1.2, "high",    300, "cooked"),
    ("Hot Dog",         "sandwich",       290,  10.0,  23.5,  17.5,  0.8, "high",   150, "grilled"),
    ("Waffles",         "bread",          292,   7.5,  33.5,  13.8,  0.8, "medium", 150, "baked"),
    ("Chicken Wings",   "fried_meat",     290,  18.5,  10.2,  19.5,  0.2, "very_high",150, "deep_fried"),
    ("Grilled Vegetables","vegetable",     54,   2.0,   8.5,   1.8,  2.8, "low",    200, "grilled"),
    ("Rice Bowl",       "rice_dish",      130,   2.2,  28.5,  0.4,  0.4, "very_low",250, "steamed"),
    ("Mashed Potatoes", "vegetable",      113,   2.0,  17.2,  4.2,  1.4, "medium", 200, "cooked"),
    ("Curry Rice",      "rice_dish",      152,   4.8,  22.5,  4.8,  1.0, "medium", 300, "cooked"),
    ("Chocolate Cake",  "dessert",        366,   5.0,  50.5,  16.5,  1.8, "medium",120, "baked"),
    ("Cheesecake",      "dessert",        321,   5.8,  25.8,  22.5,  0.2, "medium",120, "baked"),
    # Additional South Indian / street food items
    ("Chai",            "beverage",        36,   1.4,   5.2,   1.2,  0.0, "very_low", 200, "cooked"),
]

# Food categories for the CNN classifier
FOOD_CLASSES = [item[0] for item in FOOD_DATA]


def get_db():
    """Get database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize and seed the database."""
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS food_nutrition (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE,
            category TEXT NOT NULL,
            calories_per_100g REAL NOT NULL,
            protein_g REAL NOT NULL,
            carbs_g REAL NOT NULL,
            fat_g REAL NOT NULL,
            fiber_g REAL NOT NULL,
            oil_content_estimate TEXT NOT NULL,
            serving_size_g REAL NOT NULL,
            cooking_method TEXT NOT NULL
        )
    """)

    for item in FOOD_DATA:
        try:
            cursor.execute("""
                INSERT OR IGNORE INTO food_nutrition
                (name, category, calories_per_100g, protein_g, carbs_g, fat_g, fiber_g,
                 oil_content_estimate, serving_size_g, cooking_method)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, item)
        except sqlite3.IntegrityError:
            pass

    conn.commit()
    conn.close()


def lookup_food(food_name):
    """Look up nutritional info by food name."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM food_nutrition WHERE name = ?", (food_name,))
    row = cursor.fetchone()
    conn.close()

    if row:
        return dict(row)
    return None


def get_all_foods():
    """Get all food items from the database."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM food_nutrition ORDER BY name")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def search_food(query):
    """Search for food items by partial name match."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM food_nutrition WHERE name LIKE ? ORDER BY name",
        (f"%{query}%",),
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


# Initialize database on import
init_db()
