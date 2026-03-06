"""
NutriVision – Nutritional Information Database
SQLite database seeded with common food items and their nutritional values.
"""

import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "nutrition.db")

FOOD_DATA = [
    # (name, category, calories_per_100g, protein_g, carbs_g, fat_g, fiber_g, oil_content_estimate, serving_size_g, cooking_method)
    # Indian Foods
    ("Butter Chicken", "curry", 148, 14.0, 6.0, 8.0, 0.5, "high", 250, "fried"),
    ("Dal Tadka", "lentils", 104, 7.0, 13.0, 3.0, 4.0, "medium", 200, "tempered"),
    ("Paneer Tikka", "grilled_paneer", 265, 18.0, 5.0, 20.0, 0.3, "medium", 150, "grilled"),
    ("Biryani", "rice_dish", 168, 6.5, 25.0, 5.0, 0.8, "medium", 300, "cooked"),
    ("Samosa", "fried_snack", 262, 5.0, 28.0, 14.5, 2.0, "very_high", 100, "deep_fried"),
    ("Roti", "bread", 120, 3.5, 25.0, 1.0, 1.8, "low", 40, "dry_cooked"),
    ("Naan", "bread", 260, 9.0, 43.0, 5.0, 2.0, "medium", 90, "tandoor"),
    ("Chole", "lentils", 164, 9.0, 27.0, 3.0, 8.0, "medium", 200, "cooked"),
    ("Aloo Gobi", "vegetable", 90, 3.0, 12.0, 4.0, 3.0, "medium", 200, "sauteed"),
    ("Palak Paneer", "curry", 170, 10.0, 8.0, 12.0, 2.5, "medium", 200, "cooked"),
    ("Idli", "steamed", 58, 2.0, 12.0, 0.2, 0.5, "very_low", 80, "steamed"),
    ("Dosa", "fried_snack", 168, 4.0, 27.0, 5.0, 1.0, "medium", 120, "pan_fried"),
    ("Vada", "fried_snack", 290, 7.0, 30.0, 15.0, 3.0, "very_high", 80, "deep_fried"),
    ("Poha", "rice_dish", 130, 3.0, 22.0, 3.5, 1.5, "low", 200, "sauteed"),
    ("Upma", "grain", 125, 3.5, 20.0, 4.0, 1.0, "low", 200, "sauteed"),
    ("Tandoori Chicken", "grilled_meat", 148, 25.0, 3.0, 4.0, 0.2, "low", 200, "grilled"),
    ("Fish Curry", "curry", 140, 16.0, 5.0, 6.5, 0.3, "medium", 250, "cooked"),
    ("Rajma", "lentils", 127, 8.5, 22.5, 0.5, 6.3, "low", 200, "cooked"),
    ("Pav Bhaji", "vegetable", 210, 5.0, 30.0, 8.0, 3.0, "high", 300, "sauteed"),
    ("Gulab Jamun", "dessert", 380, 4.0, 55.0, 16.0, 0.3, "very_high", 60, "deep_fried"),

    # International Foods
    ("Pizza", "pizza", 266, 11.0, 33.0, 10.0, 2.0, "medium", 200, "baked"),
    ("Burger", "sandwich", 295, 17.0, 24.0, 14.0, 1.0, "high", 200, "grilled"),
    ("French Fries", "fried_snack", 312, 3.4, 41.0, 15.0, 3.8, "very_high", 150, "deep_fried"),
    ("Caesar Salad", "salad", 127, 7.0, 7.0, 8.0, 2.0, "low", 250, "raw"),
    ("Spaghetti Bolognese", "pasta", 131, 7.0, 16.0, 4.5, 1.5, "medium", 300, "cooked"),
    ("Sushi", "seafood", 143, 6.0, 25.0, 2.0, 0.5, "very_low", 180, "raw"),
    ("Fried Chicken", "fried_meat", 320, 20.0, 15.0, 20.0, 0.5, "very_high", 150, "deep_fried"),
    ("Grilled Salmon", "grilled_fish", 208, 22.0, 0.0, 13.0, 0.0, "low", 180, "grilled"),
    ("Tacos", "wrap", 226, 9.0, 20.0, 12.0, 2.5, "medium", 150, "pan_fried"),
    ("Pad Thai", "noodles", 170, 8.0, 24.0, 5.0, 1.0, "medium", 250, "stir_fried"),
    ("Ice Cream", "dessert", 207, 3.5, 24.0, 11.0, 0.5, "low", 100, "frozen"),
    ("Pancakes", "bread", 227, 6.0, 28.0, 10.0, 1.0, "medium", 150, "pan_fried"),
    ("Omelette", "egg_dish", 154, 11.0, 1.0, 12.0, 0.0, "medium", 120, "pan_fried"),
    ("Steak", "grilled_meat", 271, 26.0, 0.0, 18.0, 0.0, "medium", 200, "grilled"),
    ("Soup", "soup", 45, 3.0, 6.0, 1.0, 1.5, "very_low", 300, "cooked"),
    ("Fried Rice", "rice_dish", 186, 5.0, 28.0, 6.0, 1.0, "medium", 250, "stir_fried"),
    ("Spring Roll", "fried_snack", 250, 5.0, 25.0, 14.0, 1.5, "very_high", 100, "deep_fried"),
    ("Fruit Salad", "salad", 50, 0.8, 12.0, 0.3, 2.0, "very_low", 200, "raw"),
    ("Yogurt", "dairy", 59, 3.5, 5.0, 3.0, 0.0, "very_low", 150, "raw"),
    ("Sandwich", "sandwich", 250, 10.0, 30.0, 10.0, 2.0, "low", 180, "raw"),
    ("Pasta Alfredo", "pasta", 220, 8.0, 25.0, 10.0, 1.0, "high", 300, "cooked"),
    ("Hot Dog", "sandwich", 290, 10.0, 24.0, 17.0, 1.0, "high", 150, "grilled"),
    ("Waffles", "bread", 291, 8.0, 33.0, 14.0, 1.0, "medium", 150, "baked"),
    ("Chicken Wings", "fried_meat", 290, 18.0, 10.0, 20.0, 0.2, "very_high", 150, "deep_fried"),
    ("Grilled Vegetables", "vegetable", 55, 2.0, 8.0, 2.0, 3.0, "low", 200, "grilled"),
    ("Rice Bowl", "rice_dish", 130, 2.5, 28.0, 0.5, 0.5, "very_low", 250, "steamed"),
    ("Mashed Potatoes", "vegetable", 113, 2.0, 17.0, 4.0, 1.5, "medium", 200, "cooked"),
    ("Curry Rice", "rice_dish", 155, 5.0, 22.0, 5.0, 1.0, "medium", 300, "cooked"),
    ("Chocolate Cake", "dessert", 370, 5.0, 50.0, 17.0, 2.0, "medium", 120, "baked"),
    ("Cheesecake", "dessert", 321, 6.0, 26.0, 22.0, 0.3, "medium", 120, "baked"),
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
