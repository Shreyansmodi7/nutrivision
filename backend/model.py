"""
Backward-compatible model wrapper.

The old API imported FoodClassifier from model.py.
It now proxies to the CNN classifier in classification.py.
"""

from classification import FoodClassifier

__all__ = ["FoodClassifier"]
