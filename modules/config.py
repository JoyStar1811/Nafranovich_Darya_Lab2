from pathlib import Path

RANDOM_STATE = 18
TARGET = "rent_rub"
ID_COLUMN = "listing_id"
RAW_ENCODING = "cp1251"
RAW_FILE = Path("data/raw/rent_v18.csv")
TEST_SIZE = 0.20
VALIDATION_SIZE_OF_DEVELOPMENT = 0.25
MIN_POSSIBLE_RENT = 1000

CATEGORICAL_COLUMNS = [
    "district", "house_type", "elevator", "rooms", "renovation",
    "furniture", "appliances", "parking", "pets_allowed", "seller_type",
]
NUMERIC_COLUMNS = [
    "year_built", "floors_total", "floor", "total_area", "living_area",
    "kitchen_area", "ceiling_height", "balcony", "metro_distance_m",
    "distance_to_center_km", "description_length", "photos_count",
    "publication_month", "publication_dayofyear",
]
DROPPED_FEATURES = ["listing_id", "response_time_hours"]
