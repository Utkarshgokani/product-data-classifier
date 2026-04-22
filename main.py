import pandas as pd

# -------------------------------
# LOAD DATA (SAFE)
# -------------------------------
def load_data(path="data.csv"):
    df = pd.read_csv(path)

    # Normalize column names
    df.columns = df.columns.str.lower().str.strip()

    # FORCE FIX (works for ANY dataset)
    df = df.iloc[:, :2]
    df.columns = ["product_name", "description"]

    df.dropna(inplace=True)

    return df.head(200)


# -------------------------------
# CATEGORY LOGIC
# -------------------------------
CATEGORIES = {
    "electronics": ["iphone", "samsung", "laptop", "mobile", "tv", "camera"],
    "clothing": ["shirt", "t-shirt", "jeans", "shoes", "jacket"],
    "accessories": ["wallet", "belt", "watch", "bag", "sunglasses"]
}

def classify_product(name):
    name = str(name).lower()
    for category, keywords in CATEGORIES.items():
        for word in keywords:
            if word in name:
                return category
    return "other"


# -------------------------------
# PROCESSING PIPELINE
# -------------------------------
def process_data(df):
    df = df.copy()

    # category
    df["category"] = df["product_name"].apply(classify_product)

    # duplicates
    df["is_duplicate"] = df.duplicated(subset=["product_name"], keep=False)

    # description quality
    df["description_quality"] = df["description"].apply(
        lambda x: "Good" if len(str(x)) > 20 else "Poor"
    )

    # AI simulation
    df["ai_description"] = df["product_name"].apply(
        lambda x: f"This is a high-quality {x} designed for modern users."
    )

    df["ai_quality"] = df["ai_description"].apply(
        lambda x: "Good" if "high-quality" in x else "Average"
    )

    return df