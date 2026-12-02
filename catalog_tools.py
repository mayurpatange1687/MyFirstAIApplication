
import pandas as pd


# Load product catalog from CSV
def load_catalog(file_path="products.csv"):
    return pd.read_csv(file_path)


# Search products using filters
def search_products(
    df,
    category=None,
    max_price=None,
    min_rating=None,
    brand=None,
    min_ram=None
):
    results = df.copy()

    if category:
        results = results[
            results["category"].str.lower() == category.lower()
        ]

    if max_price is not None:
        results = results[results["price"] <= max_price]

    if min_rating is not None:
        results = results[results["rating"] >= min_rating]

    if brand:
        results = results[
            results["brand"].str.lower() == brand.lower()
        ]

    if min_ram is not None:
        ram_numeric = pd.to_numeric(
            results["ram"].str.replace("GB", "", regex=False),
            errors="coerce"
        )

        results = results[ram_numeric >= min_ram]

    return results


# Get cheapest products
def get_cheapest_products(df, category=None, limit=5):
    results = df.copy()

    if category:
        results = results[
            results["category"].str.lower() == category.lower()
        ]

    return results.sort_values("price").head(limit)


# Get highest rated products
def get_top_rated_products(df, category=None, limit=5):
    results = df.copy()

    if category:
        results = results[
            results["category"].str.lower() == category.lower()
        ]

    return results.sort_values(
        by=["rating", "reviews"],
        ascending=False
    ).head(limit)


# Get most expensive products
def get_expensive_products(df, category=None, limit=5):
    results = df.copy()

    if category:
        results = results[
            results["category"].str.lower() == category.lower()
        ]

    return results.sort_values(
        "price",
        ascending=False
    ).head(limit)


# Compare products by name
def compare_products(df, product_names):
    results = df[
        df["product_name"].str.lower().isin(
            [name.lower() for name in product_names]
        )
    ]

    return results.sort_values("price")


# Calculate best value products
def get_best_value_products(df, category=None, limit=5):
    results = df.copy()

    if category:
        results = results[
            results["category"].str.lower() == category.lower()
        ]

    if results.empty:
        return results

    results["rating_score"] = (
        results["rating"] / results["rating"].max()
    )

    results["price_score"] = (
        results["price"].min() / results["price"]
    )

    results["value_score"] = (
        results["rating_score"] * 0.70
        + results["price_score"] * 0.30
    )

    return results.sort_values(
        "value_score",
        ascending=False
    ).head(limit)
