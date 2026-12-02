import os

import gradio as gr
import pandas as pd
import plotly.express as px

from agent import ask_agent
from catalog_tools import load_catalog


# ==========================================
# 1. LOAD PRODUCT CATALOG
# ==========================================

df = load_catalog().copy()

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["reviews"] = pd.to_numeric(df["reviews"], errors="coerce")

df = df.dropna(subset=["price", "rating"])

categories = ["All"] + sorted(
    df["category"].dropna().unique().tolist()
)

brands = ["All"] + sorted(
    df["brand"].dropna().unique().tolist()
)

product_names = df["product_name"].dropna().tolist()


# ==========================================
# 2. DASHBOARD STATISTICS
# ==========================================

def dashboard_summary():

    total_products = len(df)
    total_categories = df["category"].nunique()
    total_brands = df["brand"].nunique()
    average_price = df["price"].mean()
    average_rating = df["rating"].mean()

    return f"""
    ## 📊 Procurement Overview

    | Business Metric | Value |
    |---|---:|
    | Total Products | **{total_products}** |
    | Product Categories | **{total_categories}** |
    | Brands | **{total_brands}** |
    | Average Price | **₹{average_price:,.2f}** |
    | Average Customer Rating | **⭐ {average_rating:.2f}** |
    """


def category_chart():

    category_data = (
        df.groupby("category")
        .size()
        .reset_index(name="product_count")
    )

    fig = px.pie(
        category_data,
        names="category",
        values="product_count",
        title="Products by Category",
        hole=0.4
    )

    return fig


def price_chart():

    chart_data = df.sort_values(
        "price", ascending=True
    )

    fig = px.bar(
        chart_data,
        x="product_name",
        y="price",
        color="category",
        title="Product Price Comparison",
        labels={
            "product_name": "Product",
            "price": "Price (INR)"
        }
    )

    fig.update_layout(
        xaxis_tickangle=-35,
        yaxis_title="Price (₹)"
    )

    return fig


# ==========================================
# 3. PRODUCT SEARCH AND FILTER
# ==========================================

def search_catalog(
    category,
    brand,
    max_price,
    min_rating,
    keyword
):

    results = df.copy()

    if category != "All":
        results = results[
            results["category"].str.lower()
            == category.lower()
        ]

    if brand != "All":
        results = results[
            results["brand"].str.lower()
            == brand.lower()
        ]

    if max_price is not None:
        results = results[
            results["price"] <= max_price
        ]

    if min_rating is not None:
        results = results[
            results["rating"] >= min_rating
        ]

    if keyword and keyword.strip():
        results = results[
            results["product_name"].str.contains(
                keyword.strip(),
                case=False,
                na=False
            )
        ]

    return results


def filter_products(
    category,
    brand,
    max_price,
    min_rating,
    keyword
):

    results = search_catalog(
        category,
        brand,
        max_price,
        min_rating,
        keyword
    )

    message = f"Found **{len(results)} products**."

    return results, message


# ==========================================
# 4. PRODUCT COMPARISON
# ==========================================

def compare_selected_products(selected_products):

    if not selected_products:
        return pd.DataFrame()

    results = df[
        df["product_name"].isin(selected_products)
    ].copy()

    return results.sort_values("price")


# ==========================================
# 5. SHOPPING CART
# ==========================================

def empty_cart():
    return pd.DataFrame(
        columns=[
            "Product",
            "Unit Price",
            "Quantity",
            "Total"
        ]
    )


def add_to_cart(product_name, quantity, cart):

    if not product_name:
        return cart, cart_dataframe(cart), "Please select a product."

    if quantity is None or quantity < 1:
        return cart, cart_dataframe(cart), "Enter a valid quantity."

    quantity = int(quantity)

    selected = df[
        df["product_name"] == product_name
    ]

    if selected.empty:
        return cart, cart_dataframe(cart), "Product not found."

    product = selected.iloc[0]

    updated_cart = [item.copy() for item in cart]

    existing = next(
        (
            item for item in updated_cart
            if item["product_name"] == product_name
        ),
        None
    )

    if existing:
        existing["quantity"] += quantity
    else:
        updated_cart.append({
            "product_name": product_name,
            "price": float(product["price"]),
            "quantity": quantity
        })

    total = sum(
        item["price"] * item["quantity"]
        for item in updated_cart
    )

    message = (
        f"Added **{product_name}**. "
        f"Cart total: **₹{total:,.2f}**"
    )

    return updated_cart, cart_dataframe(updated_cart), message


def cart_dataframe(cart):

    if not cart:
        return empty_cart()

    records = []

    for item in cart:
        line_total = item["price"] * item["quantity"]

        records.append({
            "Product": item["product_name"],
            "Unit Price": item["price"],
            "Quantity": item["quantity"],
            "Total": line_total
        })

    return pd.DataFrame(records)


def cart_summary(cart):

    total_items = sum(
        item["quantity"] for item in cart
    )

    total_value = sum(
        item["price"] * item["quantity"]
        for item in cart
    )

    return f"""
    ### 🛒 Shopping Cart Summary

    - Total items: **{total_items}**
    - Total purchase value: **₹{total_value:,.2f}**
    """


def clear_cart():

    return [], empty_cart(), "Shopping cart cleared."


# ==========================================
# 6. OPENAI AI ASSISTANT
# ==========================================

def chat_with_agent(message, history):

    try:
        answer = ask_agent(message)
        return answer

    except Exception as error:

        print("AI Assistant Error:", error)

        return (
            "Sorry, something went wrong. "
            "Please check your OpenAI API configuration."
        )


# ==========================================
# 7. BUILD WEB APPLICATION
# ==========================================

with gr.Blocks(
    title="AI Procurement Portal",
    theme=gr.themes.Soft()
) as demo:

    cart_state = gr.State([])

    gr.Markdown(
        """
        # 🛒 AI Procurement Portal

        ### Intelligent Product Discovery and Purchasing

        Search products, compare prices, analyze ratings
        and prepare your shopping cart.
        """
    )

    with gr.Tabs():

        # ----------------------------------
        # DASHBOARD
        # ----------------------------------

        with gr.Tab("📊 Dashboard"):

            gr.Markdown(
                value=dashboard_summary()
            )

            with gr.Row():

                with gr.Column():
                    gr.Plot(
                        value=category_chart(),
                        label="Category Distribution"
                    )

                with gr.Column():
                    gr.Plot(
                        value=price_chart(),
                        label="Price Comparison"
                    )

        # ----------------------------------
        # PRODUCT CATALOG
        # ----------------------------------

        with gr.Tab("📦 Product Catalog"):

            gr.Markdown("### Search and Filter Products")

            with gr.Row():

                category_filter = gr.Dropdown(
                    choices=categories,
                    value="All",
                    label="Category"
                )

                brand_filter = gr.Dropdown(
                    choices=brands,
                    value="All",
                    label="Brand"
                )

            with gr.Row():

                max_price_filter = gr.Number(
                    value=float(df["price"].max()),
                    label="Maximum Price (₹)"
                )

                min_rating_filter = gr.Number(
                    value=0,
                    label="Minimum Rating"
                )

                keyword_filter = gr.Textbox(
                    label="Product Name",
                    placeholder="Search HP, Lenovo, Logitech..."
                )

            search_button = gr.Button(
                "🔍 Search Products",
                variant="primary"
            )

            search_status = gr.Markdown()

            product_results = gr.Dataframe(
                value=df,
                interactive=False,
                label="Product Search Results"
            )

            search_button.click(
                fn=filter_products,
                inputs=[
                    category_filter,
                    brand_filter,
                    max_price_filter,
                    min_rating_filter,
                    keyword_filter
                ],
                outputs=[
                    product_results,
                    search_status
                ]
            )

        # ----------------------------------
        # PRODUCT COMPARISON
        # ----------------------------------

        with gr.Tab("⚖️ Compare Products"):

            gr.Markdown(
                "### Select products to compare"
            )

            comparison_selection = gr.Dropdown(
                choices=product_names,
                multiselect=True,
                label="Select Products",
                info="Select two or more products."
            )

            compare_button = gr.Button(
                "Compare Products",
                variant="primary"
            )

            comparison_results = gr.Dataframe(
                interactive=False,
                label="Product Comparison"
            )

            compare_button.click(
                fn=compare_selected_products,
                inputs=comparison_selection,
                outputs=comparison_results
            )

        # ----------------------------------
        # SHOPPING CART
        # ----------------------------------

        with gr.Tab("🛒 Shopping Cart"):

            gr.Markdown(
                "### Build your purchase cart"
            )

            with gr.Row():

                cart_product = gr.Dropdown(
                    choices=product_names,
                    label="Select Product"
                )

                cart_quantity = gr.Number(
                    value=1,
                    precision=0,
                    label="Quantity"
                )

            add_button = gr.Button(
                "➕ Add to Cart",
                variant="primary"
            )

            cart_status = gr.Markdown()

            cart_table = gr.Dataframe(
                value=empty_cart(),
                interactive=False,
                label="Selected Products"
            )

            cart_total = gr.Markdown(
                value=cart_summary([])
            )

            add_button.click(
                fn=add_to_cart,
                inputs=[
                    cart_product,
                    cart_quantity,
                    cart_state
                ],
                outputs=[
                    cart_state,
                    cart_table,
                    cart_status
                ]
            ).then(
                fn=cart_summary,
                inputs=cart_state,
                outputs=cart_total
            )

            clear_button = gr.Button(
                "🗑️ Clear Cart"
            )

            clear_button.click(
                fn=clear_cart,
                outputs=[
                    cart_state,
                    cart_table,
                    cart_status
                ]
            ).then(
                fn=cart_summary,
                inputs=cart_state,
                outputs=cart_total
            )

        # ----------------------------------
        # AI ASSISTANT
        # ----------------------------------

        with gr.Tab("🤖 AI Assistant"):

            gr.Markdown(
                """
                ### Your AI Product Procurement Assistant

                Ask questions in natural language.

                Examples:
                - Find the cheapest laptops.
                - Show the highest-rated keyboards.
                - Find laptops under ₹75,000.
                - Compare HP and Lenovo laptops.
                - Find the best value-for-money products.
                """
            )

            gr.ChatInterface(
                fn=chat_with_agent,
                chatbot=gr.Chatbot(height=450),
                title="Chat with AI Procurement Assistant"
            )

    gr.Markdown(
        """
        ---
        **AI Procurement Portal | Python | Gradio | Plotly | OpenAI**
        """
    )


# ==========================================
# 8. LAUNCH APPLICATION
# ==========================================

#if __name__ == "__main__":
#    demo.launch()

# ==========================================
# 8. LAUNCH APPLICATION
# ==========================================

if __name__ == "__main__":

  #  port = int(os.environ.get("PORT", 7860))

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )