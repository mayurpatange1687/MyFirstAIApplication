
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from catalog_tools import (
    load_catalog,
    search_products,
    get_cheapest_products,
    get_top_rated_products,
    get_expensive_products,
    compare_products,
    get_best_value_products
)


# ---------------------------------------
# Load environment and initialize API
# ---------------------------------------

load_dotenv()

client = OpenAI()

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")

df = load_catalog()


# ---------------------------------------
# Define tools available to the AI
# ---------------------------------------

tools = [
    {
        "type": "function",
        "name": "search_products",
        "description": "Search products using category, budget, rating, brand and RAM.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": ["string", "null"]},
                "max_price": {"type": ["number", "null"]},
                "min_rating": {"type": ["number", "null"]},
                "brand": {"type": ["string", "null"]},
                "min_ram": {"type": ["number", "null"]}
            },
            "required": [
                "category",
                "max_price",
                "min_rating",
                "brand",
                "min_ram"
            ],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "get_cheapest_products",
        "description": "Find the cheapest products in a category.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": ["string", "null"]},
                "limit": {"type": "integer"}
            },
            "required": ["category", "limit"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "get_top_rated_products",
        "description": "Find highest rated products in a category.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": ["string", "null"]},
                "limit": {"type": "integer"}
            },
            "required": ["category", "limit"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "get_expensive_products",
        "description": "Find most expensive products in a category.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": ["string", "null"]},
                "limit": {"type": "integer"}
            },
            "required": ["category", "limit"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "get_best_value_products",
        "description": "Rank products using price and customer rating.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": ["string", "null"]},
                "limit": {"type": "integer"}
            },
            "required": ["category", "limit"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "compare_products",
        "description": "Compare products by their exact names.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_names": {
                    "type": "array",
                    "items": {"type": "string"}
                }
            },
            "required": ["product_names"],
            "additionalProperties": False
        },
        "strict": True
    }
]


# ---------------------------------------
# Python tool execution
# ---------------------------------------

def execute_tool(tool_name, arguments):

    if tool_name == "search_products":

        result = search_products(
            df,
            category=arguments["category"],
            max_price=arguments["max_price"],
            min_rating=arguments["min_rating"],
            brand=arguments["brand"],
            min_ram=arguments["min_ram"]
        )

    elif tool_name == "get_cheapest_products":

        result = get_cheapest_products(
            df,
            category=arguments["category"],
            limit=arguments["limit"]
        )

    elif tool_name == "get_top_rated_products":

        result = get_top_rated_products(
            df,
            category=arguments["category"],
            limit=arguments["limit"]
        )

    elif tool_name == "get_expensive_products":

        result = get_expensive_products(
            df,
            category=arguments["category"],
            limit=arguments["limit"]
        )

    elif tool_name == "get_best_value_products":

        result = get_best_value_products(
            df,
            category=arguments["category"],
            limit=arguments["limit"]
        )

    elif tool_name == "compare_products":

        result = compare_products(
            df,
            product_names=arguments["product_names"]
        )

    else:
        return {"error": "Tool not found"}

    return result.to_dict(orient="records")


# ---------------------------------------
# AI Agent function
# ---------------------------------------

def ask_agent(user_question):

    instructions = """
    You are an AI Product Catalog Assistant.

    You must use the product catalog tools to answer
    questions involving product prices, ratings,
    rankings, comparisons and recommendations.

    Rules:
    - Never invent catalog information.
    - Use Python tools to retrieve actual data.
    - Explain recommendations in simple language.
    - Prices must be displayed in Indian Rupees.
    - If a product is not found, say so.
    - For cheapest products use the cheapest tool.
    - For ratings use the top-rated tool.
    - For comparisons use the compare tool.
    - For value-for-money use the best-value tool.
    """

    response = client.responses.create(
        model=MODEL,
        instructions=instructions,
        input=user_question,
        tools=tools
    )

    # Tool calling loop
    while True:

        tool_calls = [
            item for item in response.output
            if item.type == "function_call"
        ]

        # AI has finished answering
        if not tool_calls:
            return response.output_text

        tool_outputs = []

        for tool_call in tool_calls:

            print(f"AI requested tool: {tool_call.name}")

            arguments = json.loads(tool_call.arguments)

            result = execute_tool(
                tool_call.name,
                arguments
            )

            tool_outputs.append({
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": json.dumps(
                    result,
                    ensure_ascii=False
                )
            })

        # Continue the AI conversation with tool results
        response = client.responses.create(
            model=MODEL,
            instructions=instructions,
            input=[
                *response.output,
                *tool_outputs
            ],
            tools=tools
        )
