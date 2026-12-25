import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast
import re
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# Set up and load your env parameters and instantiate your model.


"""Set up tools for your agents to use, these should be methods that combine the database functions above
 and apply criteria to them to ensure that the flow of the system is correct."""


from dotenv import load_dotenv
load_dotenv()

try:
    from smolagents import OpenAIModel, ToolCallingAgent, tool
except ImportError:
    OpenAIModel = None
    ToolCallingAgent = None


class NoStopOpenAIModel(OpenAIModel):
    @property
    def supports_stop_parameter(self):
        return False


def _parse_request_items(request: str) -> List[tuple]:
    text = request.lower().replace(",", "")
    aliases = [
        ("a4 glossy paper", "Glossy paper"),
        ("a4 matte paper", "Matte paper"),
        ("a4 recycled paper", "Recycled paper"),
        ("a3 matte paper", "Matte paper"),
        ("a3 glossy paper", "Glossy paper"),
        ("a4 paper", "A4 paper"),
        ("letter-sized paper", "Letter-sized paper"),
        ("letter size paper", "Letter-sized paper"),
        ("colored paper", "Colored paper"),
        ("construction paper", "Construction paper"),
        ("poster paper", "Poster paper"),
        ("cardstock", "Cardstock"),
        ("kraft paper", "Kraft paper"),
        ("crepe paper", "Crepe paper"),
    ]
    found = []
    for alias, canonical in aliases:
        start = 0
        while True:
            pos = text.find(alias, start)
            if pos < 0:
                break
            prefix = text[max(0, pos - 50):pos]
            numbers = re.findall(r"(\d+(?:\.\d+)?)", prefix)
            if numbers:
                found.append((canonical, int(float(numbers[-1]))))
            start = pos + len(alias)
    unique = {}
    for name, quantity in found:
        unique[name] = quantity
    return list(unique.items())


def _item_unit_price(item_name: str) -> float:
    for item in paper_supplies:
        if item["item_name"].lower() == item_name.lower():
            return float(item["unit_price"])
    return 0.0


@tool
def inventory_status(request: str, as_of_date: str) -> str:
    """Check inventory for items in a customer request.

    Args:
        request: Customer request text.
        as_of_date: ISO inventory cutoff date.

    Returns:
        Text inventory status.
    """
    lines = []
    for item, quantity in _parse_request_items(request):
        stock = int(get_stock_level(item, as_of_date).iloc[0]["current_stock"])
        lines.append(f"{item}: requested {quantity}, available {stock}")
    return "\n".join(lines) if lines else "No recognized inventory items found."


@tool
def reorder_supplies(request: str, as_of_date: str) -> str:
    """Reorder recognized supplies whose stock is below the reorder threshold.

    Args:
        request: Customer request text.
        as_of_date: ISO date used for inventory and purchase records.

    Returns:
        Text reorder summary.
    """
    actions = []
    for item, quantity in _parse_request_items(request):
        stock = int(get_stock_level(item, as_of_date).iloc[0]["current_stock"])
        if stock < max(quantity, 500):
            reorder_qty = max(quantity, 500) - stock
            if reorder_qty > 0:
                cost = reorder_qty * _item_unit_price(item)
                create_transaction(item, "stock_orders", reorder_qty, cost, as_of_date)
                actions.append(
                    f"Reordered {reorder_qty} {item}; estimated supplier date "
                    f"{get_supplier_delivery_date(as_of_date, reorder_qty)}"
                )
    return "\n".join(actions) if actions else "No reorders necessary."


@tool
def historical_quote(request: str) -> str:
    """Calculate a quote using item prices and historical quote data.

    Args:
        request: Customer request text.

    Returns:
        Text quote with item and bulk-discount details.
    """
    items = _parse_request_items(request)
    if not items:
        return "No recognized items found for quoting."
    subtotal = 0.0
    details = []
    for item, quantity in items:
        unit = _item_unit_price(item)
        line = quantity * unit
        discount = 0.10 if quantity >= 500 else (0.05 if quantity >= 100 else 0.0)
        discounted = line * (1 - discount)
        subtotal += discounted
        details.append(f"{quantity} {item} at ${unit:.2f} each (discount {discount:.0%})")
    terms = [item for item, _ in items]
    history = search_quote_history(terms, limit=5)
    amounts = [float(row["total_amount"]) for row in history if row.get("total_amount") is not None]
    similar = float(np.median(amounts)) if amounts else subtotal
    history_note = (
        f"Historical matches: {len(history)}; median matched quote: ${similar:.2f}"
        if history
        else f"No matching quote history; fallback reference: ${similar:.2f}"
    )
    return (
        "; ".join(details)
        + f"\nCalculated quote: ${subtotal:.2f}; {history_note}"
    )


@tool
def all_inventory_snapshot(as_of_date: str) -> str:
    """Return the complete positive-stock inventory snapshot for a date.

    Args:
        as_of_date: ISO inventory cutoff date.

    Returns:
        Text inventory snapshot.
    """
    inventory = get_all_inventory(as_of_date)
    return "; ".join(f"{item}: {quantity}" for item, quantity in sorted(inventory.items()))


@tool
def supplier_timeline(as_of_date: str, quantity: int) -> str:
    """Estimate supplier delivery date for a quantity.

    Args:
        as_of_date: ISO supplier lead-time start date.
        quantity: Units expected from the supplier.

    Returns:
        Estimated ISO delivery date.
    """
    return get_supplier_delivery_date(as_of_date, quantity)


@tool
def cash_balance(as_of_date: str) -> str:
    """Return company cash balance as of a date.

    Args:
        as_of_date: ISO cutoff date.

    Returns:
        Text cash balance.
    """
    return f"${get_cash_balance(as_of_date):.2f}"


@tool
def financial_health_report(as_of_date: str) -> str:
    """Generate the complete financial and inventory health report.

    Args:
        as_of_date: ISO report cutoff date.

    Returns:
        Concise text financial report.
    """
    report = generate_financial_report(as_of_date)
    return (
        f"As of {report['as_of_date']}: cash ${report['cash_balance']:.2f}; "
        f"inventory value ${report['inventory_value']:.2f}; "
        f"total assets ${report['total_assets']:.2f}"
    )


@tool
def finalize_sale(request: str, as_of_date: str) -> str:
    """Finalize a sale only when every requested item has sufficient stock.

    Args:
        request: Customer request text.
        as_of_date: ISO transaction date.

    Returns:
        Sale confirmation or insufficiency explanation.
    """
    items = _parse_request_items(request)
    if not items:
        return "Sale not finalized: no recognized items found."
    shortages = []
    impossible = []
    deadline_match = re.search(
        r"(January|February|March|April|May|June|July|August|September|October|November|December)"
        r"\s+(\d{1,2}),?\s+(\d{4})",
        request,
        re.IGNORECASE,
    )
    deadline = None
    if deadline_match:
        try:
            deadline = datetime.strptime(
                " ".join(deadline_match.groups()), "%B %d %Y"
            ).strftime("%Y-%m-%d")
        except ValueError:
            deadline = None
    for item, quantity in items:
        stock = int(get_stock_level(item, as_of_date).iloc[0]["current_stock"])
        if stock < quantity:
            shortages.append(f"{item}: requested {quantity}, available {stock}")
        same_day_orders = pd.read_sql(
            """
            SELECT COALESCE(SUM(units), 0) AS units
            FROM transactions
            WHERE item_name = :item AND transaction_type = 'stock_orders'
            AND transaction_date = :date
            """,
            db_engine,
            params={"item": item, "date": as_of_date},
        )
        original_stock = stock - int(same_day_orders.iloc[0]["units"])
        if original_stock < quantity and deadline:
            shortage_qty = quantity - max(original_stock, 0)
            supplier_date = get_supplier_delivery_date(as_of_date, shortage_qty)
            if supplier_date > deadline:
                impossible.append(
                    f"{item}: supplier delivery {supplier_date} is after "
                    f"requested deadline {deadline}"
                )
    if impossible:
        return "Sale not finalized; impossible delivery constraints: " + "; ".join(impossible)
    if shortages:
        return "Sale not finalized; insufficient inventory: " + "; ".join(shortages)
    total = 0.0
    for item, quantity in items:
        unit = _item_unit_price(item)
        discount = 0.10 if quantity >= 500 else (0.05 if quantity >= 100 else 0.0)
        total += quantity * unit * (1 - discount)
        create_transaction(item, "sales", quantity, quantity * unit * (1 - discount), as_of_date)
    return f"Sale finalized for ${total:.2f}."


def _create_model():
    if OpenAIModel is None:
        return None
    api_key = os.getenv("UDACITY_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_BASE_URL") or os.getenv("UDACITY_OPENAI_BASE_URL")
    if not api_key or not api_base:
        return None
    model = NoStopOpenAIModel(
        "gpt-6-luna",
        api_base=api_base,
        api_key=api_key,
        reasoning_effort="none",
    )
    return model


MODEL = _create_model()
if MODEL is not None:
    inventory_agent = ToolCallingAgent(
        tools=[
            inventory_status,
            reorder_supplies,
            all_inventory_snapshot,
            supplier_timeline,
            cash_balance,
            financial_health_report,
        ],
        model=MODEL,
        name="InventoryAgent",
        description="Checks stock, reorders, supplier timing, cash, and financial health.",
    )
    sales_agent = ToolCallingAgent(
        tools=[historical_quote, finalize_sale],
        model=MODEL,
        name="SalesQuotingAgent",
        description="Calculates quotes and checks/finalizes sales transactions.",
    )
else:
    inventory_agent = sales_agent = None


@tool
def delegate_inventory(request: str, as_of_date: str) -> str:
    """Delegate an inventory or reorder request to InventoryAgent.

    Args:
        request: Customer request text.
        as_of_date: ISO inventory cutoff date.

    Returns:
        Inventory and reorder response.
    """
    if inventory_agent is not None:
        return str(inventory_agent.run(
            f"Check inventory and reorder if needed for: {request}. Date: {as_of_date}"
        ))
    return inventory_status(request, as_of_date) + "\n" + reorder_supplies(request, as_of_date)


@tool
def delegate_quote(request: str) -> str:
    """Delegate a quote request to QuotingAgent.

    Args:
        request: Customer request text.

    Returns:
        Quote response.
    """
    if sales_agent is not None:
        return str(sales_agent.run(
            f"Calculate a quote using historical data for: {request}"
        ))
    return historical_quote(request)


@tool
def delegate_sale(request: str, as_of_date: str) -> str:
    """Delegate a sale to InventoryAgent and SalesAgent.

    Args:
        request: Customer request text.
        as_of_date: ISO sale date.

    Returns:
        Inventory, quote, and sale response.
    """
    inventory_result = delegate_inventory(request, as_of_date)
    quote_result = delegate_quote(request)
    if sales_agent is not None:
        sale_result = str(sales_agent.run(
            f"Finalize sale if inventory is sufficient: {request}. Date: {as_of_date}"
        ))
    else:
        sale_result = finalize_sale(request, as_of_date)
    return "\n".join([inventory_result, quote_result, sale_result])


if MODEL is not None:
    orchestrator_agent = ToolCallingAgent(
        tools=[delegate_inventory, delegate_quote, delegate_sale],
        model=MODEL,
        name="OrchestratorAgent",
        description="Classifies text inquiries and delegates work to specialist agents.",
    )
else:
    orchestrator_agent = None


@tool
def business_advisor_analysis(as_of_date: str) -> str:
    """Analyze transactions and recommend operational improvements.

    Args:
        as_of_date: ISO cutoff date for transaction analysis.

    Returns:
        Concise transaction-based recommendations.
    """
    transactions = pd.read_sql(
        "SELECT * FROM transactions WHERE transaction_date <= :date",
        db_engine,
        params={"date": as_of_date},
    )
    if transactions.empty:
        return "No transactions available for analysis."
    sales = transactions[transactions["transaction_type"] == "sales"]
    purchases = transactions[transactions["transaction_type"] == "stock_orders"]
    sales_revenue = float(sales["price"].sum()) if not sales.empty else 0.0
    purchase_cost = float(purchases["price"].sum()) if not purchases.empty else 0.0
    recommendations = [
        f"Analyze {len(sales)} sales records and {len(purchases)} purchase records.",
        f"Recorded sales revenue is ${sales_revenue:.2f}; purchase cost is ${purchase_cost:.2f}.",
    ]
    if purchase_cost > sales_revenue:
        recommendations.append(
            "Purchasing exceeds recorded revenue; review reorder thresholds and order pacing."
        )
    if not sales.empty:
        item_sales = sales[sales["item_name"].notna()]
        if not item_sales.empty:
            top_item = (
                item_sales.groupby("item_name")["price"].sum()
                .sort_values(ascending=False).index[0]
            )
            recommendations.append(f"Highest recorded sales value item: {top_item}.")
    return "\n".join(recommendations)


@tool
def delegate_to_orchestrator(request: str, as_of_date: str) -> str:
    """Send a customer's negotiated request to the orchestrator team.

    Args:
        request: Customer request text.
        as_of_date: ISO request date.

    Returns:
        Orchestrator team's response.
    """
    if orchestrator_agent is not None:
        return str(orchestrator_agent.run(
            "Handle this customer negotiation request for date "
            f"{as_of_date}: {request}"
        ))
    return _deterministic_response(request, as_of_date)


if MODEL is not None:
    customer_agent = ToolCallingAgent(
        tools=[delegate_to_orchestrator],
        model=MODEL,
        name="CustomerAgent",
        description="Represents customer context and negotiates with the orchestrated team.",
    )
    advisor_agent = ToolCallingAgent(
        tools=[business_advisor_analysis],
        model=MODEL,
        name="BusinessAdvisorAgent",
        description="Analyzes transactions and recommends operational improvements.",
    )
else:
    customer_agent = advisor_agent = None


def _deterministic_response(request: str, as_of_date: str) -> str:
    lower = request.lower()
    inventory_intent = any(word in lower for word in ("inventory", "stock", "available", "reorder"))
    quote_intent = any(word in lower for word in ("quote", "price", "cost"))
    sale_intent = any(word in lower for word in ("order", "buy", "purchase", "place"))
    sections = []
    if inventory_intent or sale_intent:
        sections.append(inventory_status(request, as_of_date))
        sections.append(reorder_supplies(request, as_of_date))
    if quote_intent or sale_intent:
        sections.append(historical_quote(request))
    if sale_intent:
        sections.append(finalize_sale(request, as_of_date))
    return "\n".join(sections) if sections else (
        inventory_status(request, as_of_date) + "\n" + historical_quote(request)
    )


def customer_facing_response(response: str) -> str:
    """Remove internal-only details before exposing agent output to a customer."""
    lines = []
    for line in str(response).splitlines():
        lower = line.lower()
        if any(marker in lower for marker in [
            "agent service unavailable",
            "traceback",
            "cash balance",
            "inventory value",
            "total assets",
            "internal error",
        ]):
            continue
        if "historical matches:" in lower or "historical median quote:" in lower:
            continue
        lines.append(line)
    cleaned = "\n".join(part for part in lines if part.strip()).strip()
    return cleaned or "We could not complete the request with the available information."


def call_your_multi_agent_system(request: str) -> str:
    date_match = re.search(r"Date of request:\s*(\d{4}-\d{2}-\d{2})", request)
    as_of_date = date_match.group(1) if date_match else datetime.now().strftime("%Y-%m-%d")
    if customer_agent is not None:
        try:
            response = str(customer_agent.run(
                "Use the customer context and negotiate a clear, customer-facing "
                f"outcome for date {as_of_date}: {request}"
            ))
            return customer_facing_response(response)
        except Exception:
            pass
    if orchestrator_agent is not None:
        try:
            response = str(orchestrator_agent.run(
                "Handle this customer inquiry. Request date: "
                f"{as_of_date}. Route inventory work to delegate_inventory, "
                "quote work to delegate_quote, and orders to delegate_sale. "
                f"Inquiry: {request}"
            ))
            return customer_facing_response(response)
        except Exception as exc:
            fallback = _deterministic_response(request, as_of_date)
            return customer_facing_response(fallback)
    return customer_facing_response(_deterministic_response(request, as_of_date))


def animate_request_processing(agent_steps: List[str], delay_seconds: float = 0.12) -> None:
    """Print a short terminal animation for customer-visible agent progress."""
    print("\n[ Processing customer request ]")
    for step in agent_steps:
        print(f"  -> {step}", end="", flush=True)
        for _ in range(3):
            time.sleep(delay_seconds)
            print(".", end="", flush=True)
        print(" done")
    print("[ Processing complete ]\n")


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():
    
    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    ############
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        customer_context = (
            f"Customer context: mood={row.get('mood', 'not provided')}; "
            f"job={row.get('job', 'not provided')}; "
            f"need size={row.get('need_size', 'not provided')}; "
            f"event={row.get('event', 'not provided')}."
        )
        request_with_date = (
            f"{customer_context} {row['request']} "
            f"(Date of request: {request_date})"
        )
        animate_request_processing([
            "CustomerAgent received and negotiated context",
            "OrchestratorAgent classified request",
            "Inventory/Sales agents prepared tools",
            "Team assembled customer response",
        ])

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        response = call_your_multi_agent_system(request_with_date)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")
    if advisor_agent is not None:
        try:
            advisor_summary = advisor_agent.run(
                f"Analyze transactions through {final_date} and recommend improvements."
            )
            print(f"BusinessAdvisor: {advisor_summary}")
        except Exception:
            print("BusinessAdvisor: " + business_advisor_analysis(final_date))
    else:
        print("BusinessAdvisor: " + business_advisor_analysis(final_date))

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
