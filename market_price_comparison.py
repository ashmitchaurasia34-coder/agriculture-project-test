import requests
import pandas as pd

API_URL = "https://api.dharun.dev/v1/mandi"

# Names used by the mandi API may differ from the ML dataset labels.
CROP_NAME_MAPPING = {
    "rice": "Paddy(Dhan)(Common)",
    "maize": "Maize",
    "chickpea": "Gram",
    "kidneybeans": "Beans",
    "pigeonpeas": "Arhar(Tur)",
    "mothbeans": "Moth",
    "mungbean": "Moong(Green Gram)",
    "blackgram": "Black Gram",
    "lentil": "Lentil",
    "pomegranate": "Pomegranate",
    "banana": "Banana",
    "mango": "Mango",
    "grapes": "Grapes",
    "watermelon": "Water Melon",
    "muskmelon": "Musk Melon",
    "apple": "Apple",
    "orange": "Orange",
    "papaya": "Papaya",
    "coconut": "Coconut",
    "cotton": "Cotton",
    "jute": "Jute",
    "coffee": "Coffee"
}


def get_api_crop_name(crop):
    """Convert ML crop label into the mandi API commodity name."""
    crop = str(crop).strip().lower()
    return CROP_NAME_MAPPING.get(crop, crop.title())


def get_mandi_prices(crop, state=None, district=None, limit=100):
    """
    Fetch mandi prices for a crop.

    First tries the selected district.
    If no records are found, tries the whole state.

    Returns:
        DataFrame containing mandi price records.
        Search-level description.
        Error message, if any.
    """

    commodity = get_api_crop_name(crop)

    params = {
        "commodity": commodity,
        "limit": limit
    }

    if state:
        params["state"] = state

    if district:
        params["district"] = district

    try:
        response = requests.get(
            API_URL,
            params=params,
            timeout=20
        )

        response.raise_for_status()
        result = response.json()

        records = result.get("data", [])

        search_level = "District"

        # If district has no data, retry using the state.
        if not records and district:
            params.pop("district", None)

            response = requests.get(
                API_URL,
                params=params,
                timeout=20
            )

            response.raise_for_status()
            result = response.json()

            records = result.get("data", [])
            search_level = "State"

        if not records:
            return pd.DataFrame(), search_level, None

        df = pd.DataFrame(records)

        required_columns = [
            "state",
            "district",
            "market",
            "commodity",
            "variety",
            "arrival_date",
            "min_price",
            "max_price",
            "modal_price"
        ]

        for column in required_columns:
            if column not in df.columns:
                df[column] = None

        # Convert prices into numeric values.
        price_columns = [
            "min_price",
            "max_price",
            "modal_price"
        ]

        for column in price_columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        df = df.dropna(subset=["modal_price"])

        # Remove zero or negative modal prices.
        df = df[df["modal_price"] > 0]

        # Remove duplicate records.
        df = df.drop_duplicates(
            subset=[
                "state",
                "district",
                "market",
                "commodity",
                "arrival_date"
            ]
        )

        return df, search_level, None

    except requests.exceptions.Timeout:
        return pd.DataFrame(), "None", "The mandi API request timed out."

    except requests.exceptions.RequestException as error:
        return pd.DataFrame(), "None", f"API connection error: {error}"

    except (ValueError, TypeError, AttributeError) as error:
        return pd.DataFrame(), "None", f"Could not process API response: {error}"


def compare_mandi_prices(crop, state=None, district=None):
    """
    Compare prices across available mandis.

    Results are sorted by modal price, highest first.
    """

    df, search_level, error = get_mandi_prices(
        crop=crop,
        state=state,
        district=district
    )

    if error:
        return pd.DataFrame(), search_level, error

    if df.empty:
        return df, search_level, None

    comparison = df[
        [
            "state",
            "district",
            "market",
            "commodity",
            "arrival_date",
            "min_price",
            "max_price",
            "modal_price"
        ]
    ].copy()

    comparison = comparison.sort_values(
        by="modal_price",
        ascending=False
    )

    comparison = comparison.rename(
        columns={
            "state": "State",
            "district": "District",
            "market": "Mandi",
            "commodity": "Crop",
            "arrival_date": "Arrival Date",
            "min_price": "Minimum Price (₹/quintal)",
            "max_price": "Maximum Price (₹/quintal)",
            "modal_price": "Modal Price (₹/quintal)"
        }
    )

    return comparison, search_level, None