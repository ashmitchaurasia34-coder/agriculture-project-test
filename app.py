import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests

from market_price_comparison import (
    compare_mandi_prices,
    get_mandi_prices,
    get_api_crop_name
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Agricultural Crop Selection Agent",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 Agricultural Crop Selection Agent")

st.write(
    "An intelligent system that recommends suitable crops "
    "using soil nutrients, weather conditions and agricultural data."
)

st.divider()


# --------------------------------------------------
# LOAD MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("crop_model.pkl")


try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load crop_model.pkl: {error}")
    st.stop()


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_dataset():
    return pd.read_csv("dataset/Crop_recommendation.csv")


try:
    dataset = load_dataset()
except Exception as error:
    st.error(f"Could not load dataset: {error}")
    st.stop()


FEATURES = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]


# --------------------------------------------------
# CROP INFORMATION
# --------------------------------------------------

crop_information = {
    "rice": "Rice is a cereal crop that generally requires warm temperatures and sufficient water.",
    "maize": "Maize is a cereal crop used for food, animal feed and industrial purposes.",
    "chickpea": "Chickpea is a pulse crop and an important source of protein.",
    "kidneybeans": "Kidney beans are protein-rich legumes that grow in suitable warm conditions.",
    "pigeonpeas": "Pigeon pea is a pulse crop commonly cultivated in tropical and subtropical regions.",
    "mothbeans": "Moth bean is a drought-tolerant pulse crop.",
    "mungbean": "Mung bean is a short-duration pulse crop.",
    "blackgram": "Black gram is a pulse crop commonly used in Indian cuisine.",
    "lentil": "Lentil is a protein-rich pulse crop.",
    "pomegranate": "Pomegranate is a fruit crop that can grow in relatively dry conditions.",
    "banana": "Banana is a tropical fruit crop that requires warm conditions and adequate moisture.",
    "mango": "Mango is a tropical fruit crop that grows well in warm climates.",
    "grapes": "Grapes are fruit crops grown on vines.",
    "watermelon": "Watermelon is a warm-season fruit crop.",
    "muskmelon": "Muskmelon is a warm-season fruit crop.",
    "apple": "Apple is a temperate fruit crop that generally requires cooler conditions.",
    "orange": "Orange is a citrus fruit crop.",
    "papaya": "Papaya is a tropical fruit crop that grows in warm conditions.",
    "coconut": "Coconut is a tropical plantation crop.",
    "cotton": "Cotton is an important commercial fibre crop.",
    "jute": "Jute is a natural fibre crop that generally requires warm and humid conditions.",
    "coffee": "Coffee is a plantation crop commonly grown in suitable tropical highland regions."
}


# --------------------------------------------------
# CROP SUITABILITY GUIDANCE
# --------------------------------------------------

crop_suitability = {
    "rice": {
        "seasons": ["Kharif"],
        "soils": ["Alluvial", "Clayey"],
        "irrigation": ["High", "Moderate"]
    },
    "maize": {
        "seasons": ["Kharif", "Rabi"],
        "soils": ["Alluvial", "Loamy"],
        "irrigation": ["Moderate", "Low"]
    },
    "chickpea": {
        "seasons": ["Rabi"],
        "soils": ["Alluvial", "Loamy", "Black"],
        "irrigation": ["Low", "Moderate"]
    },
    "kidneybeans": {
        "seasons": ["Kharif"],
        "soils": ["Loamy", "Alluvial"],
        "irrigation": ["Moderate"]
    },
    "pigeonpeas": {
        "seasons": ["Kharif"],
        "soils": ["Black", "Alluvial"],
        "irrigation": ["Low", "Moderate"]
    },
    "mothbeans": {
        "seasons": ["Kharif"],
        "soils": ["Sandy", "Loamy"],
        "irrigation": ["Low"]
    },
    "mungbean": {
        "seasons": ["Kharif", "Summer"],
        "soils": ["Alluvial", "Loamy"],
        "irrigation": ["Low", "Moderate"]
    },
    "blackgram": {
        "seasons": ["Kharif"],
        "soils": ["Alluvial", "Loamy"],
        "irrigation": ["Low", "Moderate"]
    },
    "lentil": {
        "seasons": ["Rabi"],
        "soils": ["Alluvial", "Loamy"],
        "irrigation": ["Low", "Moderate"]
    },
    "pomegranate": {
        "seasons": ["Summer", "Kharif", "Rabi"],
        "soils": ["Loamy", "Sandy"],
        "irrigation": ["Low", "Moderate"]
    },
    "banana": {
        "seasons": ["Kharif", "Summer"],
        "soils": ["Alluvial", "Loamy"],
        "irrigation": ["High", "Moderate"]
    },
    "mango": {
        "seasons": ["Summer", "Kharif"],
        "soils": ["Alluvial", "Loamy"],
        "irrigation": ["Low", "Moderate"]
    },
    "grapes": {
        "seasons": ["Rabi", "Summer"],
        "soils": ["Loamy", "Sandy"],
        "irrigation": ["Moderate"]
    },
    "watermelon": {
        "seasons": ["Summer"],
        "soils": ["Sandy", "Loamy"],
        "irrigation": ["Moderate"]
    },
    "muskmelon": {
        "seasons": ["Summer"],
        "soils": ["Sandy", "Loamy"],
        "irrigation": ["Moderate"]
    },
    "apple": {
        "seasons": ["Rabi"],
        "soils": ["Loamy"],
        "irrigation": ["Moderate"]
    },
    "orange": {
        "seasons": ["Kharif", "Rabi"],
        "soils": ["Loamy", "Sandy"],
        "irrigation": ["Moderate"]
    },
    "papaya": {
        "seasons": ["Kharif", "Summer"],
        "soils": ["Loamy", "Alluvial"],
        "irrigation": ["Moderate", "High"]
    },
    "coconut": {
        "seasons": ["Kharif", "Summer"],
        "soils": ["Sandy", "Alluvial"],
        "irrigation": ["High", "Moderate"]
    },
    "cotton": {
        "seasons": ["Kharif"],
        "soils": ["Black", "Alluvial"],
        "irrigation": ["Moderate", "Low"]
    },
    "jute": {
        "seasons": ["Kharif"],
        "soils": ["Alluvial", "Loamy"],
        "irrigation": ["High", "Moderate"]
    },
    "coffee": {
        "seasons": ["Kharif"],
        "soils": ["Loamy"],
        "irrigation": ["High", "Moderate"]
    }
}


def calculate_suitability(crop, season, soil, irrigation):
    rules = crop_suitability.get(crop.lower())

    if not rules:
        return None

    score = 0

    if season in rules["seasons"]:
        score += 40

    if soil in rules["soils"]:
        score += 30

    if irrigation in rules["irrigation"]:
        score += 30

    return score


# --------------------------------------------------
# NPK REFERENCE VALUES
# --------------------------------------------------

@st.cache_data
def get_npk_reference():
    return dataset.groupby("label")[["N", "P", "K"]].median()


def analyze_nutrients(crop, nitrogen, phosphorus, potassium):
    reference = get_npk_reference()

    if crop not in reference.index:
        return None

    crop_values = reference.loc[crop]

    entered_values = {
        "Nitrogen": nitrogen,
        "Phosphorus": phosphorus,
        "Potassium": potassium
    }

    reference_values = {
        "Nitrogen": crop_values["N"],
        "Phosphorus": crop_values["P"],
        "Potassium": crop_values["K"]
    }

    results = []

    for nutrient in entered_values:
        entered = entered_values[nutrient]
        reference_value = reference_values[nutrient]

        if entered < reference_value * 0.8:
            status = "Below dataset reference"
        elif entered > reference_value * 1.2:
            status = "Above dataset reference"
        else:
            status = "Near dataset reference"

        results.append({
            "Nutrient": nutrient,
            "Entered Value": round(entered, 2),
            "Dataset Median": round(reference_value, 2),
            "Comparison": status
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# WEATHER FUNCTIONS
# --------------------------------------------------

def get_coordinates(city):
    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": city,
        "count": 1,
        "language": "en",
        "format": "json"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        if "results" not in data or not data["results"]:
            return None

        return (
            data["results"][0]["latitude"],
            data["results"][0]["longitude"]
        )

    except requests.exceptions.RequestException:
        return None


def get_weather(city):
    coordinates = get_coordinates(city)

    if coordinates is None:
        return None, None

    latitude, longitude = coordinates

    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,precipitation",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "forecast_days": 7,
        "timezone": "auto"
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()
        data = response.json()

        current = data.get("current", {})
        daily = data.get("daily", {})

        weather_data = {
            "Temperature": current.get("temperature_2m"),
            "Humidity": current.get("relative_humidity_2m"),
            "Precipitation": current.get("precipitation")
        }

        forecast = pd.DataFrame({
            "Date": daily.get("time", []),
            "Maximum Temperature": daily.get("temperature_2m_max", []),
            "Minimum Temperature": daily.get("temperature_2m_min", []),
            "Rainfall": daily.get("precipitation_sum", [])
        })

        return weather_data, forecast

    except requests.exceptions.RequestException:
        return None, None


# --------------------------------------------------
# FARMER INPUT SECTION
# --------------------------------------------------

st.header("👨‍🌾 Enter Your Farm Details")

col1, col2 = st.columns(2)

with col1:
    city = st.text_input("City", value="Lucknow")

    state = st.selectbox(
        "State",
        [
            "Uttar Pradesh",
            "Uttarakhand",
            "Madhya Pradesh",
            "Punjab",
            "Haryana",
            "Rajasthan",
            "Maharashtra",
            "Bihar",
            "West Bengal",
            "Karnataka",
            "Tamil Nadu",
            "Other"
        ]
    )

    district = st.text_input(
        "District",
        value="Lucknow"
    )

    season = st.selectbox(
        "Season",
        ["Kharif", "Rabi", "Summer"]
    )

with col2:
    soil = st.selectbox(
        "Soil Type",
        ["Alluvial", "Black", "Loamy", "Sandy", "Clayey"]
    )

    irrigation = st.selectbox(
        "Irrigation Availability",
        ["Low", "Moderate", "High"]
    )

st.subheader("🌿 Soil Nutrient and Weather Values")

col1, col2, col3 = st.columns(3)

with col1:
    nitrogen = st.number_input(
        "Nitrogen (N)",
        min_value=0.0,
        max_value=200.0,
        value=90.0
    )

    phosphorus = st.number_input(
        "Phosphorus (P)",
        min_value=0.0,
        max_value=200.0,
        value=42.0
    )

    potassium = st.number_input(
        "Potassium (K)",
        min_value=0.0,
        max_value=200.0,
        value=43.0
    )

with col2:
    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=60.0,
        value=25.0
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=80.0
    )

with col3:
    ph = st.number_input(
        "Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=500.0,
        value=200.0
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if st.button("🌱 Recommend Suitable Crops", type="primary"):

    input_data = pd.DataFrame(
        [[
            nitrogen,
            phosphorus,
            potassium,
            temperature,
            humidity,
            ph,
            rainfall
        ]],
        columns=FEATURES
    )

    probabilities = model.predict_proba(input_data)[0]

    crop_names = model.classes_

    top_indices = np.argsort(probabilities)[::-1][:3]

    top_crops = [
        (crop_names[index], probabilities[index] * 100)
        for index in top_indices
    ]

    st.session_state["top_crops"] = top_crops
    st.session_state["farm_inputs"] = {
        "nitrogen": nitrogen,
        "phosphorus": phosphorus,
        "potassium": potassium,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall,
        "state": state,
        "district": district
    }

    st.session_state["farm_profile"] = {
        "season": season,
        "soil": soil,
        "irrigation": irrigation,
        "city": city
    }


# --------------------------------------------------
# DISPLAY RECOMMENDATIONS
# --------------------------------------------------

if "top_crops" in st.session_state:

    top_crops = st.session_state["top_crops"]
    farm_inputs = st.session_state["farm_inputs"]
    farm_profile = st.session_state["farm_profile"]

    st.divider()
    st.header("🌾 Recommended Crops")

    for position, (crop, probability) in enumerate(top_crops, start=1):

        st.subheader(f"{position}. {crop.title()}")

        st.progress(
            min(max(int(probability), 0), 100) / 100
        )

        st.write(
            f"Model prediction score: **{probability:.2f}%**"
        )

        st.info(
            crop_information.get(
                crop.lower(),
                "Information is not available."
            )
        )

        suitability_score = calculate_suitability(
            crop.lower(),
            farm_profile["season"],
            farm_profile["soil"],
            farm_profile["irrigation"]
        )

        if suitability_score is not None:
            st.write(
                f"Preliminary season/soil/irrigation suitability: "
                f"**{suitability_score}%**"
            )

        st.write("**NPK comparison:**")

        nutrient_table = analyze_nutrients(
            crop,
            farm_inputs["nitrogen"],
            farm_inputs["phosphorus"],
            farm_inputs["potassium"]
        )

        if nutrient_table is not None:
            st.dataframe(
                nutrient_table,
                hide_index=True,
                use_container_width=True
            )

        st.write("**Available mandi prices:**")

        price_df, search_level, error = get_mandi_prices(
            crop,
            state=farm_inputs["state"],
            district=farm_inputs["district"]
        )

        if error:
            st.warning(error)

        elif not price_df.empty:
            st.caption(
                f"Price search level: {search_level}"
            )

            display_columns = [
                "state",
                "district",
                "market",
                "arrival_date",
                "min_price",
                "max_price",
                "modal_price"
            ]

            st.dataframe(
                price_df[display_columns],
                hide_index=True,
                use_container_width=True
            )

        else:
            st.info(
                "No recent mandi price records were found "
                "for this crop and location."
            )

        st.divider()


# --------------------------------------------------
# WEATHER INFORMATION
# --------------------------------------------------

st.header("🌦️ Local Weather Information")

if st.button("Check Weather and 7-Day Forecast"):

    with st.spinner("Fetching weather information..."):

        weather_data, forecast = get_weather(city)

    if weather_data is None:
        st.warning(
            "Weather information could not be retrieved. "
            "Check the city name or internet connection."
        )

    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Temperature",
                f"{weather_data['Temperature']} °C"
            )

        with col2:
            st.metric(
                "Humidity",
                f"{weather_data['Humidity']}%"
            )

        with col3:
            st.metric(
                "Precipitation",
                f"{weather_data['Precipitation']} mm"
            )

        st.subheader("Seven-Day Weather Forecast")

        st.dataframe(
            forecast,
            hide_index=True,
            use_container_width=True
        )


# --------------------------------------------------
# MARKET PRICE COMPARISON
# --------------------------------------------------

st.divider()

st.header("📊 Market Price Comparison")

st.write(
    "Compare the latest available wholesale prices of a crop "
    "across different agricultural mandis."
)

available_crops = sorted(dataset["label"].unique())

selected_crop = st.selectbox(
    "Select Crop for Market Comparison",
    available_crops,
    key="market_comparison_crop"
)

comparison_state = st.selectbox(
    "Select State for Market Comparison",
    [
        "Uttar Pradesh",
        "Uttarakhand",
        "Madhya Pradesh",
        "Punjab",
        "Haryana",
        "Rajasthan",
        "Maharashtra",
        "Bihar",
        "West Bengal",
        "Karnataka",
        "Tamil Nadu",
        "Other"
    ],
    key="comparison_state"
)

comparison_district = st.text_input(
    "District (optional)",
    value="",
    key="comparison_district"
)

if st.button("🔍 Compare Mandi Prices", type="primary"):

    with st.spinner("Fetching mandi prices..."):

        comparison_df, search_level, error = compare_mandi_prices(
            crop=selected_crop,
            state=comparison_state if comparison_state != "Other" else None,
            district=comparison_district.strip() or None
        )

    if error:
        st.error(error)

    elif comparison_df.empty:

        st.warning(
            f"No mandi price records were found for "
            f"{selected_crop.title()} in the selected location."
        )

        st.info(
            "Try another crop, state or district. "
            "The API only retains recent mandi data."
        )

    else:

        st.success(
            f"Found {len(comparison_df)} mandi price records."
        )

        st.caption(
            f"Search level: {search_level} | "
            f"Commodity searched: {get_api_crop_name(selected_crop)}"
        )

        # Highest modal price
        highest = comparison_df.iloc[0]

        # Lowest modal price
        lowest = comparison_df.iloc[-1]

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Highest Modal Price",
                f"₹{highest['Modal Price (₹/quintal)']:,.0f}/quintal",
                help=f"Mandi: {highest['Mandi']}"
            )

        with col2:
            st.metric(
                "Lowest Modal Price",
                f"₹{lowest['Modal Price (₹/quintal)']:,.0f}/quintal",
                help=f"Mandi: {lowest['Mandi']}"
            )

        st.subheader("Mandi-wise Price Comparison")

        st.dataframe(
            comparison_df,
            hide_index=True,
            use_container_width=True
        )

        # Chart comparing modal prices
        st.subheader("📈 Modal Price Comparison Chart")

        chart_data = comparison_df[
            ["Mandi", "Modal Price (₹/quintal)"]
        ].copy()

        chart_data = chart_data.set_index("Mandi")

        st.bar_chart(
            chart_data,
            use_container_width=True
        )

        st.caption(
            "Modal price is the most frequently reported wholesale "
            "price in the mandi records. Prices are in rupees per quintal."
        )


# --------------------------------------------------
# FARM PROFILE SUMMARY
# --------------------------------------------------

st.divider()

st.header("📋 Farm Profile")

if "farm_profile" in st.session_state:

    profile = st.session_state["farm_profile"]
    values = st.session_state["farm_inputs"]

    profile_data = {
        "Parameter": [
            "City",
            "State",
            "District",
            "Season",
            "Soil Type",
            "Irrigation",
            "Nitrogen",
            "Phosphorus",
            "Potassium",
            "Temperature",
            "Humidity",
            "Soil pH",
            "Rainfall"
        ],

        "Value": [
            profile["city"],
            values["state"],
            values["district"],
            profile["season"],
            profile["soil"],
            profile["irrigation"],
            values["nitrogen"],
            values["phosphorus"],
            values["potassium"],
            values["temperature"],
            values["humidity"],
            values["ph"],
            values["rainfall"]
        ]
    }

    st.dataframe(
        pd.DataFrame(profile_data),
        hide_index=True,
        use_container_width=True
    )

else:
    st.info(
        "Enter your farm details and click Recommend Suitable Crops "
        "to generate your farm profile."
    )


# --------------------------------------------------
# DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    "Disclaimer: Crop recommendations are based on a machine-learning "
    "model trained on the supplied dataset. Model scores are not "
    "guaranteed probabilities of real-world crop success. Suitability "
    "scores and NPK comparisons are preliminary educational guidance, "
    "not professional soil testing or fertilizer recommendations. "
    "Weather information is displayed separately and is not used as "
    "an input to the trained model. Mandi prices are wholesale "
    "reference prices and may differ from the price a farmer receives."
)