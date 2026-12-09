



import streamlit as st
import pickle
import pymysql
import pandas as pd
import base64
import html


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Crop Prediction",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# BACKGROUND IMAGE
# =====================================================

def set_background(image_file):

    with open(image_file, "rb") as file:
        encoded = base64.b64encode(file.read()).decode()

    css = f"""
    <style>

    .stApp {{
        background-image:
            linear-gradient(
                rgba(12, 45, 25, 0.40),
                rgba(12, 45, 25, 0.50)
            ),
            url("data:image/jpeg;base64,{encoded}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}

    .block-container {{
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }}

    #MainMenu, footer, header {{
        visibility: hidden;
    }}

    /* TITLE */

    .main-title {{
        text-align: center;
        color: white;
        font-size: 46px;
        font-weight: 800;
        text-shadow: 2px 3px 8px rgba(0,0,0,0.6);
        margin-bottom: 5px;
    }}

    .subtitle {{
        text-align: center;
        color: white;
        font-size: 17px;
        margin-bottom: 25px;
        text-shadow: 1px 2px 5px rgba(0,0,0,0.6);
    }}

    /* FORM CARD */

    .st-key-prediction_form {{
        background: rgba(255,255,255,0.96);
        padding: 30px 35px;
        border-radius: 20px;
        box-shadow: 0 10px 35px rgba(0,0,0,0.30);
        border: 1px solid rgba(255,255,255,0.7);
    }}

    .section-title {{
        color: #176b35;
        font-size: 24px;
        font-weight: 750;
        margin-bottom: 18px;
    }}

    /* INPUT LABELS */

    .stNumberInput label,
    .stSelectbox label {{
        color: #14532d !important;
        font-size: 15px !important;
        font-weight: 700 !important;
    }}

    /* NUMBER INPUT */

    div[data-testid="stNumberInput"] div[data-baseweb="input"] {{
        background-color: white !important;
        border: 2px solid #b7d8c0 !important;
        border-radius: 10px !important;
    }}

    div[data-testid="stNumberInput"] input {{
        background-color: white !important;
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        font-size: 16px !important;
        font-weight: 600 !important;
    }}

    div[data-testid="stNumberInput"] button {{
        background-color: #f0fdf4 !important;
        color: #166534 !important;
    }}

    /* SELECT BOX */

    div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
        background-color: white !important;
        border: 2px solid #b7d8c0 !important;
        border-radius: 10px !important;
    }}

    div[data-testid="stSelectbox"] div[data-baseweb="select"] span {{
        color: #111827 !important;
        font-size: 16px !important;
        font-weight: 600 !important;
    }}

    /* PREDICT BUTTON */

    div.stButton > button {{
        width: 100%;
        height: 50px;
        background: linear-gradient(90deg, #15803d, #22c55e);
        color: white !important;
        border: none;
        border-radius: 12px;
        font-size: 18px;
        font-weight: 700;
        box-shadow: 0 5px 15px rgba(21,128,61,0.30);
        transition: 0.3s;
    }}

    div.stButton > button:hover {{
        background: linear-gradient(90deg, #166534, #16a34a);
        transform: translateY(-2px);
    }}

    /* RESULT CARD */

    .result-box {{
        background: linear-gradient(135deg, #ecfdf5, #dcfce7);
        border: 2px solid #22c55e;
        border-left: 7px solid #15803d;
        border-radius: 15px;
        padding: 24px;
        margin-top: 20px;
        text-align: center;
        box-shadow: 0 5px 15px rgba(0,0,0,0.15);
    }}

    .result-title {{
        color: #166534;
        font-size: 19px;
        font-weight: 700;
    }}

    .result-crop {{
        color: #14532d;
        font-size: 36px;
        font-weight: 800;
        margin-top: 8px;
        text-transform: capitalize;
    }}

    /* FOOTER */

    .custom-footer {{
        text-align: center;
        color: white;
        margin-top: 25px;
        font-size: 14px;
        text-shadow: 1px 2px 5px rgba(0,0,0,0.7);
    }}

    </style>
    """

    st.markdown(css, unsafe_allow_html=True)


set_background("bg.jpg")


# =====================================================
# LOAD TRAINED MODEL FILES
# =====================================================

model = pickle.load(open("knn2_crop.sav", "rb"))

scaler = pickle.load(open("scaler2_crop.sav", "rb"))

feature_columns = pickle.load(
    open("feature_columns2.sav", "rb")
)

crop_encoder = pickle.load(
    open("label_encoder_crop2.sav", "rb")
)


# =====================================================
# PAGE TITLE
# =====================================================

st.markdown(
    '<div class="main-title">🌱 CROP PREDICTION</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Smart Agriculture | Machine Learning Based Crop Recommendation
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# INPUT FORM
# =====================================================

with st.container(key="prediction_form"):

    st.markdown(
        '<div class="section-title">'
        '🌾 Enter Agricultural Details'
        '</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2, gap="large")

    # LEFT COLUMN

    with col1:

        n_soil = st.number_input(
            "Nitrogen (N)",
            min_value=0.0,
            value=90.0,
            step=1.0
        )

        p_soil = st.number_input(
            "Phosphorus (P)",
            min_value=0.0,
            value=42.0,
            step=1.0
        )

        k_soil = st.number_input(
            "Potassium (K)",
            min_value=0.0,
            value=43.0,
            step=1.0
        )

        temp = st.number_input(
            "Temperature (°C)",
            min_value=0.0,
            value=20.9,
            step=0.1
        )

    # RIGHT COLUMN

    with col2:

        hum = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=82.0,
            step=0.1
        )

        ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=6.5,
            step=0.1
        )

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=202.9,
            step=0.1
        )

        # Get states from training columns

        state_columns = [
            col for col in feature_columns
            if col.startswith("STATE_")
        ]

        states = [
            col.replace("STATE_", "", 1)
            for col in state_columns
        ]

        state = st.selectbox(
            "Select State",
            states
        )

    st.write("")

    predict_button = st.button(
        "🔍 Predict Suitable Crop"
    )


# =====================================================
# PREDICTION
# =====================================================

if predict_button:

    # CREATE INPUT DATAFRAME

    input_data = pd.DataFrame({
        "N_SOIL": [n_soil],
        "P_SOIL": [p_soil],
        "K_SOIL": [k_soil],
        "TEMPERATURE": [temp],
        "HUMIDITY": [hum],
        "ph": [ph],
        "RAINFALL": [rainfall],
        "STATE": [state]
    })


    # ENCODE STATE

    input_data = pd.get_dummies(
        input_data,
        columns=["STATE"],
        drop_first=False,
        dtype=int
    )


    # MATCH TRAINING COLUMNS

    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )


    # CHECK FEATURE MATCHING

    if hasattr(scaler, "feature_names_in_"):

        if list(input_data.columns) != list(
            scaler.feature_names_in_
        ):

            st.error(
                "Feature columns do not match the trained scaler."
            )

            st.stop()


    # SCALE INPUT

    input_scaled = scaler.transform(input_data)


    # PREDICT CROP

    prediction = model.predict(input_scaled)


    # CONVERT ENCODED LABEL TO CROP NAME

    result = crop_encoder.inverse_transform(prediction)[0]


    # =================================================
    # DISPLAY PREDICTION RESULT
    # =================================================

    crop_name = html.escape(str(result))

    st.markdown(
        f"""
<div class="result-box">
    <div class="result-title">
        🌿 Recommended Crop
    </div>
    <div class="result-crop">
        {crop_name}
    </div>
</div>
""",
        unsafe_allow_html=True
    )


    # =================================================
    # SAVE PREDICTION TO MYSQL
    # =================================================

    try:

        conn = pymysql.connect(
            host="localhost",
            user="root",
            password="1234",
            database="crop"
        )

        cursor = conn.cursor()

        query = """
        INSERT INTO pred_history
        (
            n_soil,
            p_soil,
            k_soil,
            temp,
            hum,
            ph,
            rainfall,
            state,
            result
        )
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """

        values = (
            n_soil,
            p_soil,
            k_soil,
            temp,
            hum,
            ph,
            rainfall,
            state,
            str(result)
        )

        cursor.execute(query, values)

        conn.commit()

        cursor.close()
        conn.close()

        st.success(
            "✅ Prediction saved successfully!"
        )

    except pymysql.MySQLError as e:

        st.error(f"Database error: {e}")


# =====================================================
# FOOTER
# =====================================================

st.markdown(
    """
    <div class="custom-footer">
        🌱 Smart Agriculture | Powered by Machine Learning
    </div>
    """,
    unsafe_allow_html=True
)


