
from pathlib import Path
from io import StringIO
import re

import pandas as pd
import requests
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="ProductGap AI | Retro Research",
    page_icon="▣",
    layout="wide",
)


# =========================================================
# RETRO BLACK AND WHITE WEBSITE DESIGN
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=VT323&display=swap');

/* Main website */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #050505 !important;
    color: #f5f5f5 !important;
    font-family: 'IBM Plex Mono', 'Courier New', monospace !important;
}

/* Header */
[data-testid="stHeader"] {
    background: #050505 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #101010 !important;
    border-right: 1px solid #555555 !important;
}

[data-testid="stSidebar"] * {
    color: #f5f5f5 !important;
}

/* Retro headings */
h1, h2, h3 {
    font-family: 'VT323', 'Courier New', monospace !important;
    color: #ffffff !important;
    letter-spacing: 2px;
}

h1 {
    font-size: 4rem !important;
    border-bottom: 2px solid #ffffff;
    padding-bottom: 12px;
}

h2 {
    font-size: 2.5rem !important;
}

h3 {
    font-size: 2rem !important;
}

/* General text */
p, label {
    color: #f0f0f0 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #111111 !important;
    border: 1px solid #777777 !important;
    padding: 18px !important;
    border-radius: 0px !important;
}

[data-testid="stMetricLabel"] {
    color: #aaaaaa !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-family: 'VT323', monospace !important;
    font-size: 2.5rem !important;
}

/* Buttons */
.stButton > button {
    background-color: #ffffff !important;
    color: #000000 !important;
    border: 2px solid #ffffff !important;
    border-radius: 0px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 700 !important;
    padding: 12px !important;
    transition: 0.2s;
}

.stButton > button:hover {
    background-color: #000000 !important;
    color: #ffffff !important;
    border: 2px solid #ffffff !important;
}

/* Selectbox: selected value */
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stSelectbox"] input {
    background-color: #ffffff !important;
    color: #000000 !important;
}

/* Selectbox: popup menu */
[data-testid="stSelectboxVirtualDropdown"],
[data-testid="stSelectboxVirtualDropdown"] *,
[role="listbox"],
[role="listbox"] *,
[role="option"],
[data-baseweb="popover"],
[data-baseweb="popover"] *,
[data-baseweb="menu"],
[data-baseweb="menu"] * {
    background-color: #ffffff !important;
    color: #000000 !important;
}

/* Dropdown hover and selected options */
[role="option"]:hover {
    background-color: #dddddd !important;
    color: #000000 !important;
}

[aria-selected="true"] {
    background-color: #eeeeee !important;
    color: #000000 !important;
}

/* Text inputs */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #000000 !important;
    border: 1px solid #777777 !important;
    border-radius: 0px !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

/* Input placeholder */
input::placeholder,
textarea::placeholder {
    color: #555555 !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    color: #ffffff !important;
    background-color: #111111 !important;
    font-family: 'IBM Plex Mono', monospace !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #000000 !important;
    background-color: #ffffff !important;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #777777 !important;
}

/* Dividers */
hr {
    border-color: #555555 !important;
}

/* Retro cards */
.retro-card {
    background-color: #101010;
    border: 1px solid #777777;
    padding: 20px;
    margin-bottom: 15px;
}

.retro-label {
    color: #aaaaaa;
    font-size: 0.8rem;
    letter-spacing: 2px;
}

.retro-value {
    color: #ffffff;
    font-family: 'VT323', monospace;
    font-size: 2rem;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATASET SETTINGS
# =========================================================

EXPECTED_COLUMNS = [
    "product_name",
    "product_type",
    "rating",
    "review_text",
    "issue_category",
]

DATA_PATH = Path(__file__).resolve().parent / "data.csv"


# =========================================================
# LOAD AND VALIDATE DATA
# =========================================================

@st.cache_data
def load_data(csv_text):
    """Load the CSV and validate its columns and values."""

    df = pd.read_csv(StringIO(csv_text))

    missing_columns = [
        column for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    df = df[EXPECTED_COLUMNS].copy()

    if df.empty:
        raise ValueError("The CSV contains no reviews.")

    required_columns = [
        "product_name",
        "product_type",
        "review_text",
        "issue_category",
    ]

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Some required fields contain missing values."
        )

    for column in required_columns:
        df[column] = df[column].astype(str).str.strip()

        if (df[column] == "").any():
            raise ValueError(
                f"The column '{column}' contains empty values."
            )

    df["rating"] = pd.to_numeric(
        df["rating"],
        errors="coerce",
    )

    if df["rating"].isnull().any():
        raise ValueError("Ratings must be numeric.")

    if not df["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    return df


# =========================================================
# TRAIN AND EVALUATE THE MODEL
# =========================================================

@st.cache_resource
def train_model(csv_text):
    """Train the model and evaluate it on held-out reviews."""

    df = pd.read_csv(StringIO(csv_text))

    X = df["review_text"].astype(str)
    y = df["issue_category"].astype(str)

    # Split before fitting text preprocessing.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    evaluation_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])

    evaluation_model.fit(X_train, y_train)

    test_predictions = evaluation_model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        test_predictions,
    )

    macro_f1 = f1_score(
        y_test,
        test_predictions,
        average="macro",
        zero_division=0,
    )

    # Final model uses all available classroom records.
    final_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])

    final_model.fit(X, y)

    return (
        final_model,
        accuracy,
        macro_f1,
        len(X_train),
        len(X_test),
    )


# =========================================================
# PRODUCT IMAGE SEARCH
# =========================================================

@st.cache_data(ttl=3600)
def find_product_image(product_name, product_type):
    """
    Search Wikimedia Commons using complete product phrases.

    Only accept images whose titles contain all meaningful
    words from the searched phrase. If no suitable image is
    found, return None rather than showing an unrelated image.
    """

    def clean_words(text):
        words = re.findall(
            r"[a-zA-Z0-9]+",
            text.lower(),
        )

        ignored_words = {
            "a", "an", "the", "for", "with", "and"
        }

        return [
            word for word in words
            if word not in ignored_words
        ]

    # Search the complete product name first.
    # Then search the complete product type.
    search_phrases = [
        product_name.strip(),
        product_type.strip(),
    ]

    for phrase in search_phrases:
        required_words = clean_words(phrase)

        if not required_words:
            continue

        try:
            response = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": f'"{phrase}"',
                    "gsrnamespace": 6,
                    "gsrlimit": 20,
                    "gsrsort": "relevance",
                    "prop": "imageinfo",
                    "iiprop": "url",
                    "iiurlwidth": 800,
                    "format": "json",
                },
                headers={
                    "User-Agent": (
                        "ProductGapAI-ClassroomProject/1.0"
                    )
                },
                timeout=15,
            )

            response.raise_for_status()

            results = response.json()

            pages = results.get(
                "query", {}
            ).get("pages", {})

            for page in pages.values():
                image_title = page.get("title", "")

                title_words = set(
                    clean_words(image_title)
                )

                # Require all meaningful words to match.
                if not all(
                    word in title_words
                    for word in required_words
                ):
                    continue

                image_info = page.get("imageinfo", [])

                if image_info:
                    image_url = image_info[0].get(
                        "thumburl"
                    )

                    if image_url:
                        return {
                            "url": image_url,
                            "title": image_title,
                            "source": "Wikimedia Commons",
                        }

        except requests.RequestException:
            continue

    return None


# =========================================================
# IMPROVEMENT SUGGESTIONS
# =========================================================

SUGGESTIONS = {
    "Durability": [
        "Test the product through repeated everyday use.",
        "Inspect weak materials, joints, and connection points.",
        "Consider stronger materials or improved construction.",
    ],
    "Usability": [
        "Simplify the steps needed to use the product.",
        "Make controls and instructions easier to understand.",
        "Test the design with users before releasing it.",
    ],
    "Performance": [
        "Measure the product against its intended performance.",
        "Identify components that limit performance.",
        "Test improvements under realistic conditions.",
    ],
    "Comfort": [
        "Review the shape, materials, and fit.",
        "Test the product during normal use.",
        "Consider adjustments that reduce discomfort.",
    ],
    "Value": [
        "Compare the price with similar alternatives.",
        "Consider adding useful features.",
        "Explain the product's benefits more clearly.",
    ],
}


# =========================================================
# LOAD APP DATA
# =========================================================

if not DATA_PATH.exists():
    st.error(
        "DATA FILE NOT FOUND. Place data.csv beside app.py."
    )
    st.stop()

try:
    csv_text = DATA_PATH.read_text(encoding="utf-8")

    data = load_data(csv_text)

    (
        model,
        accuracy,
        macro_f1,
        train_count,
        test_count,
    ) = train_model(csv_text)

except Exception as error:
    st.error(f"DATA OR MODEL ERROR: {error}")
    st.stop()


# =========================================================
# WEBSITE HEADER
# =========================================================

st.markdown(
    """
    <div class="retro-label">
    PRODUCT INTELLIGENCE SYSTEM // VERSION 2.1
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("PRODUCTGAP AI")

st.markdown(
    """
    **CUSTOMER FEEDBACK → PRODUCT IMPROVEMENT**

    A research dashboard for entrepreneurs.
    """
)

st.divider()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## SYSTEM STATUS")

    st.markdown("`DATASET: CONNECTED`")
    st.markdown("`MODEL: TRAINED`")
    st.markdown("`MODE: CLASSROOM DEMO`")

    st.divider()

    st.markdown("## DATA OVERVIEW")

    st.metric("Review Records", len(data))

    st.metric(
        "Products",
        data["product_name"].nunique(),
    )

    st.metric(
        "Issue Categories",
        data["issue_category"].nunique(),
    )

    st.divider()

    st.markdown("## MODEL TEST")

    st.metric(
        "Test Accuracy",
        f"{accuracy:.1%}",
    )

    st.metric(
        "Macro F1",
        f"{macro_f1:.2f}",
    )

    st.caption(
        f"Training: {train_count} reviews | "
        f"Testing: {test_count} reviews"
    )

    st.caption(
        "Evaluation is based on a held-out split of "
        "synthetic classroom data."
    )


# =========================================================
# MAIN TABS
# =========================================================

tab_research, tab_classifier, tab_info = st.tabs([
    "PRODUCT RESEARCH",
    "REVIEW CLASSIFIER",
    "SYSTEM INFO",
])


# =========================================================
# PRODUCT RESEARCH TAB
# =========================================================

with tab_research:
    st.markdown("## PRODUCT RESEARCH TERMINAL")

    st.write(
        "Select a product to inspect its saved reviews "
        "and identify possible improvements."
    )

    products = sorted(
        data["product_name"].unique()
    )

    selected_product = st.selectbox(
        "SELECT PRODUCT",
        products,
    )

    search_button = st.button(
        "▶ RUN PRODUCT ANALYSIS",
        type="primary",
        use_container_width=True,
    )

    if search_button:
        matching = data[
            data["product_name"].str.lower()
            == selected_product.lower()
        ].copy()

        product_type = matching[
            "product_type"
        ].iloc[0]

        left, right = st.columns(
            [1.5, 1],
            gap="large",
        )

        # ---------------------------------------------
        # LEFT SIDE: REVIEW ANALYSIS
        # ---------------------------------------------

        with left:
            st.markdown("### REVIEW ANALYSIS")

            st.markdown(
                """
                <div class="retro-card">
                    <div class="retro-label">PRODUCT NAME</div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="retro-value">{selected_product}</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True,
            )

            st.metric(
                "Reviews Found",
                len(matching),
            )

            matching["predicted_issue"] = model.predict(
                matching["review_text"]
            )

            st.markdown("### COMPLAINT FREQUENCY")

            issue_counts = (
                matching["predicted_issue"]
                .value_counts()
                .reset_index()
            )

            issue_counts.columns = [
                "Issue Category",
                "Review Count",
            ]

            st.dataframe(
                issue_counts,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("### CUSTOMER REVIEWS")

            review_table = matching[
                [
                    "rating",
                    "review_text",
                    "predicted_issue",
                ]
            ].rename(columns={
                "rating": "Rating",
                "review_text": "Review",
                "predicted_issue": "AI Category",
            })

            st.dataframe(
                review_table,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("### IMPROVEMENT PROTOCOL")

            categories = matching[
                "predicted_issue"
            ].unique()

            for category in categories:
                with st.expander(
                    f"[ {category.upper()} ]",
                    expanded=True,
                ):
                    for suggestion in SUGGESTIONS.get(
                        category,
                        [
                            "Collect more feedback "
                            "about this issue."
                        ],
                    ):
                        st.write(f"▸ {suggestion}")

        # ---------------------------------------------
        # RIGHT SIDE: PRODUCT IMAGE
        # ---------------------------------------------

        with right:
            st.markdown("### PRODUCT VISUAL")

            image_result = find_product_image(
                selected_product,
                product_type,
            )

            if image_result:
                st.image(
                    image_result["url"],
                    caption=(
                        f"{image_result['title']} | "
                        f"Source: {image_result['source']}"
                    ),
                    use_container_width=True,
                )

                st.caption(
                    "Image title matched the product search "
                    "phrase. It may not be the exact brand "
                    "or model."
                )

            else:
                st.warning(
                    "NO MATCHING IMAGE FOUND. "
                    "The app avoided displaying an unrelated image."
                )

            st.markdown(
                """
                <div class="retro-card">
                    <div class="retro-label">RESEARCH STATUS</div>
                    <div class="retro-value">ANALYSIS COMPLETE</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================================================
# REVIEW CLASSIFIER TAB
# =========================================================

with tab_classifier:
    st.markdown("## REVIEW CLASSIFICATION TERMINAL")

    st.write(
        "Enter a customer review to predict its main issue."
    )

    review_text = st.text_area(
        "INPUT REVIEW",
        placeholder=(
            "Example: The lid leaks when I carry "
            "the bottle in my backpack."
        ),
        height=160,
    )

    classify_button = st.button(
        "▶ CLASSIFY REVIEW",
        type="primary",
        use_container_width=True,
    )

    if classify_button:
        cleaned_review = review_text.strip()

        if not cleaned_review:
            st.warning("PLEASE ENTER A REVIEW.")

        else:
            prediction = model.predict(
                [cleaned_review]
            )[0]

            st.markdown("### PREDICTED ISSUE")

            st.markdown(
                f"""
                <div class="retro-card">
                    <div class="retro-label">AI CLASSIFICATION</div>
                    <div class="retro-value">{prediction.upper()}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("### IMPROVEMENT SUGGESTIONS")

            for suggestion in SUGGESTIONS.get(
                prediction,
                [
                    "Collect additional customer "
                    "feedback about this issue."
                ],
            ):
                st.write(f"▸ {suggestion}")

            st.caption(
                "This is a model prediction, not a "
                "verified product diagnosis."
            )


# =========================================================
# SYSTEM INFORMATION TAB
# =========================================================

with tab_info:
    st.markdown("## SYSTEM DOCUMENTATION")

    st.markdown("### HOW IT WORKS")

    st.write(
        "1. ProductGap AI loads the saved CSV."
    )

    st.write(
        "2. TF-IDF converts review text into numerical features."
    )

    st.write(
        "3. Logistic Regression predicts an issue category."
    )

    st.write(
        "4. Product reviews are grouped by predicted issue."
    )

    st.write(
        "5. A rule-based guide provides improvement ideas."
    )

    st.write(
        "6. Wikimedia Commons is searched for a product image."
    )

    st.divider()

    st.markdown("### LIMITATIONS")

    st.write(
        "- The review dataset is synthetic."
    )

    st.write(
        "- The app does not currently retrieve Amazon "
        "or TikTok Shop reviews."
    )

    st.write(
        "- Images may show similar products rather "
        "than exact brands or models."
    )

    st.write(
        "- The model can only predict categories "
        "included in its dataset."
    )

    st.write(
        "- Recommendations are not guaranteed fixes."
    )

    st.write(
        "- No product can be guaranteed to have zero issues."
    )

    st.info(
        "Synthetic classroom practice data does not prove "
        "real customer demand or real-world performance."
    )

    st.markdown("### PRIVACY")

    st.write(
        "Review text entered into the classifier is processed "
        "by this app and is not saved by the code. Product "
        "image searches send the product name or type to "
        "Wikimedia Commons."
    )

