from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


DATA_PATH = Path("Student Depression Dataset.csv")
TARGET = "Depression"

MODEL_LABELS = {
    "Hồi quy Logistic": "Logistic Regression",
    "Cây quyết định": "Decision Tree",
    "Rừng ngẫu nhiên": "Random Forest",
}

GENDER_LABELS = {
    "Nam": "Male",
    "Nữ": "Female",
}

PROFESSION_LABELS = {
    "Sinh viên": "Student",
    "Giáo viên": "Teacher",
    "Bác sĩ": "Doctor",
    "Kỹ sư xây dựng": "Civil Engineer",
    "Người viết nội dung": "Content Writer",
    "Kiến trúc sư": "Architect",
    "Đầu bếp": "Chef",
    "Nhân viên tiếp thị số": "Digital Marketer",
    "Tư vấn giáo dục": "Educational Consultant",
    "Doanh nhân": "Entrepreneur",
    "Luật sư": "Lawyer",
    "Quản lý": "Manager",
    "Dược sĩ": "Pharmacist",
    "Nhà thiết kế UX/UI": "UX/UI Designer",
}

SLEEP_LABELS = {
    "Dưới 5 giờ": "Less than 5 hours",
    "5-6 giờ": "5-6 hours",
    "7-8 giờ": "7-8 hours",
    "Trên 8 giờ": "More than 8 hours",
    "Khác": "Others",
}

DIET_LABELS = {
    "Lành mạnh": "Healthy",
    "Trung bình": "Moderate",
    "Không lành mạnh": "Unhealthy",
    "Khác": "Others",
}

DEGREE_LABELS = {
    "Lớp 12": "Class 12",
    "Cử nhân Kiến trúc": "B.Arch",
    "Cử nhân Thương mại": "B.Com",
    "Cử nhân Giáo dục": "B.Ed",
    "Cử nhân Dược": "B.Pharm",
    "Cử nhân Công nghệ": "B.Tech",
    "Cử nhân Nghệ thuật": "BA",
    "Cử nhân Quản trị kinh doanh": "BBA",
    "Cử nhân Ứng dụng máy tính": "BCA",
    "Cử nhân Kỹ thuật": "BE",
    "Cử nhân Quản trị khách sạn": "BHM",
    "Cử nhân Khoa học": "BSc",
    "Cử nhân Luật": "LLB",
    "Thạc sĩ Luật": "LLM",
    "Thạc sĩ Thương mại": "M.Com",
    "Thạc sĩ Giáo dục": "M.Ed",
    "Thạc sĩ Dược": "M.Pharm",
    "Thạc sĩ Công nghệ": "M.Tech",
    "Thạc sĩ Nghệ thuật": "MA",
    "Thạc sĩ Quản trị kinh doanh": "MBA",
    "Bác sĩ y khoa": "MBBS",
    "Thạc sĩ Ứng dụng máy tính": "MCA",
    "Tiến sĩ y khoa": "MD",
    "Thạc sĩ Kỹ thuật": "ME",
    "Thạc sĩ Quản trị khách sạn": "MHM",
    "Thạc sĩ Khoa học": "MSc",
    "Tiến sĩ": "PhD",
    "Khác": "Others",
}

YES_NO_LABELS = {
    "Không": "No",
    "Có": "Yes",
}

CITY_OPTIONS = [
    "Agra",
    "Ahmedabad",
    "Bangalore",
    "Bhopal",
    "Chennai",
    "Delhi",
    "Faridabad",
    "Ghaziabad",
    "Hyderabad",
    "Indore",
    "Jaipur",
    "Kalyan",
    "Kanpur",
    "Kolkata",
    "Lucknow",
    "Ludhiana",
    "Meerut",
    "Mumbai",
    "Nagpur",
    "Nashik",
    "Patna",
    "Pune",
    "Rajkot",
    "Srinagar",
    "Surat",
    "Thane",
    "Vadodara",
    "Varanasi",
    "Vasai-Virar",
    "Visakhapatnam",
]


st.set_page_config(
    page_title="Dự đoán nguy cơ trầm cảm",
    layout="wide",
)


def apply_light_background() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
        }

        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {
            background: #ffffff !important;
            color: #111827 !important;
        }

        [data-testid="block-container"] {
            max-width: 1180px;
            padding-top: 2.5rem;
            padding-bottom: 3rem;
            background: #ffffff !important;
        }

        h1, h2, h3, h4, h5, h6, p, label, span, div {
            color: #111827;
        }

        [data-testid="stForm"],
        [data-testid="stExpander"] {
            background: #ffffff !important;
            border: 1px solid #d8dee8 !important;
            border-radius: 8px !important;
            box-shadow: none !important;
        }

        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary {
            background: #ffffff !important;
            color: #111827 !important;
        }

        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stNumberInput"] div[data-baseweb="input"],
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input {
            background-color: #f1f4f8 !important;
            border: 1px solid #edf1f6 !important;
            color: #111827 !important;
            border-radius: 8px !important;
        }

        [data-testid="stSelectbox"] svg,
        [data-testid="stNumberInput"] button svg {
            color: #111827 !important;
            fill: #111827 !important;
        }

        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="menu"],
        ul[role="listbox"],
        div[role="listbox"] {
            background: #ffffff !important;
            color: #111827 !important;
            border: 1px solid #d8dee8 !important;
            border-radius: 10px !important;
            box-shadow: 0 14px 30px rgba(17, 24, 39, 0.14) !important;
        }

        div[data-baseweb="popover"] *,
        div[data-baseweb="menu"] *,
        ul[role="listbox"] *,
        div[role="listbox"] * {
            color: #111827 !important;
        }

        div[data-baseweb="popover"] li,
        div[data-baseweb="popover"] div[role="option"],
        div[data-baseweb="menu"] li,
        ul[role="listbox"] li,
        div[role="listbox"] div[role="option"] {
            background: #ffffff !important;
            color: #111827 !important;
            min-height: 42px !important;
        }

        div[data-baseweb="popover"] li:hover,
        div[data-baseweb="popover"] div[role="option"]:hover,
        div[data-baseweb="menu"] li:hover,
        ul[role="listbox"] li:hover,
        div[role="listbox"] div[role="option"]:hover {
            background: #f8fafc !important;
            color: #111827 !important;
        }

        div[data-baseweb="popover"] li[aria-selected="true"],
        div[data-baseweb="popover"] div[role="option"][aria-selected="true"],
        div[data-baseweb="menu"] li[aria-selected="true"],
        ul[role="listbox"] li[aria-selected="true"],
        div[role="listbox"] div[role="option"][aria-selected="true"] {
            background: #fff1f1 !important;
            color: #b4232b !important;
            font-weight: 700 !important;
        }

        [data-testid="stNumberInput"] button,
        [data-testid="stNumberInput"] button:hover,
        [data-testid="stNumberInput"] button:focus,
        [data-testid="stNumberInput"] button:active {
            background: #eef2f7 !important;
            border: 1px solid #edf1f6 !important;
            color: #111827 !important;
            box-shadow: none !important;
            outline: none !important;
        }

        [data-testid="stNumberInput"] button:first-of-type {
            border-left: 1px solid #d8dee8 !important;
        }

        [data-testid="stNumberInput"] button:last-of-type {
            border-top-right-radius: 8px !important;
            border-bottom-right-radius: 8px !important;
        }

        [data-testid="stSlider"] [role="slider"] {
            background-color: #ff4b4b !important;
            border-color: #ff4b4b !important;
        }

        [data-testid="stSlider"] div[data-testid="stTickBar"] {
            color: #ff4b4b !important;
        }

        [data-testid="stRadio"] {
            margin-top: 0.25rem;
            margin-bottom: 1.25rem;
        }

        [data-testid="stRadio"] > label {
            font-weight: 600 !important;
            color: #111827 !important;
            margin-bottom: 0.4rem !important;
        }

        [data-testid="stRadio"] div[role="radiogroup"] {
            display: grid !important;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
        }

        [data-testid="stRadio"] div[role="radiogroup"] label {
            min-height: 48px;
            padding: 0.75rem 1rem !important;
            background: #f8fafc !important;
            border: 1px solid #d8dee8 !important;
            border-radius: 10px !important;
            box-shadow: none !important;
        }

        [data-testid="stRadio"] div[role="radiogroup"] label:hover {
            border-color: #ff4b4b !important;
            background: #fffafa !important;
        }

        [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {
            background: #fff1f1 !important;
            border-color: #ff4b4b !important;
            box-shadow: 0 0 0 1px rgba(255, 75, 75, 0.18) !important;
        }

        [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {
            color: #b4232b !important;
            font-weight: 700 !important;
        }

        @media (max-width: 760px) {
            [data-testid="stRadio"] div[role="radiogroup"] {
                grid-template-columns: 1fr;
            }
        }

        .stButton > button,
        [data-testid="stFormSubmitButton"] button {
            background: #f8fafc !important;
            color: #111827 !important;
            border: 1px solid #d8dee8 !important;
            border-radius: 8px !important;
            box-shadow: none !important;
        }

        .stButton > button:hover,
        .stButton > button:focus,
        .stButton > button:active,
        [data-testid="stFormSubmitButton"] button:hover,
        [data-testid="stFormSubmitButton"] button:focus,
        [data-testid="stFormSubmitButton"] button:active {
            background: #ffffff !important;
            border-color: #ff4b4b !important;
            color: #ff4b4b !important;
            box-shadow: none !important;
            outline: none !important;
        }

        [data-testid="stDataFrame"],
        [data-testid="stTable"] {
            background: #ffffff !important;
            color: #111827 !important;
        }

        .evaluation-summary {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin: 0.25rem 0 1rem 0;
            padding: 0.95rem 1rem;
            background: #fff7f7;
            border: 1px solid #ffd4d6;
            border-left: 4px solid #ff4b4b;
            border-radius: 10px;
        }

        .evaluation-summary strong {
            color: #b4232b;
        }

        .evaluation-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 0.25rem;
        }

        .evaluation-card {
            background: #ffffff;
            border: 1px solid #d8dee8;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 8px 22px rgba(17, 24, 39, 0.06);
        }

        .evaluation-card.best {
            border-color: #ff4b4b;
            background: #fffafa;
        }

        .evaluation-card-title {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.85rem;
            font-weight: 800;
            font-size: 1rem;
        }

        .evaluation-badge {
            flex: 0 0 auto;
            padding: 0.2rem 0.5rem;
            border-radius: 999px;
            background: #ffe3e4;
            color: #b4232b !important;
            font-size: 0.75rem;
            font-weight: 700;
        }

        .evaluation-metrics {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem;
        }

        .evaluation-metric {
            padding: 0.65rem;
            border-radius: 8px;
            background: #f8fafc;
            border: 1px solid #edf1f6;
        }

        .evaluation-metric span {
            display: block;
            color: #667085 !important;
            font-size: 0.78rem;
            margin-bottom: 0.25rem;
        }

        .evaluation-metric strong {
            color: #111827 !important;
            font-size: 1rem;
        }

        .input-summary {
            margin-top: 0.75rem;
        }

        .input-summary-title {
            margin: 0 0 0.85rem 0;
            font-weight: 800;
            font-size: 1.15rem;
            color: #111827;
        }

        .input-summary-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
        }

        .input-summary-item {
            min-height: 72px;
            padding: 0.75rem 0.85rem;
            background: #ffffff;
            border: 1px solid #d8dee8;
            border-radius: 10px;
            box-shadow: 0 6px 18px rgba(17, 24, 39, 0.045);
        }

        .input-summary-item span {
            display: block;
            margin-bottom: 0.3rem;
            color: #667085 !important;
            font-size: 0.78rem;
            line-height: 1.25;
        }

        .input-summary-item strong {
            display: block;
            color: #111827 !important;
            font-size: 0.98rem;
            line-height: 1.35;
            word-break: break-word;
        }

        @media (max-width: 1100px) {
            .input-summary-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 640px) {
            .input-summary-grid {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 900px) {
            .evaluation-grid {
                grid-template-columns: 1fr;
            }

            .evaluation-summary {
                align-items: flex-start;
                flex-direction: column;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()

    text_cols = df.select_dtypes(include=["object", "string", "category"]).columns
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace(
            {"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA}
        )

    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.drop(TARGET)
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    df[text_cols] = df[text_cols].fillna("Không rõ")

    return df


@st.cache_data
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error(f"Không tìm thấy file dữ liệu: {DATA_PATH}")
        st.stop()

    df = pd.read_csv(DATA_PATH)
    return clean_data(df)


@st.cache_resource
def train_models(df: pd.DataFrame):
    X = df.drop(columns=["id", TARGET])
    y = df[TARGET].astype(int)

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=30,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    trained_models = {}
    model_results = []

    for model_name, model in models.items():
        clf = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        trained_models[model_name] = clf
        model_results.append(
            {
                "Mô hình": model_name,
                "Độ chính xác": accuracy_score(y_test, y_pred),
                "Độ chính xác lớp trầm cảm": precision_score(y_test, y_pred),
                "Độ bao phủ lớp trầm cảm": recall_score(y_test, y_pred),
                "Điểm F1": f1_score(y_test, y_pred),
            }
        )

    results_df = pd.DataFrame(model_results).sort_values("Điểm F1", ascending=False)
    input_columns = X.columns.tolist()

    return trained_models, results_df, input_columns


def select_raw_value(label: str, display_to_raw: dict[str, str], default: str | None = None):
    options = list(display_to_raw.keys())
    index = options.index(default) if default in options else 0
    display_value = st.selectbox(label, options, index=index)
    return display_to_raw[display_value], display_value


def select_model(default: str) -> tuple[str, str]:
    options = list(MODEL_LABELS.keys())
    index = options.index(default) if default in options else 0
    display_value = st.radio(
        "Chọn mô hình dùng để dự đoán",
        options,
        index=index,
        horizontal=True,
    )
    return MODEL_LABELS[display_value], display_value


def render_model_evaluation(display_results: pd.DataFrame, best_model_display: str) -> None:
    best_row = display_results[display_results["Mô hình"] == best_model_display].iloc[0]

    cards = []
    for _, row in display_results.iterrows():
        model_name = str(row["Mô hình"])
        is_best = model_name == best_model_display
        badge = '<span class="evaluation-badge">Điểm F1 cao nhất</span>' if is_best else ""
        card_class = "evaluation-card best" if is_best else "evaluation-card"

        cards.append(
            f'<div class="{card_class}">'
            f'<div class="evaluation-card-title">'
            f'<span>{escape(model_name)}</span>{badge}'
            f'</div>'
            f'<div class="evaluation-metrics">'
            f'<div class="evaluation-metric"><span>Độ chính xác</span>'
            f'<strong>{escape(str(row["Độ chính xác"]))}</strong></div>'
            f'<div class="evaluation-metric"><span>Độ chính xác dương</span>'
            f'<strong>{escape(str(row["Độ chính xác lớp trầm cảm"]))}</strong></div>'
            f'<div class="evaluation-metric"><span>Độ bao phủ</span>'
            f'<strong>{escape(str(row["Độ bao phủ lớp trầm cảm"]))}</strong></div>'
            f'<div class="evaluation-metric"><span>Điểm F1</span>'
            f'<strong>{escape(str(row["Điểm F1"]))}</strong></div>'
            f'</div>'
            f'</div>'
        )

    st.markdown(
        (
            f'<div class="evaluation-summary">'
            f'<div>'
            f'<strong>Mô hình tốt nhất theo điểm F1: {escape(best_model_display)}</strong>'
            f'<div>Điểm F1 đạt {escape(str(best_row["Điểm F1"]))}, '
            f'dùng làm mô hình gợi ý mặc định.</div>'
            f'</div>'
            f'</div>'
            f'<div class="evaluation-grid">{"".join(cards)}</div>'
        ),
        unsafe_allow_html=True,
    )


def render_input_summary(display_data: dict[str, str]) -> None:
    items = []
    for key, value in display_data.items():
        items.append(
            f'<div class="input-summary-item">'
            f'<span>{escape(str(key))}</span>'
            f'<strong>{escape(str(value))}</strong>'
            f'</div>'
        )

    st.markdown(
        (
            '<div class="input-summary">'
            '<div class="input-summary-title">Thông tin đầu vào đã nhập</div>'
            f'<div class="input-summary-grid">{"".join(items)}</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def build_input_form() -> tuple[pd.DataFrame, dict[str, str]] | tuple[None, None]:
    st.subheader("Nhập thông tin sinh viên")

    with st.container(border=True):
        col1, col2 = st.columns(2)

        with col1:
            gender, gender_display = select_raw_value("Giới tính", GENDER_LABELS, "Nữ")
            age = st.number_input("Tuổi", min_value=18, max_value=60, value=25, step=1)
            city = st.selectbox(
                "Thành phố",
                CITY_OPTIONS,
                index=CITY_OPTIONS.index("Visakhapatnam"),
            )
            profession, profession_display = select_raw_value(
                "Nghề nghiệp",
                PROFESSION_LABELS,
                "Sinh viên",
            )
            academic_pressure = st.slider("Áp lực học tập", 0, 5, 3, 1)
            work_pressure = st.slider("Áp lực công việc", 0, 5, 0, 1)
            cgpa = st.number_input("CGPA", 0.0, 10.0, 7.5, step=0.1)
            study_satisfaction = st.slider("Mức độ hài lòng trong học tập", 0, 5, 3, 1)

        with col2:
            job_satisfaction = st.slider("Mức độ hài lòng trong công việc", 0, 5, 0, 1)
            sleep_duration, sleep_display = select_raw_value(
                "Thời lượng ngủ",
                SLEEP_LABELS,
                "5-6 giờ",
            )
            dietary_habits, diet_display = select_raw_value(
                "Thói quen ăn uống",
                DIET_LABELS,
                "Lành mạnh",
            )
            degree, degree_display = select_raw_value(
                "Bằng cấp",
                DEGREE_LABELS,
                "Cử nhân Công nghệ",
            )
            suicidal_thoughts, suicidal_display = select_raw_value(
                "Từng có ý nghĩ tự tử hay chưa?",
                YES_NO_LABELS,
                "Không",
            )
            work_study_hours = st.slider("Số giờ học/làm việc mỗi ngày", 0, 12, 7, 1)
            financial_stress = st.slider("Áp lực tài chính", 1, 5, 3, 1)
            family_history, family_display = select_raw_value(
                "Tiền sử gia đình về bệnh tâm thần",
                YES_NO_LABELS,
                "Không",
            )

        submitted = st.button("Dự đoán")

    if not submitted:
        return None, None

    input_data = pd.DataFrame(
        [
            {
                "Gender": gender,
                "Age": age,
                "City": city,
                "Profession": profession,
                "Academic Pressure": academic_pressure,
                "Work Pressure": work_pressure,
                "CGPA": cgpa,
                "Study Satisfaction": study_satisfaction,
                "Job Satisfaction": job_satisfaction,
                "Sleep Duration": sleep_duration,
                "Dietary Habits": dietary_habits,
                "Degree": degree,
                "Have you ever had suicidal thoughts ?": suicidal_thoughts,
                "Work/Study Hours": work_study_hours,
                "Financial Stress": financial_stress,
                "Family History of Mental Illness": family_history,
            }
        ]
    )

    display_data = {
        "Giới tính": gender_display,
        "Tuổi": str(age),
        "Thành phố": city,
        "Nghề nghiệp": profession_display,
        "Áp lực học tập": str(academic_pressure),
        "Áp lực công việc": str(work_pressure),
        "CGPA": f"{cgpa:.2f}",
        "Mức độ hài lòng trong học tập": str(study_satisfaction),
        "Mức độ hài lòng trong công việc": str(job_satisfaction),
        "Thời lượng ngủ": sleep_display,
        "Thói quen ăn uống": diet_display,
        "Bằng cấp": degree_display,
        "Từng có ý nghĩ tự tử hay chưa": suicidal_display,
        "Số giờ học/làm việc mỗi ngày": str(work_study_hours),
        "Áp lực tài chính": str(financial_stress),
        "Tiền sử gia đình về bệnh tâm thần": family_display,
    }

    return input_data, display_data


apply_light_background()

st.title("Dự đoán nguy cơ trầm cảm ở sinh viên")

df = load_dataset()
trained_models, results_df, input_columns = train_models(df)

best_model_raw = results_df.iloc[0]["Mô hình"]
best_model_display = next(
    display for display, raw in MODEL_LABELS.items() if raw == best_model_raw
)

with st.expander("Kết quả đánh giá mô hình trên tập kiểm tra", expanded=False):
    display_results = results_df.copy()
    display_results["Mô hình"] = display_results["Mô hình"].map(
        {raw: display for display, raw in MODEL_LABELS.items()}
    )
    for col in [
        "Độ chính xác",
        "Độ chính xác lớp trầm cảm",
        "Độ bao phủ lớp trầm cảm",
        "Điểm F1",
    ]:
        display_results[col] = (display_results[col] * 100).map("{:.2f}%".format)
    render_model_evaluation(display_results, best_model_display)

selected_model_raw, selected_model_display = select_model(best_model_display)

if selected_model_raw != best_model_raw:
    st.info(
        f"Mô hình có Điểm F1 cao nhất trong notebook là {best_model_display}. "
        f"Bạn đang chọn {selected_model_display} để thử nghiệm."
    )

input_data, display_data = build_input_form()

if input_data is not None and display_data is not None:
    input_data = input_data[input_columns]
    model = trained_models[selected_model_raw]

    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    st.subheader("Kết quả đầu ra")

    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric(
        "Nhãn dự đoán",
        "Trầm cảm" if prediction == 1 else "Không trầm cảm",
    )
    metric_col2.metric("Xác suất thuộc lớp trầm cảm", f"{probability * 100:.2f}%")

    if prediction == 1:
        st.error("Mô hình dự đoán sinh viên thuộc nhóm có nguy cơ trầm cảm.")
    else:
        st.success("Mô hình dự đoán sinh viên thuộc nhóm không trầm cảm.")

    render_input_summary(display_data)
