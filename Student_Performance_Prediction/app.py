import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from datetime import datetime
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)
# ADMIN LOGIN SYSTEM

import hmac

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    left, center, right = st.columns([1, 2, 1])

    with center:
        st.title("🎓 Student Performance AI")
        st.caption("Academic Performance Intelligence System")

        st.divider()
        st.subheader("Admin Login")

        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input(
                "Password", type="password"
            )

            login = st.form_submit_button(
                "Login", use_container_width=True
            )

        if login:
            if (
                hmac.compare_digest(
                    username.encode(),
                    st.secrets["ADMIN_USERNAME"].encode()
                )
                and hmac.compare_digest(
                    password.encode(),
                    st.secrets["ADMIN_PASSWORD"].encode()
                )
            ):
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Invalid username or password")

        st.divider()
        st.caption("BCA Minor Project")

    st.stop()

if st.sidebar.button("Logout", use_container_width=True):
    st.session_state.logged_in = False
    st.rerun()

# END LOGIN SYSTEM
# =====================================================
# 2. FILES AND CONSTANTS
# =====================================================

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

REGISTRATION_FILE = os.path.join(
    DATA_DIR, "registered_students.csv"
)

HISTORY_FILE = os.path.join(
    DATA_DIR, "prediction_history.csv"
)

FEATURES = [
    "Attendance",
    "Study Hours",
    "Previous Marks",
    "Assignments"
]

HISTORY_COLUMNS = [
    "Date",
    "Student ID",
    "Student Name",
    "Course",
    "Semester",
    "Attendance",
    "Study Hours",
    "Previous Marks",
    "Assignments",
    "Predicted Marks",
    "Category"
]

REGISTRATION_COLUMNS = [
    "Student ID",
    "Student Name",
    "Email",
    "Course",
    "Semester",
    "Created At"
]

# =====================================================
# 3. PROFESSIONAL DASHBOARD DESIGN
# =====================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #14213D;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    h1, h2, h3 {
        color: #14213D;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E5EAF2;
        padding: 18px;
        border-radius: 14px;
        box-shadow: 0 3px 12px rgba(0,0,0,0.04);
    }

    div[data-testid="stForm"] {
        background: white;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #E5EAF2;
    }

    .hero {
        background: linear-gradient(120deg, #14213D, #315A91);
        padding: 28px;
        border-radius: 16px;
        color: white;
        margin-bottom: 22px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero p {
        color: #E0EAF7;
        margin: 0;
    }

    .small-note {
        color: #718096;
        font-size: 13px;
    }

    .result-card {
        background: white;
        border-radius: 14px;
        border: 1px solid #E5EAF2;
        padding: 22px;
        margin-top: 15px;
    }

    .stButton > button {
        border-radius: 9px;
        font-weight: 600;
    }

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. DATA STORAGE FUNCTIONS
# =====================================================

def load_file(path, columns):

    if os.path.exists(path):
        try:
            data = pd.read_csv(path)
            for col in columns:
                if col not in data.columns:
                    data[col] = np.nan
            return data[columns]
        except Exception:
            return pd.DataFrame(columns=columns)

    return pd.DataFrame(columns=columns)


def save_file(data, path):

    data.to_csv(path, index=False)


# =====================================================
# 5. SAMPLE DATASET
# =====================================================

@st.cache_data
def generate_dataset():

    np.random.seed(42)

    n = 1500

    attendance = np.random.randint(40, 101, n)
    study_hours = np.random.randint(1, 9, n)
    previous_marks = np.random.randint(20, 96, n)
    assignments = np.random.randint(1, 11, n)

    noise = np.random.normal(0, 7, n)

    marks = (
        attendance * 0.20
        + study_hours * 3.5
        + previous_marks * 0.35
        + assignments * 1.2
        + noise
    )

    marks = np.clip(marks, 0, 100)

    return pd.DataFrame({
        "Attendance": attendance,
        "Study Hours": study_hours,
        "Previous Marks": previous_marks,
        "Assignments": assignments,
        "Final Marks": marks.round(1)
    })


demo_data = generate_dataset()


# =====================================================
# 6. MACHINE LEARNING MODEL
# =====================================================

def train_model(data):

    X = data[FEATURES].copy()
    y = pd.to_numeric(
        data["Final Marks"], errors="coerce"
    )

    X = X.apply(pd.to_numeric, errors="coerce")

    clean = pd.concat([X, y.rename("Final Marks")], axis=1)
    clean = clean.dropna()

    if len(clean) < 20:
        raise ValueError(
            "At least 20 valid student records are required."
        )

    X = clean[FEATURES]
    y = clean["Final Marks"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=12,
        min_samples_split=4,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return model, mae, r2, len(clean)


if "model" not in st.session_state:

    model, mae, r2, training_count = train_model(demo_data)

    st.session_state.model = model
    st.session_state.mae = mae
    st.session_state.r2 = r2
    st.session_state.training_count = training_count
    st.session_state.model_source = "Built-in demonstration dataset"


# =====================================================
# 7. PERFORMANCE CLASSIFICATION
# =====================================================

def classify_student(marks):

    if marks >= 75:
        return "Excellent"

    elif marks >= 60:
        return "Good"

    elif marks >= 40:
        return "Average"

    return "At Risk"


# =====================================================
# 8. LOAD SAVED RECORDS
# =====================================================

registrations = load_file(
    REGISTRATION_FILE,
    REGISTRATION_COLUMNS
)

history = load_file(
    HISTORY_FILE,
    HISTORY_COLUMNS
)


# =====================================================
# 9. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("## 🎓 Student AI")
st.sidebar.caption("Performance Intelligence System")

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Student Registration",
        "AI Marks Prediction",
        "Performance Analysis",
        "Student Records",
        "Reports & Model"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")
st.sidebar.caption("BCA Minor Project")
st.sidebar.caption("Machine Learning: Random Forest")
st.sidebar.caption("Application: Streamlit")

st.sidebar.divider()

if st.sidebar.button("Refresh Application"):
    st.rerun()


# =====================================================
# 10. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Student Performance Analytics</h1>
        <p>Intelligent academic monitoring and marks prediction
        powered by Machine Learning.</p>
    </div>
    """, unsafe_allow_html=True)

    total_students = len(registrations)
    total_predictions = len(history)

    if total_predictions > 0:

        average_marks = history["Predicted Marks"].mean()
        average_attendance = history["Attendance"].mean()

        at_risk = (
            history["Category"] == "At Risk"
        ).sum()

    else:
        average_marks = 0
        average_attendance = 0
        at_risk = 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Registered Students", total_students)
    c2.metric("Total Predictions", total_predictions)
    c3.metric("Average Predicted Marks", f"{average_marks:.1f}")
    c4.metric("Students At Risk", int(at_risk))

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Performance Distribution")

        if total_predictions > 0:

            category_data = (
                history["Category"]
                .value_counts()
                .reset_index()
            )

            category_data.columns = [
                "Category", "Students"
            ]

            fig = px.pie(
                category_data,
                names="Category",
                values="Students",
                hole=0.55,
                title="Student Performance Categories"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "Make some student predictions to see this chart."
            )

    with right:

        st.subheader("Attendance Overview")

        if total_predictions > 0:

            fig = px.histogram(
                history,
                x="Attendance",
                nbins=10,
                title="Attendance Distribution",
                color_discrete_sequence=["#315A91"]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("No attendance data available yet.")

    st.subheader("Recent Student Predictions")

    if total_predictions > 0:

        st.dataframe(
            history.tail(5).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No predictions available. Visit AI Marks Prediction."
        )

    st.caption(
        "Dashboard statistics are calculated from saved student records."
    )


# =====================================================
# 11. STUDENT REGISTRATION
# =====================================================

elif page == "Student Registration":

    st.title("👨‍🎓 Student Registration")

    st.write(
        "Register students and maintain their academic information."
    )

    with st.form("registration_form"):

        col1, col2 = st.columns(2)

        with col1:

            student_id = st.text_input(
                "Student ID",
                placeholder="e.g. STU001"
            )

            student_name = st.text_input(
                "Full Name"
            )

            email = st.text_input(
                "Email Address"
            )

        with col2:

            course = st.selectbox(
                "Course",
                ["BCA", "BBA", "B.Tech", "MCA", "Other"]
            )

            semester = st.selectbox(
                "Semester",
                [
                    "Semester 1",
                    "Semester 2",
                    "Semester 3",
                    "Semester 4",
                    "Semester 5",
                    "Semester 6",
                    "Other"
                ]
            )

        submit = st.form_submit_button(
            "Register Student",
            use_container_width=True
        )

    if submit:

        student_id = student_id.strip().upper()
        student_name = student_name.strip()

        if not student_id or not student_name:

            st.error(
                "Student ID and Full Name are required."
            )

        elif student_id in registrations["Student ID"].astype(str).values:

            st.warning(
                "This Student ID is already registered."
            )

        else:

            new_student = pd.DataFrame([{
                "Student ID": student_id,
                "Student Name": student_name,
                "Email": email.strip(),
                "Course": course,
                "Semester": semester,
                "Created At": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            }])

            registrations = pd.concat(
                [registrations, new_student],
                ignore_index=True
            )

            save_file(
                registrations,
                REGISTRATION_FILE
            )

            st.success(
                f"{student_name} registered successfully!"
            )

            st.rerun()

    st.divider()

    st.subheader("Registered Students")

    if not registrations.empty:

        st.dataframe(
            registrations,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No students registered yet.")


# =====================================================
# 12. AI MARKS PREDICTION
# =====================================================

elif page == "AI Marks Prediction":

    st.title("🤖 AI Marks Prediction")

    st.write(
        "Use the trained Random Forest model to estimate "
        "a student's expected examination marks."
    )

    student_options = ["New Student"] + (
        registrations["Student ID"].astype(str).tolist()
    )

    selected_student = st.selectbox(
        "Select Registered Student (Optional)",
        student_options
    )

    default_name = ""
    default_id = ""
    default_course = "BCA"
    default_semester = "Semester 1"

    if selected_student != "New Student":

        selected_row = registrations[
            registrations["Student ID"].astype(str)
            == selected_student
        ].iloc[0]

        default_name = str(selected_row["Student Name"])
        default_id = str(selected_row["Student ID"])
        default_course = str(selected_row["Course"])
        default_semester = str(selected_row["Semester"])

    with st.form("prediction_form"):

        st.subheader("Student Details")

        col1, col2 = st.columns(2)

        with col1:

            name = st.text_input(
                "Student Name",
                value=default_name
            )

            sid = st.text_input(
                "Student ID",
                value=default_id
            )

            course = st.selectbox(
                "Course",
                ["BCA", "BBA", "B.Tech", "MCA", "Other"],
                index=(
                    ["BCA", "BBA", "B.Tech", "MCA", "Other"]
                    .index(default_course)
                    if default_course in
                    ["BCA", "BBA", "B.Tech", "MCA", "Other"]
                    else 0
                )
            )

            semester = st.selectbox(
                "Semester",
                [
                    "Semester 1",
                    "Semester 2",
                    "Semester 3",
                    "Semester 4",
                    "Semester 5",
                    "Semester 6",
                    "Other"
                ],
                index=(
                    [
                        "Semester 1",
                        "Semester 2",
                        "Semester 3",
                        "Semester 4",
                        "Semester 5",
                        "Semester 6",
                        "Other"
                    ].index(default_semester)
                    if default_semester in [
                        "Semester 1",
                        "Semester 2",
                        "Semester 3",
                        "Semester 4",
                        "Semester 5",
                        "Semester 6",
                        "Other"
                    ]
                    else 0
                )
            )

        with col2:

            attendance = st.slider(
                "Attendance (%)",
                0, 100, 75
            )

            study_hours = st.slider(
                "Daily Study Hours",
                0, 12, 4
            )

            previous_marks = st.slider(
                "Previous Marks",
                0, 100, 65
            )

            assignments = st.slider(
                "Assignments Completed (out of 10)",
                0, 10, 7
            )

        predict_button = st.form_submit_button(
            "Generate AI Prediction",
            use_container_width=True
        )

    if predict_button:

        if not name.strip():

            st.error("Please enter the student name.")

        else:

            input_data = pd.DataFrame([{
                "Attendance": attendance,
                "Study Hours": study_hours,
                "Previous Marks": previous_marks,
                "Assignments": assignments
            }])

            predicted_marks = float(
                st.session_state.model.predict(input_data)[0]
            )

            predicted_marks = float(
                np.clip(predicted_marks, 0, 100)
            )

            category = classify_student(predicted_marks)

            st.divider()

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.subheader("Prediction Result")

            a, b = st.columns(2)

            a.metric(
                "Predicted Examination Marks",
                f"{predicted_marks:.1f}/100"
            )

            b.metric(
                "Performance Category",
                category
            )

            st.progress(
                int(round(predicted_marks))
            )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

            if category == "Excellent":

                st.success(
                    "Excellent! The student shows strong "
                    "predicted academic performance."
                )

            elif category == "Good":

                st.success(
                    "Good performance. Continue maintaining "
                    "consistent study habits."
                )

            elif category == "Average":

                st.warning(
                    "The student may benefit from additional "
                    "practice and revision."
                )

            else:

                st.error(
                    "The student may need additional academic "
                    "support and monitoring."
                )

            st.subheader("Improvement Suggestions")

            suggestions = []

            if attendance < 75:
                suggestions.append(
                    "Improve classroom attendance."
                )

            if study_hours < 3:
                suggestions.append(
                    "Increase regular daily study hours."
                )

            if previous_marks < 50:
                suggestions.append(
                    "Revise previous topics and strengthen fundamentals."
                )

            if assignments < 7:
                suggestions.append(
                    "Complete pending assignments and practice exercises."
                )

            if suggestions:

                for suggestion in suggestions:
                    st.write("•", suggestion)

            else:

                st.write(
                    "Maintain the current learning routine."
                )

            # Save prediction permanently

            new_record = pd.DataFrame([{
                "Date": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "Student ID": sid.strip(),
                "Student Name": name.strip(),
                "Course": course,
                "Semester": semester,
                "Attendance": attendance,
                "Study Hours": study_hours,
                "Previous Marks": previous_marks,
                "Assignments": assignments,
                "Predicted Marks": round(predicted_marks, 2),
                "Category": category
            }])

            history = load_file(
                HISTORY_FILE,
                HISTORY_COLUMNS
            )

            history = pd.concat(
                [history, new_record],
                ignore_index=True
            )

            save_file(
                history,
                HISTORY_FILE
            )

            st.success(
                "Prediction saved successfully!"
            )


# =====================================================
# 13. PERFORMANCE ANALYSIS
# =====================================================

elif page == "Performance Analysis":

    st.title("📊 Performance Analysis")

    history = load_file(
        HISTORY_FILE,
        HISTORY_COLUMNS
    )

    if history.empty:

        st.info(
            "Generate student predictions first to see performance analysis."
        )

    else:

        st.subheader("Performance Summary")

        category_counts = (
            history["Category"]
            .value_counts()
            .reset_index()
        )

        category_counts.columns = [
            "Category", "Students"
        ]

        fig = px.bar(
            category_counts,
            x="Category",
            y="Students",
            color="Category",
            title="Student Performance Categories"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.scatter(
                history,
                x="Attendance",
                y="Predicted Marks",
                color="Category",
                hover_name="Student Name",
                title="Attendance vs Predicted Marks"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with col2:

            fig = px.scatter(
                history,
                x="Study Hours",
                y="Predicted Marks",
                color="Category",
                hover_name="Student Name",
                title="Study Hours vs Predicted Marks"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.subheader("Student Performance Details")

        st.dataframe(
            history[
                [
                    "Student Name",
                    "Attendance",
                    "Study Hours",
                    "Predicted Marks",
                    "Category"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# 14. STUDENT RECORDS
# =====================================================

elif page == "Student Records":

    st.title("📁 Student Records")

    registrations = load_file(
        REGISTRATION_FILE,
        REGISTRATION_COLUMNS
    )

    history = load_file(
        HISTORY_FILE,
        HISTORY_COLUMNS
    )

    tab1, tab2 = st.tabs([
        "Registered Students",
        "Prediction History"
    ])

    with tab1:

        st.subheader("Student Registration Records")

        if not registrations.empty:

            search = st.text_input(
                "Search by Student Name or ID",
                key="registration_search"
            )

            filtered = registrations[
                registrations.astype(str)
                .apply(
                    lambda row: row.str.contains(
                        search,
                        case=False,
                        na=False
                    ).any(),
                    axis=1
                )
            ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No registration records found.")

    with tab2:

        st.subheader("AI Prediction Records")

        if not history.empty:

            search = st.text_input(
                "Search Prediction Records",
                key="history_search"
            )

            filtered = history[
                history.astype(str)
                .apply(
                    lambda row: row.str.contains(
                        search,
                        case=False,
                        na=False
                    ).any(),
                    axis=1
                )
            ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No prediction records found.")


# =====================================================
# 15. REPORTS AND MODEL INFORMATION
# =====================================================

elif page == "Reports & Model":

    st.title("📑 Reports & Model Information")

    registrations = load_file(
        REGISTRATION_FILE,
        REGISTRATION_COLUMNS
    )

    history = load_file(
        HISTORY_FILE,
        HISTORY_COLUMNS
    )

    st.subheader("Download Reports")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Registered Student Report")

        st.download_button(
            "Download Registration CSV",
            data=registrations.to_csv(index=False),
            file_name="registered_students.csv",
            mime="text/csv"
        )

    with col2:

        st.write("Student Prediction Report")

        st.download_button(
            "Download Prediction CSV",
            data=history.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

    st.divider()

    st.subheader("Upload Your Own Training Dataset")

    st.write(
        "Upload a CSV containing the following columns:"
    )

    st.code(
        "Attendance, Study Hours, Previous Marks, "
        "Assignments, Final Marks"
    )

    uploaded_file = st.file_uploader(
        "Choose student dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_data = pd.read_csv(uploaded_file)

            required = FEATURES + ["Final Marks"]

            missing = [
                col for col in required
                if col not in uploaded_data.columns
            ]

            if missing:

                st.error(
                    "Missing columns: " + ", ".join(missing)
                )

            else:

                clean_data = uploaded_data[required].copy()

                for col in required:
                    clean_data[col] = pd.to_numeric(
                        clean_data[col],
                        errors="coerce"
                    )

                clean_data = clean_data.dropna()

                st.write(
                    f"Valid training records: {len(clean_data)}"
                )

                st.dataframe(
                    clean_data.head(10),
                    use_container_width=True
                )

                if st.button(
                    "Train Model Using Uploaded Dataset"
                ):

                    with st.spinner("Training machine learning model..."):

                        try:

                            new_model, new_mae, new_r2, count = (
                                train_model(clean_data)
                            )

                            st.session_state.model = new_model
                            st.session_state.mae = new_mae
                            st.session_state.r2 = new_r2
                            st.session_state.training_count = count
                            st.session_state.model_source = (
                                "User uploaded dataset"
                            )

                            st.success(
                                "Model trained successfully!"
                            )

                        except Exception as error:

                            st.error(str(error))

        except Exception as error:

            st.error(
                f"Could not read dataset: {error}"
            )

    st.divider()

    st.subheader("Machine Learning Model Details")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Mean Absolute Error",
        f"{st.session_state.mae:.2f}"
    )

    c2.metric(
        "R² Score",
        f"{st.session_state.r2:.3f}"
    )

    c3.metric(
        "Training Records",
        st.session_state.training_count
    )

    st.write(
        "**Algorithm:** Random Forest Regression"
    )

    st.write(
        "**Training Dataset:**",
        st.session_state.model_source
    )

    st.write(
        "**Features:** Attendance, Study Hours, "
        "Previous Marks and Assignments"
    )

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": st.session_state.model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    fig = px.bar(
        importance,
        x="Feature",
        y="Importance",
        title="Machine Learning Feature Importance",
        color="Importance"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "MAE measures average prediction error. R² measures "
        "explained variance. Neither is a guarantee of "
        "real-world prediction accuracy."
    )

    st.divider()

    st.subheader("About This Project")

    st.write("""
    Student Performance Analytics & Prediction System is
    a Python-based educational application that applies
    Machine Learning to student academic data.

    The application uses Random Forest Regression to
    estimate expected examination marks.

    It also includes student registration, academic
    performance classification, interactive visualization,
    record management and CSV report generation.

    This project is developed as an educational BCA
    minor project.
    """)


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <p style="text-align:center;color:#718096;">
    Student Performance Analytics & Prediction System
    <br>
    BCA Minor Project | Powered by Python, Streamlit
    and Machine Learning
    </p>
    """,
    unsafe_allow_html=True
)
