"""
Salary Prediction Web App
"""
from pathlib import Path
import re
import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns
import streamlit as st

# Keep white background with light gridlines for all plots
sns.set_theme(style="whitegrid")


def _render_chart(fig):
    # Tighten spacing, show the chart, then close it so plots don't pile up in memory
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


st.set_page_config(
    page_title="Salary Estimator",
    page_icon=":material/payments:",
    layout="wide",
)

ROOT_DIR    = Path(__file__).resolve().parent.parent
EDU_OPTIONS = ["High School", "Bachelor's", "Master's", "PhD"]
SUB_ORDER   = ["Junior", "Mid-Level", "Senior", "Manager / Lead", "Director / Executive"]
GEO_TIERS   = {
    "Tier 1 · Metro (SF, NYC, Seattle) [+20%]":   1.20,
    "Tier 2 · Major city (Austin, Denver) [+10%]": 1.10,
    "Tier 3 · National baseline":                  1.00,
    "Tier 4 · Regional / low CoL [-10%]":          0.90,
    "Remote":                                      1.00,
}

# Common typos and different spellings found in the dataset
TITLE_TYPOS = {
    "Juniour HR Coordinator": "Junior HR Coordinator",
    "Juniour HR Generalist":  "Junior HR Generalist",
    "Front end Developer":    "Front End Developer",
    "Back end Developer":     "Back End Developer",
    "Customer Service Rep":   "Customer Service Representative",
    "Customer Success Rep":   "Customer Success Representative",
    "Social Media Man":       "Social Media Manager",
}


def classify_job_title(title: str):
    # Break a job title down into (Sector, Role Group, Sub-Category)
    t = title.lower()

    if "junior" in t:
        sub = "Junior"
    elif any(k in t for k in ["chief ", "ceo", "vp ", "director"]):
        sub = "Director / Executive"
    elif any(k in t for k in ["manager", "principal", "lead", "architect"]):
        sub = "Manager / Lead"
    elif "senior" in t:
        sub = "Senior"
    else:
        sub = "Mid-Level"

    if ("data entry" in t or "operations" in t or "supply chain" in t or "customer" in t
            or any(k in t for k in ["receptionist", "administrative", "office manager", "event coordinator", "delivery driver"])):
        if "sales operations" in t:
            sector, role = "Sales & Business", "Sales Management"
        else:
            sector = "Operations & Support"
            if "customer" in t:
                role = "Customer Service & Success"
            elif "supply chain" in t:
                role = "Supply Chain"
            elif "operations" in t:
                role = "Operations"
            else:
                role = "Admin & Logistics"

    elif re.search(r"\bhr\b", t) or any(k in t for k in ["human resources", "human capital", "recruiter", "training specialist"]):
        sector = "Human Resources"
        if "recruiter" in t:
            role = "Recruiter"
        elif "training" in t:
            role = "Training & Development"
        elif "coordinator" in t:
            role = "HR Coordinator"
        elif "specialist" in t:
            role = "HR Specialist"
        else:
            role = "HR Generalist & Management"

    elif any(k in t for k in ["financial", "finance", "accountant"]):
        sector = "Finance & Accounting"
        if "accountant" in t:
            role = "Accountant"
        elif "advisor" in t:
            role = "Financial Advisor"
        elif "analyst" in t:
            role = "Financial Analyst"
        else:
            role = "Finance Management"

    elif (any(k in t for k in ["ux ", "product designer", "graphic designer", "web designer",
            "junior designer", "creative director", "project manager", "project coordinator"])
            or ("product " in t and "marketing" not in t)):
        if "it project manager" in t:
            sector, role = "IT & Software", "IT Management & Consulting"
        else:
            sector = "Product & Design"
            if "ux" in t:
                role = "UX Design & Research"
            elif "product designer" in t:
                role = "Product Designer"
            elif "graphic" in t or "web designer" in t or t == "junior designer" or "creative director" in t:
                role = "Graphic & Visual Design"
            elif "project" in t:
                role = "Project Management"
            else:
                role = "Product Management"

    elif any(k in t for k in ["marketing", "social media", "copywriter", "advertising", "public relations", "digital content"]):
        sector = "Marketing & Media"
        if "social media" in t:
            role = "Social Media"
        elif "content" in t or "copywriter" in t:
            role = "Content & Copywriting"
        elif "digital marketing" in t:
            role = "Digital Marketing"
        elif "product marketing" in t:
            role = "Product Marketing"
        elif "analyst" in t:
            role = "Marketing Analyst"
        elif "coordinator" in t or "advertising" in t:
            role = "Marketing Coordinator"
        else:
            role = "Marketing Specialist & Management"

    elif (any(k in t for k in ["sales", "business development", "account manager", "account executive",
        "strategy consultant", "consultant"]) and "it consultant" not in t):
        sector = "Sales & Business"
        if "business development" in t:
            role = "Business Development"
        elif "account" in t:
            role = "Account Management"
        elif "consultant" in t:
            role = "Strategy Consulting"
        elif any(k in t for k in ["associate", "representative", "executive"]):
            role = "Sales Representative / Associate"
        else:
            role = "Sales Management"

    elif any(k in t for k in ["data ", "scientist", "research", "business analyst", "business intelligence"]):
        sector = "Data & Research"
        if "data engineer" in t:
            role = "Data Engineer"
        elif "data scientist" in t or "chief data" in t or "data science" in t:
            role = "Data Scientist"
        elif "data analyst" in t or "business intelligence" in t:
            role = "Data & BI Analyst"
        elif "business analyst" in t:
            role = "Business Analyst"
        else:
            role = "Research Scientist"

    elif any(k in t for k in ["software", "developer", "engineer", "web ", "it ", "technical",
        "help desk", "quality assurance", "network", "chief technology"]):
        sector = "IT & Software"
        if "back end" in t:
            role = "Back End Developer"
        elif "front end" in t:
            role = "Front End Developer"
        elif "full stack" in t:
            role = "Full Stack Engineer"
        elif "web developer" in t:
            role = "Web Developer"
        elif "software developer" in t or t == "junior developer":
            role = "Software Developer"
        elif "project engineer" in t:
            role = "Project Engineer"
        elif any(k in t for k in ["software engineer", "architect", "senior engineer", "principal engineer",
            "director of engineering", "chief technology", "software manager", "software project manager"]):
            role = "Software Engineer"
        elif any(k in t for k in ["it manager", "it consultant", "it project", "quality assurance"]):
            role = "IT Management & Consulting"
        else:
            role = "IT Support & Infrastructure"

    else:
        sector, role = "Operations & Support", "Executive & General Management"

    return pd.Series([sector, role, sub])


# Load the trained model once so sliders don't reload the pickle every rerun
@st.cache_resource(show_spinner="Loading model...")
def load_bundle():
    path = ROOT_DIR / "models" / "salary_model.pkl"
    return joblib.load(path) if path.exists() else None


# Cache the CSV data for the charts page
@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    path = ROOT_DIR / "datasets" / "Salary_Data.csv"
    if not path.exists():
        return None
    data = pd.read_csv(path)
    data["Education Level"] = data["Education Level"].replace({
        "Bachelor's Degree": "Bachelor's",
        "Master's Degree":   "Master's",
        "phD":               "PhD",
    })
    data["Job Title"] = data["Job Title"].replace(TITLE_TYPOS)
    data = data[data["Salary"] >= 1000].copy()
    data[["Sector", "Role Group", "Sub-Category"]] = data["Job Title"].apply(classify_job_title)
    return data


bundle = load_bundle()
df     = load_data()

if bundle is None or "sector_map" not in bundle:
    st.error("Updated `models/salary_model.pkl` not found.", icon=":material/error:")
    st.caption("Run the notebooks in `notebooks/` to train and export the model.")
    st.stop()


# Convert user inputs into the exact encoded order the model was trained on
def predict_salary(age, gender, education, sector, role_group, sub_category, experience):
    feat = pd.DataFrame(
        [[
            age,
            bundle["gender_map"][gender],
            bundle["edu_map"][education],
            bundle["sector_map"][sector],
            bundle["role_map"][role_group],
            bundle["sub_map"][sub_category],
            experience,
        ]],
        columns=bundle["features"],
    )
    return float(bundle["model"].predict(feat)[0])


# Page 1: Salary estimator
def compensation_estimator():
    st.title("Compensation estimator", icon=":material/calculate:")

    sectors     = sorted(bundle["sector_map"].keys())
    gender_opts = sorted(bundle["gender_map"].keys())

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            age        = st.slider("Age", 21, 65, 30)
            experience = st.slider("Years of experience", 0.0, 35.0, 5.0, step=0.5)
        with c2:
            gender    = st.selectbox("Gender", gender_opts)
            education = st.selectbox("Education level", EDU_OPTIONS, index=1)
        with c3:
            def_sector_idx = sectors.index("IT & Software") if "IT & Software" in sectors else 0
            sector         = st.selectbox("Sector", sectors, index=def_sector_idx)
            role_opts      = bundle["sector_roles"].get(sector, sorted(bundle["role_map"].keys()))
            def_role_idx   = role_opts.index("Software Engineer") if "Software Engineer" in role_opts else 0
            role_group     = st.selectbox("Role group", role_opts, index=def_role_idx)
        with c4:
            sub_opts      = bundle["role_subs"].get(f"{sector}||{role_group}", SUB_ORDER)
            def_sub_idx   = sub_opts.index("Mid-Level") if "Mid-Level" in sub_opts else 0
            sub_category  = st.selectbox("Sub-category (level)", sub_opts, index=def_sub_idx)
            geo_selection = st.selectbox("Location tier", list(GEO_TIERS.keys()), index=2)

    geo_mult = GEO_TIERS[geo_selection]
    base_sal = predict_salary(age, gender, education, sector, role_group, sub_category, experience)
    adj_sal  = base_sal * geo_mult
    monthly  = adj_sal / 12.0

    with st.container(border=True):
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Adjusted compensation",
            f"${adj_sal:,.0f}",
            delta=f"{(geo_mult - 1) * 100:+.0f}% vs baseline" if geo_mult != 1 else "Baseline",
        )
        m2.metric("Base salary",        f"${base_sal:,.0f}")
        m3.metric("Monthly equivalent", f"${monthly:,.0f} / mo")


# Page 2: Dataset charts
def market_analytics():
    st.title("Data analysis", icon=":material/insights:")

    if df is None:
        st.warning("Dataset file `Salary_Data.csv` not found.", icon=":material/warning:")
        st.stop()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records",        f"{len(df):,}")
    m2.metric("Mean salary",    f"${df['Salary'].mean():,.0f}")
    m3.metric("Median salary",  f"${df['Salary'].median():,.0f}")
    m4.metric("Avg experience", f"{df['Years of Experience'].mean():.1f} yrs")

    with st.expander("View dataset sample", icon=":material/table:"):
        st.dataframe(df.head(50))

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.subheader("Salary distribution", anchor=False)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(df["Salary"], bins=30, kde=True, color="#4C72B0", ax=ax)
            ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
            ax.set(xlabel="Salary ($)", ylabel="Count")
            _render_chart(fig)

        with st.container(border=True):
            st.subheader("Avg salary by sector", anchor=False)
            sec_avg = (
                df.groupby("Sector")["Salary"]
                .mean()
                .sort_values(ascending=False)
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=sec_avg, x="Salary", y="Sector", color="#4C72B0", ax=ax)
            ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
            ax.set(xlabel="Avg salary ($)", ylabel="")
            _render_chart(fig)

        with st.container(border=True):
            st.subheader("Avg salary by education", anchor=False)
            edu_avg = (
                df.groupby("Education Level")["Salary"]
                .mean()
                .reindex(EDU_OPTIONS)
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=edu_avg, x="Education Level", y="Salary", color="#4C72B0", ax=ax)
            ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"${y/1000:.0f}k"))
            ax.set(xlabel="", ylabel="Avg salary ($)")
            _render_chart(fig)

    with c2:
        with st.container(border=True):
            st.subheader("Salary vs experience", anchor=False)
            sample = df.sample(min(1000, len(df)), random_state=42)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.scatterplot(data=sample, x="Years of Experience", y="Salary",
                            hue="Sub-Category", hue_order=SUB_ORDER, alpha=0.55, palette="viridis", ax=ax)
            ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"${y/1000:.0f}k"))
            ax.set(xlabel="Years of experience", ylabel="Salary ($)")
            ax.legend(title="Sub-category", fontsize=8, title_fontsize=9)
            _render_chart(fig)

        with st.container(border=True):
            st.subheader("Avg salary by sub-category", anchor=False)
            sub_avg = (
                df.groupby("Sub-Category")["Salary"]
                .mean()
                .reindex(SUB_ORDER)
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=sub_avg, x="Sub-Category", y="Salary", color="#4C72B0", ax=ax)
            ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"${y/1000:.0f}k"))
            ax.tick_params(axis="x", rotation=15)
            ax.set(xlabel="", ylabel="Avg salary ($)")
            _render_chart(fig)

        with st.container(border=True):
            st.subheader("Avg salary by gender", anchor=False)
            gender_avg = df.groupby("Gender")["Salary"].mean().reset_index()
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=gender_avg, x="Gender", y="Salary", color="#4C72B0", ax=ax)
            ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda y, _: f"${y/1000:.0f}k"))
            ax.set(xlabel="", ylabel="Avg salary ($)")
            _render_chart(fig)


# Page 3: Model scores and feature importance
def _highlight_max(s):
    return ["background-color: #1565C0; color: #FFFFFF; font-weight: bold" if v == s.max() else "" for v in s]


def _highlight_min(s):
    return ["background-color: #2E7D32; color: #FFFFFF; font-weight: bold" if v == s.min() else "" for v in s]


def model_performance():
    st.title("Model performance", icon=":material/model_training:")

    model = bundle["model"]
    m     = bundle.get("metrics", {})

    col_eval, col_feat = st.columns([1.1, 0.9])

    with col_eval:
        st.subheader("Model comparison", anchor=False)
        lb = m.get("leaderboard")
        if lb:
            eval_df = pd.DataFrame(lb).rename(
                columns={"R2_Score": "R²", "MAE": "MAE ($)", "RMSE": "RMSE ($)"}
            )[["Model", "R²", "MAE ($)", "RMSE ($)"]]
        else:
            eval_df = pd.DataFrame([
                {"Model": "Random Forest", "R²": m.get("r2", 0.9733), "MAE ($)": m.get("mae", 3359), "RMSE ($)": m.get("rmse", 8535)},
            ])
        st.dataframe(
            eval_df.style
                   .apply(_highlight_max, subset=["R²"])
                   .apply(_highlight_min, subset=["MAE ($)", "RMSE ($)"])
                   .format({"R²": "{:.4f}", "MAE ($)": "${:,.0f}", "RMSE ($)": "${:,.0f}"}),
        )
        st.caption("Blue = best R² · Green = lowest error")

    with col_feat:
        st.subheader("Feature importance", anchor=False)
        if hasattr(model, "feature_importances_"):
            fi_df = pd.DataFrame({
                "Feature":    bundle["features"],
                "Importance": model.feature_importances_ * 100,
            }).sort_values("Importance", ascending=False)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.barplot(data=fi_df, x="Importance", y="Feature", color="#4C72B0", ax=ax)
            ax.set(xlabel="Importance (%)", ylabel="")
            _render_chart(fig)


# Sidebar menu setup
pg = st.navigation(
    [
        st.Page(compensation_estimator, title="Compensation estimator", icon=":material/calculate:",      url_path="estimator", default=True),
        st.Page(market_analytics,       title="Data analysis",          icon=":material/insights:",       url_path="analytics"),
        st.Page(model_performance,      title="Model performance",      icon=":material/model_training:", url_path="performance"),
    ],
    position="sidebar",
)
pg.run()
