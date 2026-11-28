import time
import os
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google_play_scraper import Sort, reviews, search
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------
# الإعدادات
# ------------------------------------------------------------------
load_dotenv()


def get_api_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:  # على Streamlit Cloud يُخزَّن المفتاح في Secrets
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None


GEMINI_API_KEY = get_api_key()

st.set_page_config(page_title="Early Warning - App Reviews", layout="wide")
st.title("نظام الإنذار المبكر وتحليل المنافسين لتطبيقات الجوال")

# كلمات الشكاوى الحرجة (قائمة واحدة موحدة)
CRITICAL_WORDS = [
    "لا يعمل", "تعطل", "مشكلة", "خطأ", "توقف",
    "crash", "error", "bug", "problem", "not working",
]

FEATURES = [
    "comment_length",
    "exclamation_count",
    "thumbsUpCount",
    "critical_keywords",
    "review_hour",
]


# ------------------------------------------------------------------
# البحث الديناميكي عن التطبيقات
# ------------------------------------------------------------------
def search_apps(app_name):
    return search(app_name, lang="ar", country="ps")


# ------------------------------------------------------------------
# سحب المراجعات
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_reviews(app_id, app_name, count=200):
    result, _ = reviews(
        app_id,
        lang="ar",
        country="ps",
        sort=Sort.NEWEST,
        count=count,
    )
    data = pd.DataFrame(result)
    data["app_name"] = app_name  # العمود المطلوب للمقارنة بين التطبيقات
    return data


# ------------------------------------------------------------------
# تنظيف البيانات وهندسة المتغيرات
# ------------------------------------------------------------------
def count_critical_words(text):
    text = str(text).lower()
    return sum(text.count(word.lower()) for word in CRITICAL_WORDS)


def add_features(data):
    data = data.copy()
    data["content"] = data["content"].fillna("")
    data["comment_length"] = data["content"].str.len()
    data["exclamation_count"] = data["content"].str.count("!")
    data["critical_keywords"] = data["content"].apply(count_critical_words)
    data["at"] = pd.to_datetime(data["at"])
    data["review_hour"] = data["at"].dt.hour
    data["thumbsUpCount"] = data["thumbsUpCount"].fillna(0)
    data["is_critical"] = (data["score"] <= 2).astype(int)
    return data


# ------------------------------------------------------------------
# تدريب النموذجين والمقارنة بينهما
# ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_models(data):
    X = data[FEATURES]
    y = data["is_critical"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(random_state=42),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
            }
        )

    results_df = pd.DataFrame(rows)
    best_name = results_df.loc[results_df["Recall"].idxmax(), "Model"]
    best_model = models[best_name]
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    return results_df, best_name, best_model, cm


# ------------------------------------------------------------------
# الواجهة: اختيار التطبيقات
# ------------------------------------------------------------------
with st.sidebar:
    st.header("اختيار التطبيقات")

    query = st.text_input("ابحث عن تطبيق", value="Talabat")
    if st.button("بحث"):
        try:
            found = search_apps(query)
            st.session_state["search_results"] = [
                f'{a["title"]} → {a["appId"]}' for a in found[:10]
            ]
        except Exception as e:
            st.error(f"فشل البحث: {e}")

    for line in st.session_state.get("search_results", []):
        st.caption(line)

    app_ids_text = st.text_area(
        "معرّفات التطبيقات (appId) - واحد في كل سطر",
        value="com.whatsapp\ncom.facebook.orca",
    )
    reviews_count = st.slider("عدد المراجعات لكل تطبيق", 100, 1000, 200, 100)

app_ids = [a.strip() for a in app_ids_text.splitlines() if a.strip()]
if not app_ids:
    st.info("أدخل معرّف تطبيق واحد على الأقل في الشريط الجانبي.")
    st.stop()

frames = []
for app_id in app_ids:
    try:
        frames.append(fetch_reviews(app_id, app_id.split(".")[-1], reviews_count))
    except Exception as e:
        st.warning(f"تعذر سحب مراجعات {app_id}: {e}")

if not frames:
    st.error("لم يتم سحب أي مراجعات.")
    st.stop()

df = add_features(pd.concat(frames, ignore_index=True))

if df["is_critical"].nunique() < 2:
    st.error("البيانات تحتوي على فئة واحدة فقط، لا يمكن تدريب النموذج. زد عدد المراجعات أو غيّر التطبيقات.")
    st.stop()

# ------------------------------------------------------------------
# نتائج النماذج
# ------------------------------------------------------------------
results_df, best_model_name, best_model, cm = train_models(df)

st.subheader("مقارنة النموذجين")
st.dataframe(results_df)
st.write(f"النموذج الأفضل (الأعلى Recall): **{best_model_name}**")
st.write("مصفوفة الارتباك:")
st.dataframe(pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))

# ------------------------------------------------------------------
# لوحة المقارنة التنافسية
# ------------------------------------------------------------------
average_rating = df["score"].mean()
critical_rate = df["is_critical"].mean() * 100

col1, col2, col3 = st.columns(3)
col1.metric("Average Rating", f"{average_rating:.2f}")
col2.metric("Critical Complaints", f"{critical_rate:.1f}%")
col3.metric("Total Reviews", len(df))

comparison_df = (
    df.groupby("app_name")
    .agg(
        average_rating=("score", "mean"),
        critical_complaints=("is_critical", "mean"),
    )
    .reset_index()
)
comparison_df["critical_complaints"] *= 100

st.subheader("مقارنة التطبيقات")
st.dataframe(comparison_df)

st.subheader("متوسط تقييم التطبيقات")
st.bar_chart(comparison_df.set_index("app_name")["average_rating"])

st.subheader("نسبة الشكاوى الحرجة")
st.bar_chart(comparison_df.set_index("app_name")["critical_complaints"])

# ------------------------------------------------------------------
# التنبؤ بتعليق جديد
# ------------------------------------------------------------------
st.subheader("التنبؤ بتعليق جديد")
with st.form("prediction_form"):
    comment = st.text_area("Enter a new review")
    submitted = st.form_submit_button("Predict")

if submitted:
    if not comment.strip():
        st.warning("اكتب تعليقاً أولاً.")
    else:
        new_data = pd.DataFrame(
            [
                {
                    "comment_length": len(comment),
                    "exclamation_count": comment.count("!"),
                    "thumbsUpCount": 0,
                    "critical_keywords": count_critical_words(comment),
                    "review_hour": datetime.now().hour,
                }
            ]
        )[FEATURES]

        probability = best_model.predict_proba(new_data)[0][1]

        if probability >= 0.5:
            st.error(f"Critical Complaint: {probability:.1%}")
        else:
            st.success(f"Low Critical Risk: {probability:.1%}")

# ------------------------------------------------------------------# ------------------------------------------------------------------
# دمج Gemini مع منع الضغط المتكرر وإعادة المحاولة عند 503
# ------------------------------------------------------------------
import time
import random

st.subheader("التقرير التنفيذي (Gemini)")

# النماذج مرتبة: الأقوى أولاً ثم الأخف (الأخف غالباً أقل ازدحاماً)
MODEL_CANDIDATES = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]


def local_report(comparison_df, results_df, best_model_name):
    """تقرير بديل يُبنى من الأرقام نفسها إن تعذّر Gemini."""
    best = comparison_df.sort_values("average_rating", ascending=False).iloc[0]
    worst = comparison_df.sort_values("critical_complaints", ascending=False).iloc[0]
    lines = [
        "## التقرير التنفيذي (تقرير محلي)",
        f"- أعلى تقييم: **{best['app_name']}** بمتوسط {best['average_rating']:.2f}.",
        f"- أعلى نسبة شكاوى حرجة: **{worst['app_name']}** بنسبة {worst['critical_complaints']:.1f}%.",
        f"- النموذج المعتمد للتنبؤ: {best_model_name} (الأعلى Recall).",
        "",
        "### توصيات",
        f"1. إعطاء أولوية لمراجعة أعطال وشكاوى {worst['app_name']} لأنها الأعلى خطورة.",
        "2. مراقبة الكلمات المتكررة في الشكاوى الحرجة (انهيار، بطء، تسجيل دخول).",
        "3. الرد السريع على المراجعات منخفضة التقييم وتتبّع أثر كل إصدار جديد.",
    ]
    return "\n".join(lines)


@st.cache_data(ttl=3600, show_spinner=False)
def generate_report_text(prompt):
    from google import genai

    client = genai.Client(api_key=GEMINI_API_KEY)
    last_error = None
    for model_name in MODEL_CANDIDATES:
        for attempt in range(3):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                if resp.text and resp.text.strip():
                    return resp.text, model_name
            except Exception as e:
                last_error = e
                msg = str(e)
                if "503" in msg or "UNAVAILABLE" in msg or "429" in msg:
                    time.sleep(2 * (attempt + 1) + random.random())  # انتظار متزايد
                    continue
                break  # 404 أو 403...: النموذج غير صالح، جرّبي التالي
    raise last_error if last_error else RuntimeError("empty response")


if "report" not in st.session_state:
    st.session_state["report"] = None

if st.button("Generate Report", key="generate_report_button"):
    prompt = (
        "أنت محلل منتجات. اكتب تقريراً تنفيذياً موجزاً باللغة العربية "
        "يقارن بين التطبيقات التالية ويحدد أبرز المخاطر وتوصيات التحسين.\n\n"
        f"جدول المقارنة:\n{comparison_df.to_string(index=False)}\n\n"
        f"أفضل نموذج تنبؤ: {best_model_name}\n"
        f"{results_df.to_string(index=False)}"
    )
    with st.spinner("جارٍ إنشاء التقرير، يرجى الانتظار..."):
        try:
            if not GEMINI_API_KEY:
                raise ValueError("no api key")
            text, used = generate_report_text(prompt)
            st.session_state["report"] = text
            st.success(f"تم إنشاء التقرير بواسطة {used}")
        except Exception:
            st.session_state["report"] = local_report(
                comparison_df, results_df, best_model_name
            )
            st.warning(
                "خدمة Gemini مشغولة أو غير متاحة حالياً، "
                "تم إنشاء تقرير محلي بديل. أعيدي المحاولة بعد قليل."
            )

report = st.session_state.get("report")

if report:
    st.markdown("### التقرير التنفيذي")
    st.write(report)

# ------------------------------------------------------------------
# تحميل التقارير والبيانات
# ------------------------------------------------------------------
st.download_button(
    label="Download CSV",
    data=df.to_csv(index=False).encode("utf-8-sig"),
    file_name="reviews.csv",
    mime="text/csv",
)

if report:
    st.download_button(
        label="Download Report",
        data=report,
        file_name="executive_report.txt",
        mime="text/plain",
    )