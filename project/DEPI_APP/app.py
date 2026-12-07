import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="تسعير السيارات المستعملة في مصر", page_icon="🚗", layout="wide")

# Basic RTL-friendly styling
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stMetricValue"] { font-size: 1.5rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    return joblib.load("car_price_model.joblib")

artifacts = load_artifacts()
model = artifacts["model"]
imputer = artifacts["imputer"]
ohe = artifacts["ohe"]
scaler = artifacts["scaler"]
cat_cols = artifacts["cat_cols"]
num_cols = artifacts["num_cols"]
feature_columns = artifacts["feature_columns"]

def predict_prices(df_input):
    data = df_input.copy()
    data[["Mileage_Km"]] = imputer.transform(data[["Mileage_Km"]])
    enc_df = pd.DataFrame(
        ohe.transform(data[cat_cols]),
        columns=ohe.get_feature_names_out(cat_cols),
        index=data.index
    )
    ready_df = pd.concat([data.drop(columns=cat_cols), enc_df], axis=1)
    ready_df[num_cols] = scaler.transform(ready_df[num_cols])
    ready_df = ready_df[feature_columns]
    log_preds = np.clip(model.predict(ready_df), 0, 20)
    return np.expm1(log_preds)

@st.cache_data
def load_market_data():
    df = pd.read_csv("cars_clean.csv")
    df["Predicted_Price"] = predict_prices(df.drop(columns=["Price_EGP"]))
    # Negative percentage means listed price is cheaper than AI fair value (good deal)
    df["Deal_Diff_Pct"] = ((df["Price_EGP"] - df["Predicted_Price"]) / df["Predicted_Price"]) * 100
    return df

df_market = load_market_data()

st.title("🚗 منصة تسعير وتحليل سوق السيارات المستعملة في مصر")
st.caption("مدعوم بنموذج تعلم آلي مُدرّب على أكثر من 21,900 إعلان فعلي من السوق المصري")

tab1, tab2, tab3 = st.tabs([
    "💰 قدّر السعر وقيّم الصفقة",
    "🎯 اقترحلي عربية",
    "📊 السوق ومقارنة العربيات"
])

# ==========================================
# TAB 1: Price Estimator & Deal Evaluator
# ==========================================
with tab1:
    st.subheader("احسب السعر العادل وقارنه بسعر الإعلان")

    makes = sorted(ohe.categories_[0])
    all_models = sorted(ohe.categories_[1])
    colors = sorted(ohe.categories_[2])

    c1, c2, c3 = st.columns(3)
    with c1:
        selected_make = st.selectbox("الماركة (Make)", makes, index=makes.index("Nissan") if "Nissan" in makes else 0)
        filtered_models = [m for m in all_models if m.startswith(selected_make + " ")]
        selected_model = st.selectbox("الموديل (Model)", filtered_models if filtered_models else all_models)
    with c2:
        year = st.number_input("سنة الصنع (Year)", min_value=1970, max_value=2026, value=2021, step=1)
        mileage = st.number_input("عداد الكيلومترات (Km)", min_value=0, max_value=1000000, value=75000, step=5000)
    with c3:
        selected_color = st.selectbox("اللون (Color)", colors, index=colors.index("Black") if "Black" in colors else 0)
        asking_price = st.number_input("سعر الإعلان المعروض عليك (اختياري لتقييم الصفقة)", min_value=0, value=0, step=10000)

    st.markdown("**الكماليات المتوفرة:**")
    f1, f2, f3, f4 = st.columns(4)
    auto_trans = f1.checkbox("فتيس أوتوماتيك", value=True)
    ac = f2.checkbox("تكييف", value=True)
    power_steering = f3.checkbox("باور ستيرينج", value=True)
    remote = f4.checkbox("ريموت كنترول", value=True)

    if st.button("احسب السعر وقيّم الصفقة", type="primary", use_container_width=True):
        car_df = pd.DataFrame([{
            "Color": selected_color,
            "Make": selected_make,
            "Model": selected_model,
            "Automatic Transmission": int(auto_trans),
            "Air Conditioner": int(ac),
            "Power Steering": int(power_steering),
            "Remote Control": int(remote),
            "Year": year,
            "Mileage_Km": float(mileage)
        }])

        fair_price = predict_prices(car_df)[0]
        low_range = fair_price * 0.90
        high_range = fair_price * 1.10

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("السعر العادل المتوقع", f"{fair_price:,.0f} ج.م")
        m2.metric("نطاق التفاوض العادل (±10%)", f"{low_range:,.0f} - {high_range:,.0f}")

        if asking_price > 0:
            diff_pct = ((asking_price - fair_price) / fair_price) * 100
            if diff_pct <= -8:
                m3.metric("تقييم الصفقة", "صفقة لقطة 🟢", f"{diff_pct:.1f}% عن السوق", delta_color="inverse")
            elif diff_pct <= 8:
                m3.metric("تقييم الصفقة", "سعر عادل 🟡", f"{diff_pct:+.1f}% عن السوق", delta_color="off")
            else:
                m3.metric("تقييم الصفقة", "سعر مرتفع 🔴", f"+{diff_pct:.1f}% أعلى من السوق", delta_color="inverse")
        else:
            m3.metric("تقييم الصفقة", "أدخل سعر الإعلان", "لمقارنته بالسعر العادل")

        # AI Price Breakdown & 3-Year Depreciation Simulator
        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### 🔍 تحليل عوامل التسعير")
            median_km = float(imputer.statistics_[0])
            if mileage < median_km * 0.7:
                st.write(f"🟢 **العداد قليل ({mileage:,.0f} كم):** أقل من متوسط السوق ({median_km:,.0f} كم)، مما يرفع قيمة السيارة.")
            elif mileage > median_km * 1.3:
                st.write(f"🟠 **العداد مرتفع ({mileage:,.0f} كم):** أعلى من متوسط السوق ({median_km:,.0f} كم)، مما يضغط على السعر.")
            else:
                st.write(f"🟡 **العداد متوسط ({mileage:,.0f} كم):** قريب من معدل الاستهلاك الطبيعي في السوق.")

            if auto_trans:
                st.write("🟢 **فتيس أوتوماتيك:** يضيف قيمة إعادة بيع أعلى في السوق المصري.")
            else:
                st.write("ℹ️ **فتيس مانيوال:** شريحته السعرية أقل من الفئة الأوتوماتيك لنفس الموديل.")

            if selected_model not in df_market["Model"].values:
                st.write("ℹ️ **موديل نادر في الإعلانات:** تم تقدير السعر بناءً على وزن الماركة وسنة الصنع.")

        with col_right:
            st.markdown("#### 📉 محاكي الإهلاك المستقبلي (بعد 3 سنوات)")
            sim_rows = []
            for yr_offset in range(4):
                sim_car = car_df.copy()
                sim_car["Year"] = max(1970, year - yr_offset)
                sim_car["Mileage_Km"] = mileage + (yr_offset * 20000)
                sim_price = predict_prices(sim_car)[0]
                label = "الآن" if yr_offset == 0 else f"بعد {yr_offset} سنة"
                sim_rows.append({"الفترة": label, "السعر التقديري (ج.م)": round(sim_price)})

            sim_df = pd.DataFrame(sim_rows).set_index("الفترة")
            st.line_chart(sim_df)
            st.caption("محاكاة بافتراض استخدام 20,000 كم سنوياً وتقادم الموديل بنفس أسعار السوق الحالية.")

# ==========================================
# TAB 2: Smart Car Recommender
# ==========================================
with tab2:
    st.subheader("مش عارف تشتري إيه؟ حدد ميزانيتك ونرشحلك أفضل 5 عربيات في السوق")

    r1, r2 = st.columns(2)
    with r1:
        budget = st.slider(
            "نطاق الميزانية (جنيه مصري)",
            min_value=50000,
            max_value=4000000,
            value=(350000, 850000),
            step=25000
        )
        pref_makes = st.multiselect("الماركة المفضلة (سيبها فاضية = أي ماركة)", sorted(df_market["Make"].unique()))

    with r2:
        min_year = st.slider("أقدم سنة صنع", min_value=1990, max_value=2026, value=2016)
        max_km = st.slider("أقصى كيلومترات", min_value=0, max_value=500000, value=160000, step=10000)

    r3, r4 = st.columns(2)
    with r3:
        trans_choice = st.radio("نوع الفتيس", ["الكل", "أوتوماتيك فقط", "مانيوال فقط"], horizontal=True)
    with r4:
        sort_choice = st.radio(
            "رتّب الترشيحات حسب",
            ["أحسن قيمة مقابل السعر (لقطة)", "الأحدث موديلاً", "أقل كيلومترات"],
            horizontal=True
        )

    filtered = df_market[
        (df_market["Price_EGP"] >= budget[0]) &
        (df_market["Price_EGP"] <= budget[1]) &
        (df_market["Year"] >= min_year) &
        (df_market["Mileage_Km"].fillna(126000) <= max_km)
    ].copy()

    if pref_makes:
        filtered = filtered[filtered["Make"].isin(pref_makes)]
    if trans_choice == "أوتوماتيك فقط":
        filtered = filtered[filtered["Automatic Transmission"] == 1]
    elif trans_choice == "مانيوال فقط":
        filtered = filtered[filtered["Automatic Transmission"] == 0]

    # Filter out obvious listing typos (e.g., listed at 10% of actual value)
    filtered = filtered[filtered["Deal_Diff_Pct"] >= -45]

    if sort_choice == "أحسن قيمة مقابل السعر (لقطة)":
        filtered = filtered.sort_values(by="Deal_Diff_Pct", ascending=True)
    elif sort_choice == "الأحدث موديلاً":
        filtered = filtered.sort_values(by=["Year", "Deal_Diff_Pct"], ascending=[False, True])
    else:
        filtered = filtered.sort_values(by="Mileage_Km", ascending=True)

    top_cars = filtered.head(5)

    if top_cars.empty:
        st.warning("مفيش عربيات مطابقة للفلاتر دي حالياً.. جرّب توسّع نطاق الميزانية أو سنة الصنع.")
    else:
        st.write(f"تم العثور على **{len(filtered):,}** إعلان مطابق — إليك أفضل 5 ترشيحات:")
        for idx, (_, row) in enumerate(top_cars.iterrows(), start=1):
            with st.container(border=True):
                col_a, col_b, col_c, col_d = st.columns([2.2, 1.3, 1.3, 1.2])
                trans_label = "أوتوماتيك" if row["Automatic Transmission"] == 1 else "مانيوال"
                col_a.markdown(f"### #{idx} {row['Model']} ({int(row['Year'])})")
                col_a.caption(f"اللون: {row['Color']} | الفتيس: {trans_label}")

                col_b.metric("سعر الإعلان", f"{row['Price_EGP']:,.0f} ج.م")
                km_text = f"{row['Mileage_Km']:,.0f} كم" if pd.notnull(row["Mileage_Km"]) else "غير محدد"
                col_c.metric("الكيلومترات", km_text)

                diff = row["Deal_Diff_Pct"]
                badge = f"{diff:.0f}% عن المتوقع" if diff < 0 else f"+{diff:.0f}% عن المتوقع"
                col_d.metric("تقييم السعر", f"{row['Predicted_Price']:,.0f} ج.م", badge, delta_color="inverse")

# ==========================================
# TAB 3: Market Insights & Head-to-Head
# ==========================================
with tab3:
    st.subheader("نظرة عامة على السوق المصري ومقارنة الموديلات")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("إجمالي الإعلانات المحللة", f"{len(df_market):,}")
    k2.metric("متوسط السعر (الوسيط)", f"{df_market['Price_EGP'].median():,.0f} ج.م")
    k3.metric("متوسط الكيلومترات", f"{df_market['Mileage_Km'].median():,.0f} كم")
    k4.metric("أكثر ماركة انتشاراً", df_market["Make"].value_counts().idxmax())

    st.divider()
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("#### أكثر 10 ماركات معروضة للبيع")
        top_makes = df_market["Make"].value_counts().head(10)
        st.bar_chart(top_makes)

    with ch2:
        st.markdown("#### تطور متوسط الأسعار حسب سنة الصنع (2010 - 2026)")
        yearly_price = df_market[df_market["Year"] >= 2010].groupby("Year")["Price_EGP"].median()
        st.line_chart(yearly_price)

    st.divider()
    st.subheader("⚔️ مقارنة عربية بعربية (Head-to-Head)")
    popular_models = df_market["Model"].value_counts()
    comp_models = sorted(popular_models[popular_models >= 5].index)

    cmp1, cmp2 = st.columns(2)
    with cmp1:
        car_a = st.selectbox("السيارة الأولى", comp_models, index=comp_models.index("Nissan Sunny") if "Nissan Sunny" in comp_models else 0)
    with cmp2:
        car_b = st.selectbox("السيارة الثانية", comp_models, index=comp_models.index("Hyundai Elantra") if "Hyundai Elantra" in comp_models else 1)

    df_a = df_market[df_market["Model"] == car_a]
    df_b = df_market[df_market["Model"] == car_b]

    comp_table = pd.DataFrame({
        "وجه المقارنة": [
            "عدد الإعلانات المتاحة",
            "متوسط السعر في السوق (الوسيط)",
            "متوسط السعر العادل (توقع النموذج)",
            "متوسط سنة الصنع",
            "متوسط الكيلومترات",
            "نسبة توافر الفتيس الأوتوماتيك"
        ],
        car_a: [
            f"{len(df_a)} إعلان",
            f"{df_a['Price_EGP'].median():,.0f} ج.م",
            f"{df_a['Predicted_Price'].median():,.0f} ج.م",
            f"{int(df_a['Year'].median())}",
            f"{df_a['Mileage_Km'].median():,.0f} كم",
            f"{df_a['Automatic Transmission'].mean() * 100:.0f}%"
        ],
        car_b: [
            f"{len(df_b)} إعلان",
            f"{df_b['Price_EGP'].median():,.0f} ج.م",
            f"{df_b['Predicted_Price'].median():,.0f} ج.م",
            f"{int(df_b['Year'].median())}",
            f"{df_b['Mileage_Km'].median():,.0f} كم",
            f"{df_b['Automatic Transmission'].mean() * 100:.0f}%"
        ]
    })
    st.table(comp_table)