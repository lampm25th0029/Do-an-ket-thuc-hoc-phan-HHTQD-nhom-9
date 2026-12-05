# -*- coding: utf-8 -*-
"""
Hệ hỗ trợ quyết định chế độ ăn uống dựa trên mức độ béo phì và chế độ sinh hoạt.
Chạy:  streamlit run app.py
"""
import os
import pandas as pd
import streamlit as st

from dss import config as C
from dss.food_data import load_catalog
from dss.nutrition import bmi, bmi_category, build_targets, check_eligibility
from dss.classifier import load_bundle, predict, risk_factors, LABELS_VI
from dss.optimizer import solve_menus, PRESETS, BLOCK_NAMES_VI, filter_foods

st.set_page_config(page_title="Hệ hỗ trợ quyết định dinh dưỡng", page_icon="🥗", layout="wide")
MEMBERS = [
    ("Bùi Lê Minh Nhựt", "25TH0015"),
    ("Phạm Thị Minh Thuyết", "25TH0035"),
    ("Phan Minh Lãm", "25TH0029"),
]
st.markdown("""
<style>
.main-title {font-size:2rem;color:#1E3A8A;font-weight:700;margin-bottom:0.2rem;}
.sub-title {font-size:1rem;color:#4B5563;margin-bottom:1.2rem;}
.disclaimer {background:#FEF3C7;border-left:5px solid #D97706;padding:10px 14px;border-radius:6px;font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_catalog():
    return load_catalog()


@st.cache_resource
def get_models():
    return load_bundle()


catalog = get_catalog()
bundle = get_models()

DEFAULT_PROFILE = {
    "Age": 32, "Gender": "Nam", "Height_cm": 168.0, "Weight": 76.5, "waist": 88.0, "hip": 100.0,
    "activity": "Vận động nhẹ (tập 1-3 ngày/tuần)", "pregnant": False, "condition": False,
    "FCVC": 2, "NCP": 3, "CH2O": 2, "FAF": 1, "TUE": 1,
    "FAVC": "no", "CAEC": "Sometimes", "CALC": "Sometimes", "SMOKE": "no", "SCC": "no",
    "MTRANS": "Public_Transportation", "family_history_with_overweight": "yes",
}
st.session_state.setdefault("profile", None)
st.session_state.setdefault("assessment", None)
st.session_state.setdefault("goal", "Giảm cân")
st.session_state.setdefault("menu_result", None)


def yn(v):
    return "yes" if v == "Có" else "no"


CAEC_OPTS = {"Không bao giờ": "no", "Thỉnh thoảng": "Sometimes", "Thường xuyên": "Frequently", "Luôn luôn": "Always"}
MTRANS_OPTS = {"Xe buýt/tàu điện": "Public_Transportation", "Đi bộ": "Walking", "Ô tô": "Automobile",
               "Xe máy": "Motorbike", "Xe đạp": "Bike"}
FAF_OPTS = {"Không tập": 0, "1–2 ngày/tuần": 1, "3–4 ngày/tuần": 2, "5 ngày trở lên": 3}
TUE_OPTS = {"0–2 giờ/ngày": 0, "3–5 giờ/ngày": 1, "Trên 5 giờ/ngày": 2}
CH2O_OPTS = {"Dưới 1 lít": 1, "1–2 lít": 2, "Trên 2 lít": 3}
FCVC_OPTS = {"Hiếm khi": 1, "Thỉnh thoảng": 2, "Thường xuyên": 3}


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
st.sidebar.title("🥗 Hệ hỗ trợ quyết định")
page = st.sidebar.radio("Chức năng", [
    "1. Đánh giá tình trạng cân nặng",
    "2. Nhu cầu dinh dưỡng & mục tiêu",
    "3. Đề xuất & tối ưu thực đơn",
    "4. Phân tích kịch bản (What-if)",
    "5. Danh mục thực phẩm",
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Đồ án môn Hệ hỗ trợ quyết định – Nhóm 9 (NT25CTH)**")
for name, mssv in MEMBERS:
    st.sidebar.markdown(f"- {name} – {mssv}")
if bundle is None:
    st.sidebar.warning("Chưa có mô hình học máy. Chạy `python -m ml.train_model --data data/obesity.csv` để huấn luyện. "
                       "Các chức năng khác vẫn dùng được.")


# ---------------------------------------------------------
# 1. ĐÁNH GIÁ TÌNH TRẠNG CÂN NẶNG
# ---------------------------------------------------------
if page.startswith("1."):
    st.markdown('<div class="main-title">📊 Đánh giá tình trạng cân nặng</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Nhập thông tin cá nhân và thói quen sinh hoạt. Kết quả là gợi ý tham khảo, không phải chẩn đoán y khoa.</div>', unsafe_allow_html=True)

    p = st.session_state["profile"] or DEFAULT_PROFILE
    with st.form("assess_form"):
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Thông tin nhân trắc")
            age = st.slider("Tuổi", C.AGE_MIN, C.AGE_MAX, p["Age"])
            gender = st.selectbox("Giới tính", ["Nam", "Nữ"], index=0 if p["Gender"] == "Nam" else 1)
            height = st.number_input("Chiều cao (cm)", 120.0, 220.0, float(p["Height_cm"]), 0.5)
            weight = st.number_input("Cân nặng (kg)", 30.0, 200.0, float(p["Weight"]), 0.5)
            waist = st.number_input("Vòng eo (cm)", 50.0, 150.0, float(p["waist"]), 0.5)
            hip = st.number_input("Vòng mông (cm)", 60.0, 160.0, float(p["hip"]), 0.5)
            activity = st.selectbox("Mức độ vận động (dùng để tính nhu cầu năng lượng)",
                                    list(C.ACTIVITY_LEVELS.keys()),
                                    index=list(C.ACTIVITY_LEVELS.keys()).index(p["activity"]))
            pregnant = st.checkbox("Đang mang thai hoặc cho con bú", value=p["pregnant"])
            condition = st.checkbox("Có bệnh lý cần chế độ ăn riêng (tiểu đường, bệnh thận, ...)", value=p["condition"])
        with c2:
            st.subheader("Thói quen sinh hoạt")
            fcvc_lbl = st.radio("Tần suất ăn rau xanh", list(FCVC_OPTS.keys()),
                                index=list(FCVC_OPTS.values()).index(p["FCVC"]), horizontal=True)
            ncp = st.select_slider("Số bữa chính mỗi ngày", [1, 2, 3, 4], value=p["NCP"])
            ch2o_lbl = st.radio("Lượng nước mỗi ngày", list(CH2O_OPTS.keys()),
                                index=list(CH2O_OPTS.values()).index(p["CH2O"]), horizontal=True)
            faf_lbl = st.selectbox("Tần suất vận động thể chất", list(FAF_OPTS.keys()), index=list(FAF_OPTS.values()).index(p["FAF"]))
            tue_lbl = st.selectbox("Thời gian dùng điện thoại/máy tính mỗi ngày", list(TUE_OPTS.keys()), index=list(TUE_OPTS.values()).index(p["TUE"]))
            favc = st.radio("Thường ăn đồ nhiều calo (đồ chiên, fast food, đồ ngọt)?", ["Không", "Có"],
                            index=1 if p["FAVC"] == "yes" else 0, horizontal=True)
            caec_lbl = st.selectbox("Ăn vặt giữa các bữa", list(CAEC_OPTS.keys()), index=list(CAEC_OPTS.values()).index(p["CAEC"]))
            calc_lbl = st.selectbox("Uống rượu bia", list(CAEC_OPTS.keys()), index=list(CAEC_OPTS.values()).index(p["CALC"]))
            smoke = st.radio("Hút thuốc lá?", ["Không", "Có"], index=1 if p["SMOKE"] == "yes" else 0, horizontal=True)
            scc = st.radio("Có theo dõi lượng calo nạp vào?", ["Không", "Có"], index=1 if p["SCC"] == "yes" else 0, horizontal=True)
            mtrans_lbl = st.selectbox("Phương tiện di chuyển chính", list(MTRANS_OPTS.keys()),
                                      index=list(MTRANS_OPTS.values()).index(p["MTRANS"]))
            family = st.radio("Gia đình có người thừa cân/béo phì?", ["Không", "Có"],
                              index=1 if p["family_history_with_overweight"] == "yes" else 0, horizontal=True)
        submitted = st.form_submit_button("Đánh giá", type="primary")

    if submitted:
        st.session_state["profile"] = {
            "Age": age, "Gender": gender, "Height_cm": height, "Weight": weight, "waist": waist, "hip": hip,
            "activity": activity, "pregnant": pregnant, "condition": condition,
            "FCVC": FCVC_OPTS[fcvc_lbl], "NCP": ncp, "CH2O": CH2O_OPTS[ch2o_lbl], "FAF": FAF_OPTS[faf_lbl],
            "TUE": TUE_OPTS[tue_lbl], "FAVC": yn(favc), "CAEC": CAEC_OPTS[caec_lbl], "CALC": CAEC_OPTS[calc_lbl],
            "SMOKE": yn(smoke), "SCC": yn(scc), "MTRANS": MTRANS_OPTS[mtrans_lbl],
            "family_history_with_overweight": yn(family),
        }
        pr = st.session_state["profile"]
        ml_user = {
            "Age": pr["Age"], "Gender": "Male" if gender == "Nam" else "Female",
            "Height": pr["Height_cm"] / 100, "Weight": pr["Weight"],  # dataset UCI dùng chiều cao tính bằng mét
            "FCVC": pr["FCVC"], "NCP": pr["NCP"], "CH2O": pr["CH2O"], "FAF": pr["FAF"], "TUE": pr["TUE"],
            "FAVC": pr["FAVC"], "CAEC": pr["CAEC"], "SMOKE": pr["SMOKE"], "SCC": pr["SCC"],
            "CALC": pr["CALC"], "MTRANS": pr["MTRANS"],
            "family_history_with_overweight": pr["family_history_with_overweight"],
        }
        bmi_val = bmi(pr["Weight"], pr["Height_cm"])
        ml_result = predict(bundle, ml_user) if bundle is not None else None
        st.session_state["assessment"] = {
            "bmi": bmi_val,
            "bmi_cat": bmi_category(bmi_val),
            "whr": pr["waist"] / pr["hip"],
            "ml": ml_result,
            "risks": risk_factors(ml_user),
            "eligible": check_eligibility(pr["Age"], pr["pregnant"], pr["condition"]),
        }

    a = st.session_state["assessment"]
    if a is not None:
        st.markdown("---")
        r1, r2 = st.columns([1, 1.2])
        with r1:
            st.metric("Chỉ số BMI", f"{a['bmi']:.1f} kg/m²")
            st.metric("Tỉ lệ eo/mông (WHR)", f"{a['whr']:.2f}")
            st.markdown(f"**Phân loại theo BMI:** {a['bmi_cat'][0]} — nguy cơ chuyển hóa: `{a['bmi_cat'][1]}`")
        with r2:
            if a["ml"] is None:
                st.info("Chưa có mô hình học máy nên chỉ hiển thị đánh giá theo BMI.")
            else:
                ml = a["ml"]
                st.markdown(f"**Dự đoán của mô hình:** {ml['label_vi']}")
                st.progress(ml["confidence"], text=f"Độ tin cậy: {ml['confidence']*100:.0f}%")
                if ml["label_vi"] != a["bmi_cat"][0] and ml["confidence"] < 0.6:
                    st.caption("Mô hình và BMI không khớp, độ tin cậy thấp: nên xem xét thêm.")
                st.markdown(f"**Chỉ dựa trên thói quen (không dùng chiều cao, cân nặng):** {ml['habits_only_label_vi']} "
                            f"({ml['habits_only_confidence']*100:.0f}%)")
                with st.expander("Xác suất các nhóm"):
                    st.bar_chart(pd.Series(ml["proba"], name="Xác suất"))

        st.markdown("##### Các yếu tố nguy cơ từ thói quen của bạn")
        if a["risks"]:
            for r in a["risks"]:
                st.write(f"- {r}")
        else:
            st.write("- Chưa ghi nhận yếu tố nguy cơ nổi bật từ thói quen.")

        ok, msg = a["eligible"]
        if not ok:
            st.error(msg + " Hệ thống không đề xuất chế độ ăn cho trường hợp này.")
        st.markdown('<div class="disclaimer">⚠️ Kết quả chỉ mang tính tham khảo cho đồ án, không thay thế chẩn đoán của bác sĩ hoặc tư vấn của chuyên gia dinh dưỡng.</div>', unsafe_allow_html=True)

        with st.expander("Mô hình học máy đã được đánh giá như thế nào?"):
            path = os.path.join(C.MODELS_DIR, "metrics_summary.csv")
            if os.path.exists(path):
                st.dataframe(pd.read_csv(path, encoding="utf-8-sig").round(3), hide_index=True)
                st.caption("Bộ dữ liệu có phần lớn bản ghi tổng hợp, nên kết quả chỉ mang tính tham khảo. "
                           "Mô hình có chiều cao, cân nặng gần như tương đương với tính BMI.")
            else:
                st.write("Chưa có kết quả. Hãy chạy script huấn luyện để tạo bảng so sánh.")


# ---------------------------------------------------------
# 2. NHU CẦU DINH DƯỠNG & MỤC TIÊU
# ---------------------------------------------------------
elif page.startswith("2."):
    st.markdown('<div class="main-title">🎯 Nhu cầu dinh dưỡng & mục tiêu</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Ước tính năng lượng theo thông tin cá nhân và mức vận động, rồi đặt mục tiêu duy trì, giảm hoặc tăng cân.</div>', unsafe_allow_html=True)

    if st.session_state["profile"] is None:
        st.warning("Hãy nhập thông tin ở chức năng 1 trước.")
        st.stop()
    pr = st.session_state["profile"]

    goal = st.radio("Chọn mục tiêu", ["Duy trì cân nặng", "Giảm cân", "Tăng cân"],
                    index=["Duy trì cân nặng", "Giảm cân", "Tăng cân"].index(st.session_state["goal"]), horizontal=True)
    st.session_state["goal"] = goal

    ok, msg = check_eligibility(pr["Age"], pr["pregnant"], pr["condition"])
    if not ok:
        st.error(msg)
        st.stop()

    t = build_targets(pr["Gender"], pr["Age"], pr["Height_cm"], pr["Weight"], pr["activity"], goal)
    st.session_state["targets"] = t

    c1, c2, c3 = st.columns(3)
    c1.metric("Năng lượng nghỉ cơ bản (BMR)", f"{t['bmr']} kcal")
    c2.metric("Năng lượng tiêu hao (TDEE)", f"{t['tdee']} kcal")
    c3.metric("Mục tiêu hằng ngày", f"{t['kcal']} kcal")
    if t["floored"]:
        st.warning(f"Mục tiêu giảm cân ban đầu là {t['kcal_raw']} kcal, thấp hơn mức tối thiểu an toàn. "
                   f"Đã nâng lên {t['kcal']} kcal. Nên giảm chậm hơn hoặc chọn duy trì cân nặng.")

    st.markdown("##### Chỉ tiêu đa lượng và vi lượng (mỗi ngày)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Protein", f"{t['protein_min']:.0f}–{t['protein_max']:.0f} g")
    m2.metric("Chất béo", f"{t['fat_min']:.0f}–{t['fat_max']:.0f} g")
    m3.metric("Carbohydrate", f"{t['carb_min']:.0f}–{t['carb_max']:.0f} g")
    m4.metric("Chất xơ tối thiểu", f"{t['fiber_min']} g")
    st.caption(f"Cholesterol tối đa: {t['chol_max']} mg/ngày.")

    with st.expander("Công thức, nguồn tham khảo và giả định"):
        st.markdown(f"""
- **BMR (Mifflin–St Jeor, 1990):** Nam = 10·cân nặng + 6,25·chiều cao(cm) − 5·tuổi + 5; Nữ = … − 161.
- **TDEE = BMR × hệ số vận động** (1,2 / 1,375 / 1,55 / 1,725 theo mức vận động).
- **Mục tiêu:** Duy trì = TDEE; Giảm cân = TDEE − {C.DEFICIT_KCAL} kcal (≈0,45 kg/tuần); Tăng cân = TDEE + {C.SURPLUS_KCAL} kcal.
- **Mức sàn an toàn:** Nam {C.MIN_KCAL['Nam']} kcal, Nữ {C.MIN_KCAL['Nữ']} kcal/ngày (giả định của nhóm).
- **Đa lượng:** protein {int(C.MACRO_PCT['protein'][0]*100)}–{int(C.MACRO_PCT['protein'][1]*100)}%, chất béo {int(C.MACRO_PCT['fat'][0]*100)}–{int(C.MACRO_PCT['fat'][1]*100)}%, carb {int(C.MACRO_PCT['carb'][0]*100)}–{int(C.MACRO_PCT['carb'][1]*100)}% năng lượng (theo khoảng AMDR của WHO/FAO).
- **Chất xơ tối thiểu:** Nam 30 g, Nữ 25 g; **cholesterol** ≤ 300 mg (giả định, có thể điều chỉnh trong `dss/config.py`).
- Nguồn cần ghi vào báo cáo: Mifflin et al. (1990), Am J Clin Nutr; WHO/FAO Energy and Protein Requirements; WHO Fact sheet Obesity and overweight.
""")
    st.info("Mục tiêu được tính riêng cho từng người, không dùng một mức kcal cố định. Chuyển sang mục 3 để đề xuất thực đơn.")


# ---------------------------------------------------------
# 3. ĐỀ XUẤT & TỐI ƯU THỰC ĐƠN
# ---------------------------------------------------------
elif page.startswith("3."):
    st.markdown('<div class="main-title">🍽️ Đề xuất & tối ưu thực đơn</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Hệ thống tìm các thực đơn một ngày đáp ứng mục tiêu, ngân sách và các điều kiện bạn đặt, rồi so sánh các phương án.</div>', unsafe_allow_html=True)

    if st.session_state["profile"] is None or "targets" not in st.session_state:
        st.warning("Hãy nhập thông tin ở chức năng 1 và chọn mục tiêu ở chức năng 2 trước.")
        st.stop()
    ok, msg = check_eligibility(st.session_state["profile"]["Age"], st.session_state["profile"]["pregnant"],
                                st.session_state["profile"]["condition"])
    if not ok:
        st.error(msg)
        st.stop()
    t = st.session_state["targets"]
    st.info(f"Mục tiêu: **{t['goal']}** – {t['kcal']} kcal/ngày, chất xơ ≥ {t['fiber_min']} g, protein {t['protein_min']:.0f}–{t['protein_max']:.0f} g.")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Ràng buộc")
        use_budget = st.checkbox("Giới hạn ngân sách ăn uống", value=True)
        budget = st.number_input("Ngân sách tối đa (VNĐ/ngày)", 20000, 500000, 120000, 10000, disabled=not use_budget)
        groups = sorted(catalog["source_group"].unique())
        excluded_groups = st.multiselect("Nhóm thực phẩm không ăn", groups, placeholder="Ví dụ: Thủy sản và sản phẩm chế biến")
        excluded_foods = st.multiselect("Món cụ thể không ăn", sorted(catalog["food_name"].tolist()))
        avoid_fried = st.checkbox("Loại món chiên/rán (ít lành mạnh)", value=True)
    with right:
        st.subheader("Tùy chọn tối ưu")
        preset = st.selectbox("Ưu tiên", list(PRESETS.keys()), index=2,
                              help="Tiết kiệm: ưu tiên giá thấp. Sát mục tiêu: ưu tiên đúng calories. Cân bằng: kết hợp cả hai.")
        n_alt = st.slider("Số phương án so sánh", 1, 3, 3)
        min_items = st.slider("Số món tối thiểu trong ngày (đa dạng)", 3, 10, C.MIN_ITEMS)
        min_groups = st.slider("Số nhóm thực phẩm tối thiểu", 2, 5, C.MIN_GROUPS)

    if st.button("Tối ưu thực đơn", type="primary"):
        with st.spinner("Đang tìm các phương án thực đơn..."):
            st.session_state["menu_result"] = solve_menus(
                catalog, t, budget=budget if use_budget else None,
                excluded_foods=excluded_foods, excluded_groups=excluded_groups,
                preset=preset, n_alternatives=n_alt, min_items=min_items, min_groups=min_groups,
                avoid_fried=avoid_fried)
            st.session_state["menu_inputs"] = {"budget": budget if use_budget else None}

    res = st.session_state["menu_result"]
    if res is not None:
        st.markdown("---")
        if not res["feasible"]:
            st.error("Không tìm được thực đơn thỏa mãn đồng thời tất cả ràng buộc.")
            d = res["diagnosis"] or {"culprits": [], "min_budget": None}
            budget_now = st.session_state["menu_inputs"]["budget"]
            if budget_now and d["min_budget"] is not None and d["min_budget"] > budget_now:
                st.markdown(f"**Nguyên nhân chính:** ngân sách {budget_now:,} VNĐ/ngày quá thấp.")
                st.markdown(f"**Gợi ý:** nâng ngân sách lên tối thiểu khoảng **{d['min_budget']:,} VNĐ/ngày**, "
                            f"hoặc bỏ bớt nhóm thực phẩm loại trừ, hoặc bật lại món chiên/rán.")
            elif d["culprits"]:
                names = ", ".join(BLOCK_NAMES_VI[b] for b in d["culprits"] if b != "budget") or "ngân sách"
                st.markdown(f"**Nguyên nhân:** các ràng buộc sau đang xung đột: *{names}*.")
                st.markdown("**Gợi ý:** nới lỏng số món/nhóm tối thiểu, bỏ bớt nhóm thực phẩm loại trừ, hoặc thay đổi mục tiêu.")
        else:
            alts = res["alternatives"]
            st.subheader(f"So sánh {len(alts)} phương án")
            cmp_rows = []
            for k, a in enumerate(alts, 1):
                tt = a["totals"]
                cmp_rows.append({
                    "Phương án": f"{k}. {a['preset']}",
                    "Số món": len(a["items"]),
                    "Calories (kcal)": tt["kcal"],
                    "Protein (g)": tt["protein"],
                    "Chất xơ (g)": tt["fiber"],
                    "Chi phí (VNĐ)": int(tt["cost"]),
                    "Lệch mục tiêu (kcal)": int(round(tt["kcal"] - t["kcal"])),
                })
            st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, use_container_width=True)

            tabs = st.tabs([f"Phương án {k}" for k in range(1, len(alts) + 1)])
            for tab, a in zip(tabs, alts):
                with tab:
                    tt = a["totals"]
                    st.markdown(f"**Ưu tiên:** {a['preset']}")
                    df_items = pd.DataFrame([{
                        "Món": it["food"].capitalize(), "Nhóm": it["group"].capitalize(),
                        "Khẩu phần (g)": it["grams"], "Calories": it["kcal"], "Protein (g)": it["protein"],
                        "Chất béo (g)": it["fat"], "Carb (g)": it["carb"], "Xơ (g)": it["fiber"],
                        "Chi phí (VNĐ)": it["cost"],
                    } for it in a["items"]])
                    st.dataframe(df_items, hide_index=True, use_container_width=True)

                    st.markdown("**Mức đáp ứng mục tiêu**")
                    ratio_kcal = min(tt["kcal"] / t["kcal"], 1.0)
                    st.progress(ratio_kcal, text=f"Calories: {tt['kcal']} / {t['kcal']} kcal")
                    st.progress(min(tt["protein"] / t["protein_min"], 1.0),
                                text=f"Protein: {tt['protein']} g (tối thiểu {t['protein_min']:.0f} g)")
                    st.progress(min(tt["fiber"] / t["fiber_min"], 1.0),
                                text=f"Chất xơ: {tt['fiber']} g (tối thiểu {t['fiber_min']} g)")
                    budget_now = st.session_state["menu_inputs"]["budget"]
                    if budget_now:
                        st.progress(min(tt["cost"] / budget_now, 1.0),
                                    text=f"Chi phí: {int(tt['cost']):,} / {budget_now:,} VNĐ")
                    st.metric("Tổng chi phí dự kiến", f"{int(tt['cost']):,} VNĐ/ngày")
            st.caption("Giá trị dinh dưỡng lấy từ bộ dữ liệu thực phẩm. Giá tiền hiện là giá ước tính theo nhóm, cần thay bằng giá thực tế trước khi dùng kết quả.")


# ---------------------------------------------------------
# 4. PHÂN TÍCH KỊCH BẢN (WHAT-IF)
# ---------------------------------------------------------
elif page.startswith("4."):
    st.markdown('<div class="main-title">🔀 Phân tích kịch bản (What-if)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Thay đổi ngân sách, mục tiêu năng lượng hoặc danh sách thực phẩm, rồi xem thực đơn và tính khả thi thay đổi thế nào.</div>', unsafe_allow_html=True)

    if st.session_state["profile"] is None or "targets" not in st.session_state:
        st.warning("Hãy nhập thông tin ở chức năng 1 và chọn mục tiêu ở chức năng 2 trước.")
        st.stop()
    base_t = st.session_state["targets"]

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Kịch bản gốc")
        budget_a = st.number_input("Ngân sách (VNĐ/ngày)", 20000, 500000, 120000, 10000, key="bA")
        adj_a = 0
    with c2:
        st.subheader("Kịch bản thay đổi")
        budget_b = st.number_input("Ngân sách (VNĐ/ngày)", 20000, 500000, 80000, 10000, key="bB")
        adj_b = st.slider("Thay đổi mục tiêu calories (%)", -20, 20, 0, 5)
        excl_b = st.multiselect("Nhóm thực phẩm không dùng trong kịch bản này",
                                sorted(catalog["source_group"].unique()), key="exB")

    def run(budget, adj_pct, excl_groups):
        t = dict(base_t)
        factor = 1 + adj_pct / 100
        t["kcal"] = round(base_t["kcal"] * factor)
        for k in ["protein_min", "protein_max", "fat_min", "fat_max", "carb_min", "carb_max"]:
            t[k] = round(base_t[k] * factor, 1)
        return solve_menus(catalog, t, budget=budget, excluded_groups=excl_groups,
                           preset="Cân bằng", n_alternatives=1)

    if st.button("So sánh hai kịch bản", type="primary"):
        st.session_state["whatif"] = {
            "A": run(budget_a, 0, []),
            "B": run(budget_b, adj_b, excl_b),
            "meta": {"bA": budget_a, "bB": budget_b, "adj": adj_b, "exB": excl_b},
        }

    w = st.session_state.get("whatif")
    if w is not None:
        st.markdown("---")
        rows = []
        for key, label in [("A", "Kịch bản gốc"), ("B", "Kịch bản thay đổi")]:
            r = w[key]
            if r["feasible"]:
                tt = r["alternatives"][0]["totals"]
                rows.append({"Kịch bản": label, "Khả thi": "Có", "Số món": len(r["alternatives"][0]["items"]),
                             "Calories": tt["kcal"], "Protein (g)": tt["protein"], "Chất xơ (g)": tt["fiber"],
                             "Chi phí (VNĐ)": int(tt["cost"])})
            else:
                rows.append({"Kịch bản": label, "Khả thi": "Không", "Số món": None, "Calories": None,
                             "Protein (g)": None, "Chất xơ (g)": None, "Chi phí (VNĐ)": None})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        a, b = w["A"], w["B"]
        if a["feasible"] and b["feasible"]:
            ca, cb = a["alternatives"][0]["totals"]["cost"], b["alternatives"][0]["totals"]["cost"]
            st.markdown(f"Chi phí thay đổi **{int(cb - ca):+,} VNĐ/ngày**. Chế độ thay đổi "
                        f"{'vẫn đáp ứng' if b['feasible'] else 'không đáp ứng'} các yêu cầu dinh dưỡng.")
            chart = pd.DataFrame({"Kịch bản": ["Gốc", "Thay đổi"],
                                  "Chi phí (VNĐ)": [ca, cb]}).set_index("Kịch bản")
            st.bar_chart(chart)
            set_a = {it["food"] for it in a["alternatives"][0]["items"]}
            set_b = {it["food"] for it in b["alternatives"][0]["items"]}
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Món bị bỏ đi**")
                st.write(sorted(x.capitalize() for x in set_a - set_b) or "Không có")
            with c2:
                st.markdown("**Món mới thêm**")
                st.write(sorted(x.capitalize() for x in set_b - set_a) or "Không có")
        else:
            st.warning("Ít nhất một kịch bản không có thực đơn khả thi. Chuyển sang chức năng 3 để xem chẩn đoán chi tiết hoặc điều chỉnh ngân sách.")
            for key, label in [("A", "gốc"), ("B", "thay đổi")]:
                d = w[key]["diagnosis"]
                if d and d["min_budget"] is not None:
                    st.write(f"Kịch bản {label}: ngân sách tối thiểu khả thi khoảng {d['min_budget']:,} VNĐ/ngày.")


# ---------------------------------------------------------
# 5. DANH MỤC THỰC PHẨM
# ---------------------------------------------------------
elif page.startswith("5."):
    st.markdown('<div class="main-title">🥗 Danh mục thực phẩm</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Giá trị dinh dưỡng trên 100 g phần ăn được. Cột giá là ước tính, cần thay bằng giá thực tế.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    kw = c1.text_input("Tìm tên món")
    grp = c2.selectbox("Nhóm", ["Tất cả"] + sorted(catalog["source_group"].unique()))
    df = catalog.copy()
    if kw:
        df = df[df["food_name"].str.contains(kw.lower(), case=False)]
    if grp != "Tất cả":
        df = df[df["source_group"] == grp]
    show = df[["food_name", "source_group", "calories", "protein", "fat", "carbohydrates", "fiber", "cholesterol", "price_vnd_per_100g"]].rename(columns={
        "food_name": "Tên món", "source_group": "Nhóm gốc", "calories": "Calories (kcal)", "protein": "Protein (g)",
        "fat": "Chất béo (g)", "carbohydrates": "Carb (g)", "fiber": "Chất xơ (g)", "cholesterol": "Cholesterol (mg)",
        "price_vnd_per_100g": "Giá ước tính (VNĐ/100g)"})
    st.write(f"Số món: **{len(show)}**")
    st.dataframe(show, hide_index=True, use_container_width=True, height=500)
