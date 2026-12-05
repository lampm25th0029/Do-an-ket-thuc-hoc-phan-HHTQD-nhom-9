# -*- coding: utf-8 -*-
"""
Bài toán tối ưu thực đơn 1 ngày (Integer Linear Programming, PuLP + CBC).

Biến quyết định (đơn vị: bước 5 g):
    x_i  : số bước 5 g của món i (số nguyên) -> khối lượng = 5 * x_i gam
    y_i  : 1 nếu chọn món i, 0 nếu không (nhị phân)
Nhờ x_i là số nguyên theo bước 5 g, tổng dinh dưỡng trong bài toán
khớp chính xác với thực đơn hiển thị (không còn sai số làm tròn).

Ràng buộc:
    - năng lượng trong [mục tiêu*(1-tol), mục tiêu*(1+tol)]
    - protein, chất béo, carb trong khoảng gam tính từ % năng lượng
    - chất xơ >= tối thiểu; cholesterol <= tối đa
    - tổng chi phí <= ngân sách (nếu có)
    - đa dạng: tối thiểu số món và số nhóm thực phẩm
    - loại trừ món/nhóm người dùng không ăn, loại món chiên/rán (tùy chọn)
Hàm mục tiêu: w_cost * chi_phí/1000 + w_dev * |năng_lượng - mục_tiêu|/10
Nếu vô nghiệm: chẩn đoán bằng cách bỏ từng nhóm ràng buộc và tính ngân sách tối thiểu.
"""
import numpy as np
import pulp
from . import config as C

STEP_G = 5                   # khối lượng được chọn theo bước 5 g
K = STEP_G / 100.0           # 1 bước = 5 g = 0,05 lần giá trị trên 100 g

MAX_G = 300                  # tối đa 300 g mỗi món
SPICE_MAX_G = 15             # gia vị/nước chấm tối đa 15 g mỗi món
DRINK_MAX_G = 200            # nước giải khát tối đa 200 g mỗi món
MIN_G_IF_CHOSEN = 25         # nếu đã chọn thì tối thiểu 25 g

# Tổng khối lượng tối đa mỗi nhóm trong 1 ngày (gam)
GROUP_MAX_G = {"Đồ ngọt & chế biến sẵn": 100}

# (trọng số chi phí, trọng số lệch calories)
PRESETS = {
    "Tiết kiệm chi phí": (1.0, 0.3),
    "Sát mục tiêu calories": (0.2, 1.0),
    "Cân bằng": (0.5, 0.6),
}

BLOCKS = ["energy", "macro", "fiber", "cholesterol", "budget", "diversity"]
BLOCK_NAMES_VI = {
    "energy": "năng lượng mục tiêu",
    "macro": "tỉ lệ đạm/béo/carb",
    "fiber": "chất xơ tối thiểu",
    "cholesterol": "cholesterol tối đa",
    "budget": "ngân sách",
    "diversity": "đa dạng món/nhóm",
}


def filter_foods(catalog, excluded_foods=(), excluded_groups=(), avoid_fried=False):
    mask = ~catalog["food_name"].isin(list(excluded_foods)) & ~catalog["source_group"].isin(list(excluded_groups))
    if avoid_fried:
        for kw in C.AVOID_KEYWORDS:
            mask &= ~catalog["food_name"].str.contains(kw, case=False, regex=False)
    return catalog[mask].reset_index(drop=True)


def _item_caps_units(df):
    """Số bước 5 g tối đa cho từng món."""
    sg = df["source_group"].str.lower()
    caps_g = np.full(len(df), MAX_G, dtype=float)
    caps_g[sg.str.startswith("gia vị").values] = SPICE_MAX_G
    caps_g[sg.str.startswith("nước giải khát").values] = DRINK_MAX_G
    return (caps_g // STEP_G).astype(int)


def _solve(df, t, budget, min_items, min_groups, weights, skip=(), no_goods=(), time_limit=20):
    n = len(df)
    # Giá trị dinh dưỡng và giá của 1 bước 5 g
    kcal = df["calories"].values * K
    prot = df["protein"].values * K
    fat = df["fat"].values * K
    carb = df["carbohydrates"].values * K
    fib = df["fiber"].values * K
    chol = df["cholesterol"].values * K
    price = df["price_vnd_per_100g"].values * K
    caps = _item_caps_units(df)
    min_units = MIN_G_IF_CHOSEN // STEP_G

    prob = pulp.LpProblem("menu", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y_{i}", cat="Binary") for i in range(n)]
    x = [pulp.LpVariable(f"x_{i}", lowBound=0, upBound=int(caps[i]), cat="Integer") for i in range(n)]
    for i in range(n):
        prob += x[i] <= int(caps[i]) * y[i]
        prob += x[i] >= min_units * y[i]

    E = pulp.lpSum(kcal[i] * x[i] for i in range(n))
    COST = pulp.lpSum(price[i] * x[i] for i in range(n))
    dp = pulp.LpVariable("dev_pos", lowBound=0)
    dm = pulp.LpVariable("dev_neg", lowBound=0)
    prob += E - t["kcal"] == dp - dm

    if "energy" not in skip:
        tol = C.ENERGY_TOLERANCE
        prob += E >= t["kcal"] * (1 - tol)
        prob += E <= t["kcal"] * (1 + tol)

    if "macro" not in skip:
        P = pulp.lpSum(prot[i] * x[i] for i in range(n))
        F = pulp.lpSum(fat[i] * x[i] for i in range(n))
        Cb = pulp.lpSum(carb[i] * x[i] for i in range(n))
        prob += P >= t["protein_min"]
        prob += P <= t["protein_max"]
        prob += F >= t["fat_min"]
        prob += F <= t["fat_max"]
        prob += Cb >= t["carb_min"]
        prob += Cb <= t["carb_max"]

    if "fiber" not in skip:
        prob += pulp.lpSum(fib[i] * x[i] for i in range(n)) >= t["fiber_min"]

    if "cholesterol" not in skip:
        prob += pulp.lpSum(chol[i] * x[i] for i in range(n)) <= t["chol_max"]

    if budget is not None and "budget" not in skip:
        prob += COST <= budget

    for g, cap_g in GROUP_MAX_G.items():
        idx = df.index[df["category"] == g].tolist()
        if idx:
            prob += pulp.lpSum(x[i] for i in idx) <= cap_g / STEP_G

    if "diversity" not in skip:
        prob += pulp.lpSum(y) >= min_items
        groups = sorted(df["category"].unique())
        zs = []
        for gi, g in enumerate(groups):
            z = pulp.LpVariable(f"z_{gi}", cat="Binary")
            idx = df.index[df["category"] == g].tolist()
            prob += pulp.lpSum(y[i] for i in idx) >= z
            zs.append(z)
        prob += pulp.lpSum(zs) >= min(min_groups, len(groups))

    # Loại các phương án đã tìm (no-good cut) để ra phương án khác
    for S in no_goods:
        Sset = set(S)
        prob += (pulp.lpSum(y[i] for i in S)
                 - pulp.lpSum(y[i] for i in range(n) if i not in Sset)) <= len(S) - 1

    w_cost, w_dev = weights
    prob += w_cost * COST / 1000 + w_dev * (dp + dm) / 10

    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    if pulp.LpStatus[prob.status] != "Optimal":
        return None

    chosen = [i for i in range(n)
              if y[i].value() is not None and y[i].value() > 0.5 and x[i].value() > 0.5]

    items = []
    totals = {"kcal": 0.0, "protein": 0.0, "fat": 0.0, "carb": 0.0, "fiber": 0.0, "chol": 0.0, "cost": 0.0}
    for i in chosen:
        grams = int(round(x[i].value())) * STEP_G
        f = grams / 100
        row = df.iloc[i]
        item = {
            "index": i,
            "food": row["food_name"],
            "group": row["category"],
            "grams": grams,
            "kcal": round(row["calories"] * f),
            "protein": round(row["protein"] * f, 1),
            "fat": round(row["fat"] * f, 1),
            "carb": round(row["carbohydrates"] * f, 1),
            "fiber": round(row["fiber"] * f, 1),
            "chol": round(row["cholesterol"] * f, 1),
            "cost": round(row["price_vnd_per_100g"] * f),
        }
        items.append(item)
        # Cộng tổng từ giá trị chưa làm tròn để khớp đúng ràng buộc
        totals["kcal"] += row["calories"] * f
        totals["protein"] += row["protein"] * f
        totals["fat"] += row["fat"] * f
        totals["carb"] += row["carbohydrates"] * f
        totals["fiber"] += row["fiber"] * f
        totals["chol"] += row["cholesterol"] * f
        totals["cost"] += row["price_vnd_per_100g"] * f

    totals = {k: round(v, 1) for k, v in totals.items()}
    return {
        "items": items,
        "totals": totals,
        "indices": chosen,
        "cost_objective": pulp.value(COST),
    }


def _diagnose(df, t, budget, min_items, min_groups, weights):
    """Bỏ từng nhóm ràng buộc để tìm nhóm gây vô nghiệm, và tính ngân sách tối thiểu."""
    culprits = []
    for block in BLOCKS:
        if block == "budget" and budget is None:
            continue
        if _solve(df, t, budget, min_items, min_groups, weights, skip=(block,)) is not None:
            culprits.append(block)
    cheapest = _solve(df, t, None, min_items, min_groups, (1.0, 0.0))
    min_budget = None
    if cheapest is not None:
        min_budget = int(np.ceil(cheapest["totals"]["cost"] / 1000) * 1000)
    return {"culprits": culprits, "min_budget": min_budget}


def solve_menus(catalog, targets, budget=None, excluded_foods=(), excluded_groups=(),
                preset="Cân bằng", n_alternatives=3, min_items=C.MIN_ITEMS, min_groups=C.MIN_GROUPS,
                avoid_fried=True):
    """Trả về tối đa n phương án thực đơn khác nhau, hoặc chẩn đoán nếu vô nghiệm."""
    df = filter_foods(catalog, excluded_foods, excluded_groups, avoid_fried)
    min_groups = min(min_groups, df["category"].nunique())
    if len(df) < min_items:
        return {"feasible": False, "alternatives": [], "diagnosis": {"culprits": ["diversity"], "min_budget": None}}

    # Phương án đầu theo preset người dùng chọn, các phương án sau theo preset khác
    order = [preset] + [p for p in PRESETS if p != preset]
    alternatives, goods = [], []
    for name in order[:n_alternatives]:
        sol = _solve(df, targets, budget, min_items, min_groups, PRESETS[name], no_goods=goods)
        if sol is None:
            continue
        sol["preset"] = name
        alternatives.append(sol)
        goods.append(sol["indices"])

    if alternatives:
        return {"feasible": True, "alternatives": alternatives, "diagnosis": None}

    diag = _diagnose(df, targets, budget, min_items, min_groups, PRESETS[preset])
    return {"feasible": False, "alternatives": [], "diagnosis": diag}