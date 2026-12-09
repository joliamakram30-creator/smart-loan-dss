"""Smart Loan Approval DSS - Streamlit interface. Run: streamlit run app.py"""
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from ahp import DEFAULT_JUDGMENTS, ahp_weighted_sum, run_ahp
from topsis import apply_eligibility, run_topsis
import ui

COLS = ["Applicant", "Income", "Loan_Amount", "Term_Months", "Existing_Debt_Pay"]
CRIT = ["Income", "Repayment_Ability", "Loan_Amount", "Existing_Debt"]
SCALE = [f"1/{k}" for k in range(9, 1, -1)] + [str(k) for k in range(1, 10)]


def installment(loan, months, rate):
    r = rate / 1200
    pay = loan / months if r == 0 else loan * r / (1 - (1 + r) ** -months)
    return float(np.round(pay / 10) * 10)


def band(x, limits):  # 5 for the first (best) band, down to 1
    return 5 - sum(x > t for t in limits)


def build(d, rate):
    d = d.copy()
    d["New_Installment"] = [installment(l, t, rate) for l, t in zip(d.Loan_Amount, d.Term_Months)]
    d["Repayment_Ratio"] = (d.New_Installment / d.Income * 100).round(1)
    d["Existing_Debt_Ratio"] = (d.Existing_Debt_Pay / d.Income * 100).round(1)
    raw = d[["Applicant", "Income", "Repayment_Ratio", "Loan_Amount", "Existing_Debt_Ratio"]]
    scores = pd.DataFrame({
        "Applicant": d.Applicant,
        "Income": d.Income.map(lambda x: 1 + sum(x >= t for t in (8000, 15000, 25000, 40000))),
        "Repayment_Ability": d.Repayment_Ratio.map(lambda x: band(x, (10, 20, 30, 40))),
        "Loan_Amount": d.Loan_Amount.map(lambda x: band(x, (50000, 100000, 200000, 350000))),
        "Existing_Debt": d.Existing_Debt_Ratio.map(lambda x: band(x, (10, 20, 30, 40))),
    })
    return d, raw, scores


def check(d):
    errors = []
    if len(d) < 2:
        errors.append("Enter at least 2 applicants.")
    if d.isna().any().any() or (d.Applicant.astype(str).str.strip() == "").any():
        errors.append("Fill in every field.")
    elif d.Applicant.duplicated().any():
        errors.append("Applicant names must be unique.")
    elif (d[["Income", "Loan_Amount", "Term_Months"]] <= 0).any().any() or (d.Existing_Debt_Pay < 0).any():
        errors.append("Income, loan and term must be above 0; debt cannot be negative.")
    return errors


def chart(df, x, y, title, **kw):
    fig = px.bar(df, x=x, y=y, title=title, **kw)
    st.plotly_chart(fig, width="stretch")


st.set_page_config(page_title="Smart Loan Approval DSS", page_icon="🏦", layout="wide")
ui.setup()  # design system, floating background, plotly theme
if "data" not in st.session_state:
    st.session_state.data = pd.read_csv(Path(__file__).parent / "applicants_inputs.csv")[COLS]
    st.session_state.version = 0

with st.sidebar:
    st.header("Settings")
    rate = st.number_input("Annual interest rate (%)", 0.0, 100.0, 27.0, 0.5)
    max_ratio = st.number_input("Max installment / income (%)", 1.0, 100.0, 40.0, 1.0)
    basis = st.radio("Final recommendation follows", ["TOPSIS", "AHP"])

st.title("🏦 Smart Loan Approval DSS")
home, inputs, weights_tab, results, battle_tab, final = st.tabs(
    ["Home", "Loan Applications", "Criteria Weights", "Results", "🏆 Battle of Alternatives", "Final Recommendation"])

with home:
    st.subheader("System introduction")
    st.write("This system helps a CIB loan manager rank personal loan applicants fairly and quickly. "
             "AHP derives the criteria weights and scores applicants on 1-5 bands. TOPSIS ranks them "
             "on real values by their closeness to the ideal applicant.")
    ui.home_cards()
    st.info("Sample data is illustrative. The output supports the manager's decision and does not replace it.")

with inputs:
    st.caption("Edit any cell, or select a row to delete it. Amounts are in EGP.")
    edited = st.data_editor(st.session_state.data, num_rows="dynamic", width="stretch",
                            hide_index=True, key=f"editor_{st.session_state.version}")
    with st.form("new", clear_on_submit=True):
        st.subheader("New loan application")
        c = st.columns(5)
        row = [c[0].text_input("Applicant name"),
               c[1].number_input("Monthly income", 1, value=20000, step=1000),
               c[2].number_input("Loan amount", 1, value=100000, step=5000),
               c[3].number_input("Term (months)", 1, 120, 60),
               c[4].number_input("Existing monthly debt", 0, value=0, step=500)]
        if st.form_submit_button("Add application"):
            name = row[0].strip()
            if not name or name in edited.Applicant.astype(str).tolist():
                st.error("Enter a new, unique applicant name.")
            else:
                row[0] = name
                st.session_state.data = pd.concat(
                    [edited, pd.DataFrame([row], columns=COLS)], ignore_index=True)
                st.session_state.version += 1
                st.rerun()
    if st.button("Restore sample data"):
        del st.session_state.data
        st.session_state.version += 1
        st.rerun()

with weights_tab:
    st.caption("A value above 1 favours the first criterion; a fraction favours the second.")
    judgments = {}
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    card_cols = st.columns(2)
    for k, (i, j) in enumerate(pairs):
        with card_cols[k % 2].container(border=True, key=f"wcard_{k}"):
            v = st.select_slider(f"{CRIT[i]} vs {CRIT[j]}", SCALE,
                                 str(DEFAULT_JUDGMENTS[(i, j)]), key=f"j_{k}")
        judgments[(i, j)] = float(Fraction(v))
    ahp = run_ahp(judgments, CRIT)
    w = ahp["weights"]
    st.metric("Consistency ratio (CR)", f"{ahp['CR']:.4f}")
    if ahp["consistent"]:
        st.success("Judgments are consistent (CR < 0.10).")
    else:
        st.error("Judgments are inconsistent (CR ≥ 0.10). Revise the comparisons.")
    st.dataframe(ahp["matrix"].round(3), width="stretch")
    chart(w.rename_axis("Criterion").reset_index(), "Criterion", "Weight", "Criteria weights", text_auto=".3f")

errors = check(edited)
if errors:
    for tab in (inputs, results, battle_tab, final):
        tab.error(" ".join(errors))
    ui.robot(dict(ready=False, n=int(len(edited)), cr=float(ahp["CR"]), consistent=bool(ahp["consistent"]),
                  winner=None, basis=basis))
    st.stop()

details, raw, scores = build(edited, rate)
topsis = run_topsis(raw, w)
t = apply_eligibility(topsis["ranking"], raw, max_ratio)
a = ahp_weighted_sum(scores, w)
ratio = details.set_index("Applicant").Repayment_Ratio
a["Eligible"] = a.Applicant.map(ratio) <= max_ratio

table = (a[["Applicant", "AHP_Score", "Rank", "Eligible"]].rename(columns={"Rank": "AHP_Rank"})
         .merge(t[["Applicant", "Closeness", "Rank"]].rename(columns={"Rank": "TOPSIS_Rank"}))
         .sort_values(f"{basis}_Rank"))

with results:
    st.subheader("Ranking table")
    st.dataframe(table, width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        chart(a, "Applicant", "AHP_Score", "AHP score (out of 5)", text_auto=".2f")
    with right:
        chart(t, "Applicant", "Closeness", "TOPSIS closeness (0 to 1)", text_auto=".3f")
    parts = (scores.set_index("Applicant")[CRIT] * w.values).reset_index()
    chart(parts, "Applicant", CRIT, "What makes up each AHP score")
    for title, df in [("Calculated ratios", details), ("1-5 scores (AHP)", scores),
                      ("TOPSIS normalized matrix", topsis["normalized"]),
                      ("TOPSIS weighted matrix", topsis["weighted"]),
                      ("TOPSIS ideal best and worst",
                       pd.concat([topsis["ideal_best"], topsis["ideal_worst"]], axis=1))]:
        with st.expander(title):
            st.dataframe(df, width="stretch")
    st.download_button("Download ranking (CSV)", table.to_csv(index=False), "ranking.csv")

with battle_tab:
    ui.battle(table, details, scores, w, CRIT, ahp["consistent"], max_ratio, basis, a, t)

_ok = table[table.Eligible]
ui.robot(dict(ready=True, n=int(len(edited)), cr=float(ahp["CR"]), consistent=bool(ahp["consistent"]),
              winner=(str(_ok.iloc[0].Applicant) if ahp["consistent"] and not _ok.empty else None), basis=basis))

with final:
    ok = table[table.Eligible]
    if not ahp["consistent"]:
        st.error("No recommendation: fix the inconsistent AHP judgments first.")
    elif ok.empty:
        st.error(f"No applicant passes the {max_ratio:g}% rule.")
    else:
        best = ok.iloc[0]
        name = best.Applicant
        st.success(f"## Recommended: applicant {name}")
        c = st.columns(3)
        c[0].metric("AHP rank", int(best.AHP_Rank))
        c[1].metric("TOPSIS rank", int(best.TOPSIS_Rank))
        c[2].metric("Installment / income", f"{ratio[name]:.1f}%")
        st.write(f"Applicant {name} is the highest {basis}-ranked applicant who passes the {max_ratio:g}% rule.")
        tops = {"AHP": a[a.Eligible].Applicant.iloc[0], "TOPSIS": t[t.Eligible].Applicant.iloc[0]}
        if tops["AHP"] != tops["TOPSIS"]:
            st.warning(f"The methods disagree: AHP picks {tops['AHP']}, TOPSIS picks {tops['TOPSIS']}. "
                       "AHP uses 1-5 bands, while TOPSIS uses the real values.")
        st.caption("Decision support only: the manager must still verify documents and apply credit policy.")
    if not t.Eligible.all():
        st.write("Fail the repayment rule:", ", ".join(t[~t.Eligible].Applicant))
