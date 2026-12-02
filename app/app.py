"""AVAIL Lab: a hands-on demo for students and researchers, no coding needed.

Run locally (from this folder):
    python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

Tabs
1. The Noise Trap: a slider shows how a noisy sensor makes "measures the body better" look like
   "reads the mind", in a simulation with a known answer and in real GalaxyPPG results.
2. Test Your Own Spreadsheet: pick a built-in example or upload a CSV/Excel file, tell the app
   which column is which, and get a color-coded verdict plus a downloadable AVAIL Card.
3. Explore Public Datasets: which public wearable datasets can test a stress claim at all.
"""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA = APP_DIR / "data"
RESULTS = APP_DIR.parent / "results"
EXAMPLE_CACHE = Path.home() / "data_cache" / "12_AVAIL" / "derived"
for candidate in (APP_DIR / "avail_physio_src", APP_DIR.parent / "src"):
    if (candidate / "avail_physio").exists():
        sys.path.insert(0, str(candidate))
        break
from avail_physio import AVAILCard, coverage, gaussian_reliability_lift, incremental_lift, load_atlas, plain_verdict  # noqa: E402
from avail_physio.coverage import REQUIREMENTS  # noqa: E402
from avail_physio.spreadsheet import default_target, guess_roles, prepare  # noqa: E402
from avail_physio.teaching import EXAMPLES, load_example, template  # noqa: E402

HAS_EXCEL = importlib.util.find_spec("openpyxl") is not None
BLUE, ORANGE, AQUA, YELLOW, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919"
SCEN_NAMES = {"A": "A: no information", "B": "B: measurement only", "C": "C: outcome information", "D": "D: both"}
SCEN_COLORS = [BLUE, ORANGE, AQUA, YELLOW]
GALAXY_EXAMPLE = "GalaxyPPG stress vs. rest (real data, needs local cache)"

HELP = {
    "sigma": "How much random error is added to the baseline measurement. 0 = a clean measurement such as chest ECG; "
             "2 = very noisy, like a wrist sensor during movement.",
    "scenarios": "Four simulated AI models whose true content is known, so you can see which ones are fooled by noise.",
    "lift": "How much better the predictions get when the AI score is added (lower prediction error on new people). "
            "Above 0 = the AI helps.",
    "delta_w": "Lift over the wearable baseline: how much the AI score helps compared with the wearable's own "
               "measurements (for example wrist heart rate).",
    "delta_r": "Lift over the clean reference: how much the AI score still helps when the baseline comes from a clean "
               "reference device (for example chest ECG). This is the part that cleaner measurement cannot explain.",
    "M": "Sensor-cleanup part = lift over wearable minus lift over reference. Clearly above 0 means part of the AI's "
         "advantage is simply measuring the body more accurately.",
    "participant": "The column that says which person each row comes from. Each person is held out once to test the "
                   "model on someone it has never seen.",
    "condition": "The column that says which experimental condition a row belongs to (for example stress or rest).",
    "target": "The condition the AI is supposed to detect (for example stress). The other condition is the comparison.",
    "comparison": "The condition to compare against (for example rest).",
    "wearable": "Measurements from the everyday sensor (for example wrist heart rate). This is the baseline the AI must beat.",
    "reference": "The same kind of measurement from a clean, research-grade device (for example chest-ECG heart rate). "
                 "Optional, but needed to tell 'reads the mind' from 'cleans up the sensor'.",
    "ai": "The AI model's output: a stress score, a probability, or several numbers from its internal representation.",
    "source": "Use a ready-made example to see how it works, or upload your own CSV/Excel file.",
    "example": "Simulated examples have a known right answer, so you can check that AVAIL reads them correctly.",
    "cohort": "Public datasets used to check whether the GalaxyPPG findings hold elsewhere.",
}

GLOSSARY = {
    "Wearable baseline": "What the everyday sensor already tells you, for example heart rate from a smartwatch. "
                         "It can be noisy, especially when people move.",
    "Clean reference": "The same quantity measured with a research-grade device, for example heart rate from a chest ECG strap.",
    "AI score": "What the AI model produces from the raw signal: a stress probability or a set of numbers summarizing the signal.",
    "Lift": "How much prediction error drops when the AI score is added. Measured on people the model has never seen.",
    "Sensor cleanup (M)": "The part of the AI's advantage that disappears when the baseline is measured cleanly. "
                          "If most of the lift is cleanup, the AI is measuring the body better, not reading the mind.",
    "Held out / new participants": "Each person is set aside in turn, the model learns from everyone else, and is tested on "
                                   "the person it never saw. This prevents a model from just memorizing individuals.",
    "Confidence interval": "The range of values consistent with the data. If the 95% interval includes 0, the effect could "
                           "plausibly be zero.",
    "Prediction error (log loss, nats)": "How surprised the model is by what actually happened. Lower is better; "
                                         "differences of a few hundredths are small but can be real.",
    "AUROC": "How well a score ranks the target condition above the comparison: 0.5 = coin flip, 1.0 = perfect.",
    "Random-weight control": "The same AI architecture with untrained, random weights. If it does as well as the trained "
                             "model, the training did not add the useful part.",
    "Shortcut": "An easy cue that predicts the label for the wrong reason, such as the clock (stress always came first) "
                "or body movement.",
}

st.set_page_config(page_title="AVAIL Lab", layout="wide")


@st.cache_data
def load_csv(name: str, directory: Path = DATA) -> pd.DataFrame:
    return pd.read_csv(directory / name)


@st.cache_data(show_spinner=False)
def cached_example(key: str) -> pd.DataFrame:
    return load_example(key)


def excel_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


def show_result_table(filename: str, columns: dict[str, str]) -> bool:
    """Show the selected aggregate columns when a local report is available."""
    if not (RESULTS / filename).is_file():
        return False
    table = load_csv(filename, RESULTS)
    st.dataframe(table[list(columns)].rename(columns=columns).round(4),
                 hide_index=True, width="stretch", height=260)
    return True


def show_research_checks() -> None:
    """Render the current local reports alongside the interactive demo."""
    with st.expander("EDA and EEG demonstrations"):
        st.markdown("**Recorded EDA.** The cohorts compare experimental labels using wrist skin conductance.")
        eda = show_result_table("multimodal_eda.csv", {
            "dataset": "Cohort", "comparison": "Stress versus", "n_participants": "Participants",
            "auroc_eda_only": "EDA AUROC", "delta_w_mean": "Added EDA lift",
            "delta_w_t_lo": "95% CI lower", "delta_w_t_hi": "95% CI upper",
        })
        st.markdown("**Simulated EEG.** The simulation separates workload information from eye and muscle activity.")
        eeg = show_result_table("eeg_toy_demo.csv", {
            "representation": "EEG features", "delta_w_mean": "Lift over noisy baseline",
            "delta_r_mean": "Lift over artifact reference", "M_mean": "Difference in lift",
        })
        if not (eda and eeg):
            st.caption("The local multimodal summary tables appear here once their scripts have run.")

    with st.expander("Sensitivity analyses"):
        st.caption("M is the lift over the wearable baseline minus the lift over the reference baseline. "
                   "The units depend on the scoring rule.")
        identity = {"dataset": "Cohort", "task": "Comparison", "baseline_variant": "Baseline", "model": "Model"}
        effects = {"M_mean": "M", "M_t_lo": "95% CI lower", "M_t_hi": "95% CI upper"}
        studies = (
            ("Probe and regularization", "sensitivity_probes.csv", {"probe": "Probe", "C": "Logistic C"}),
            ("Representation dimension", "sensitivity_pca_dim.csv", {"pca_dim": "Requested PCA components"}),
            ("Scoring rule", "sensitivity_metrics.csv", {
                "probe": "Probe", "C": "Logistic C", "pca_dim": "Requested PCA components", "metric": "Metric",
            }),
        )
        shown = False
        for title, filename, design in studies:
            if (RESULTS / filename).is_file():
                st.markdown(f"**{title}**")
                shown |= show_result_table(filename, identity | design | effects)

        stress_file = "sensitivity_sim_stress.csv"
        if (RESULTS / stress_file).is_file():
            st.markdown("**Simulated interval coverage for M**")
            st.caption("Coverage is the fraction of simulated intervals that contain the oracle value. "
                       "Each range spans nondegenerate conditions for that sample size.")
            stress = load_csv(stress_file, RESULTS)
            has_variation = stress["degenerate_repetitions"].lt(stress["n_repetitions"])
            coverage_rows = stress.loc[stress["estimand"].eq("M") & has_variation].groupby("n_participants").agg(
                t_min=("t_coverage", "min"), t_max=("t_coverage", "max"),
                bca_min=("bca_coverage", "min"), bca_max=("bca_coverage", "max"),
            )
            st.dataframe(coverage_rows.reset_index().rename(columns={
                "n_participants": "Participants", "t_min": "Paired t minimum", "t_max": "Paired t maximum",
                "bca_min": "BCa minimum", "bca_max": "BCa maximum",
            }).round(3), hide_index=True, width="stretch")
            shown = True
        if not shown:
            st.caption("The local sensitivity tables appear here once their scripts have run.")


# ----------------------------------------------------------------------------- Hero
st.title("AVAIL Lab")
st.markdown(
    "#### When an AI claims to read stress or emotion from the body, is it reading the mind, "
    "or just cleaning up a noisy sensor?\n"
    "AVAIL Lab lets you check: it compares how much an AI score helps over a noisy wearable measurement with how "
    "much it still helps over a clean reference measurement, using people the AI has never seen."
)
st.markdown("**Start here**")
s1, s2, s3 = st.columns(3)
for col, (num, title, text) in zip((s1, s2, s3), (
        ("1", "Play with the Noise Trap", "Drag one slider and watch a noisy sensor make an AI look smarter than it is."),
        ("2", "Test Your Own Spreadsheet", "Try a built-in example or upload your data, pick your columns, and get a "
                                           "plain-English verdict and a downloadable AVAIL Card."),
        ("3", "Explore Public Datasets", "See which public wearable datasets can actually test a claim about stress."))):
    with col.container(border=True):
        st.markdown(f"**Step {num} · {title}**")
        st.caption(text)
with st.expander("Key Terms in Plain English"):
    for term, meaning in GLOSSARY.items():
        st.markdown(f"**{term}.** {meaning}")

tab1, tab2, tab3 = st.tabs(["1 · The Noise Trap", "2 · Test Your Own Spreadsheet", "3 · Explore Public Datasets"])

# ----------------------------------------------------------------------------- Tab 1
def show_reliability_curve() -> None:
    with st.expander("Gaussian reference-reliability curve"):
        st.markdown(
            "An analytic example with a unit-variance latent measurement, independent Gaussian sensor errors, "
            "and an outcome coefficient of 1."
        )
        st.latex(r"\Delta(\sigma)=\frac{v_\sigma^2}{v_\sigma+\tau^2},\quad v_\sigma=\frac{\sigma^2}{1+\sigma^2}")
        controls = st.columns(3)
        sigma = controls[0].slider("Baseline noise (σ)", 0.0, 3.0, 1.0, 0.1, key="reliability_sigma",
                                   help="Select the operational sensor's noise SD on the curve.")
        tau = controls[1].slider("Representation noise (τ)", 0.0, 3.0, 0.5, 0.1, key="reliability_tau",
                                 help="Increase noise to reduce what the representation can recover.")
        extra = controls[2].slider("Independent lift", 0.0, 1.0, 0.0, 0.05, key="reliability_independent",
                                   help="Add an assumed MSE improvement from separate outcome information.")
        grid = np.linspace(0, 3, 61)
        recovery = gaussian_reliability_lift(grid, tau)
        curve = pd.DataFrame({"Baseline noise (σ)": grid, "Measurement recovery": recovery,
                              "Recovery plus independent lift": recovery + extra})
        st.line_chart(curve, x="Baseline noise (σ)", y=["Measurement recovery", "Recovery plus independent lift"])
        current = float(gaussian_reliability_lift(sigma, tau))
        st.markdown(f"At σ = {sigma:.1f}, measurement recovery is **{current:.3f} MSE** and total assumed lift is "
                    f"**{current + extra:.3f} MSE**.")
        st.caption("Correlated errors, omitted variables, or redundant predictors can change this relationship.")


with tab1:
    show_reliability_curve()
    st.subheader("The Noise Trap: when a noisy sensor makes an AI look like it reads the mind")
    st.markdown(
        "AI models are usually judged by whether they predict a condition **better than heart rate**. "
        "If heart rate comes from a noisy wrist sensor, an AI that simply measures heart rate *more accurately* "
        "also looks better, without knowing anything about stress. Move the slider to add noise to the baseline."
    )
    sim = load_csv("simulation_scenarios.csv")
    sigmas = sorted(sim["sigma"].unique())
    c1, c2 = st.columns([1, 2])
    with c1:
        sigma = st.select_slider("Sensor noise added to the baseline", options=sigmas, value=sigmas[-1],
                                 help=HELP["sigma"], key="noise_sigma")
        chosen = st.multiselect("Simulated AI models", list(SCEN_NAMES), default=list(SCEN_NAMES),
                                format_func=SCEN_NAMES.get, help=HELP["scenarios"], key="scenarios")
        st.markdown(
            "- **A** knows nothing useful\n"
            "- **B** only measures heart physiology more accurately (sensor cleanup)\n"
            "- **C** knows something extra about the person's state\n"
            "- **D** both B and C"
        )
        at = sim[sim["sigma"] == sigma].set_index("scenario")
        m1, m2 = st.columns(2)
        if "B" in at.index:
            m1.metric("Lift of B (cleanup only)", f"{at.loc['B', 'delta']:+.3f}", help=HELP["lift"])
        if "C" in at.index:
            m2.metric("Lift of C (real extra info)", f"{at.loc['C', 'delta']:+.3f}", help=HELP["lift"])
    with c2:
        d = sim[sim["scenario"].isin(chosen)].assign(label=lambda x: x["scenario"].map(SCEN_NAMES),
                                                     lo=lambda x: x["delta"] - x["se"], hi=lambda x: x["delta"] + x["se"])
        color = alt.Color("label:N", scale=alt.Scale(domain=list(SCEN_NAMES.values()), range=SCEN_COLORS), title=None)
        base = alt.Chart(d).encode(x=alt.X("sigma:Q", title="Sensor noise added to the baseline"))
        band = base.mark_area(opacity=0.18).encode(y="lo:Q", y2="hi:Q", color=color)
        line = base.mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60, filled=True)).encode(
            y=alt.Y("delta:Q", title="Lift over the baseline (higher = AI helps more)"), color=color,
            tooltip=[alt.Tooltip("label", title="model"), alt.Tooltip("sigma", title="noise"),
                     alt.Tooltip("delta:Q", format="+.4f", title="lift"), alt.Tooltip("se:Q", format=".4f", title="SE")])
        rule = alt.Chart(pd.DataFrame({"sigma": [sigma]})).mark_rule(color=INK, strokeDash=[4, 3]).encode(x="sigma:Q")
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#666666", strokeDash=[2, 2]).encode(y="y:Q")
        st.altair_chart((band + line + rule + zero).properties(height=380), width="stretch")
        st.info("With a clean baseline (noise 0), model B shows no lift: it only cleans up the measurement. "
                "As noise grows, B gains lift and becomes hard to tell apart from C, which really knows more. "
                "That is the trap, and why AVAIL also tests against a clean reference.")

    st.divider()
    st.subheader("Real data: GalaxyPPG (23 participants, wrist PPG + chest ECG)")
    deg_path = DATA / "galaxyppg_degradation.csv"
    if deg_path.exists():
        deg = load_csv("galaxyppg_degradation.csv")
        task = st.radio("Comparison", sorted(deg["task"].unique()), horizontal=True,
                        format_func=lambda s: s.replace("_", " "), key="galaxy_task",
                        help="Which two conditions the AI tries to tell apart.")
        dd = deg[deg["task"] == task]
        models = sorted(dd["model"].unique())
        pal = dict(zip(["PaPaGei-S", "Pulse-PPG", "Random-Init (seed 42)", "Meas-Only Ctrl"], [BLUE, AQUA, YELLOW, ORANGE]))
        ch = alt.Chart(dd).encode(x=alt.X("sigma:Q", title="Noise added to the chest-ECG reference"),
                                  color=alt.Color("model:N", scale=alt.Scale(domain=models, range=[pal.get(m, INK) for m in models]), title=None))
        st.altair_chart((ch.mark_area(opacity=0.15).encode(y="t_lo:Q", y2="t_hi:Q") +
                         ch.mark_line(point=True).encode(y=alt.Y("mean:Q", title="Lift over the noisy reference"),
                                                         tooltip=["model", "sigma", alt.Tooltip("mean:Q", format="+.4f"),
                                                                  alt.Tooltip("t_lo:Q", format="+.4f"), alt.Tooltip("t_hi:Q", format="+.4f")])
                         ).properties(height=340), width="stretch")
        st.caption("Bands: 95% confidence intervals across participants. 'Meas-Only Ctrl' is a cardiac-only control "
                   "(ECG heart-rate features plus noise) with no added psychological information. "
                   "Labels are experimental conditions, not confirmed stress.")
    else:
        st.warning("GalaxyPPG results not bundled yet: run code/app/build_app_data.py.")

    st.divider()
    st.subheader("Replication cohorts")
    cohort = st.selectbox("Cohort", ("WESAD", "Hongn", "CLAS"), help=HELP["cohort"], key="cohort")
    cohort_files = {
        "WESAD": (("Reference lift", "wesad_lift_table.csv"),
                  ("Alternative-condition specificity", "wesad_specificity.csv"),
                  ("Time and motion controls", "wesad_shortcut_audit.csv")),
        "Hongn": (("Stress versus exercise specificity", "hongn_specificity.csv"),
                  ("Time and motion controls", "hongn_shortcut_audit.csv")),
        "CLAS": (("Reference lift for cognitive tasks", "clas_lift_table.csv"),
                 ("Time and motion controls", "clas_shortcut_audit.csv")),
    }
    st.caption("The tables show condition labels, participant counts, and held-out estimates. "
               "The conditional AUROC and the pooled shortcut AUROC use different estimands.")
    for title, file in cohort_files[cohort]:
        if (DATA / file).is_file():
            with st.expander(title):
                results = load_csv(file)
                if "M_mean" in results:
                    cols = ["task", "model", "n_participants", "n_windows", "delta_w_mean", "delta_r_mean",
                            "M_mean", "M_t_lo", "M_t_hi"]
                    results = results[cols].rename(columns={"M_t_lo": "M 95% CI lower", "M_t_hi": "M 95% CI upper"})
                st.dataframe(results.round(4), hide_index=True, width="stretch")
        else:
            st.info("Build the aggregate tables with code/app/build_app_data.py --summaries-only.")
            break

    show_research_checks()

# ----------------------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("Test Your Own Spreadsheet")
    st.markdown("**Step A. Choose your data.** One row per recording window (for example 20 seconds), with a "
                "participant column, a condition column, wearable measurements, optionally clean reference "
                "measurements, and the AI's score.")
    t1, t2, _ = st.columns([1, 1, 2])
    t1.download_button("Download sample template (CSV)", template().to_csv(index=False), "avail_template.csv",
                       "text/csv", help="A small example file with the expected columns. Opens in Excel.",
                       key="dl_template_csv")
    if HAS_EXCEL:
        t2.download_button("Download sample template (Excel)", excel_bytes(template()), "avail_template.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="dl_template_xlsx")
    else:
        t2.caption("Excel (.xlsx) template and uploads need the openpyxl package; the CSV template opens in Excel.")

    examples = dict(EXAMPLES)
    if (EXAMPLE_CACHE / "galaxyppg_example.csv").is_file():
        examples[GALAXY_EXAMPLE] = "galaxyppg"
    source = st.radio("Where is your data?", ("Use a built-in example", "Upload my own file"), horizontal=True,
                      help=HELP["source"], key="data_source")
    df, data_name = None, None
    if source == "Use a built-in example":
        choice = st.selectbox("Example dataset", list(examples), help=HELP["example"], key="example_choice")
        if examples[choice] == "galaxyppg":
            df = load_csv("galaxyppg_example.csv", EXAMPLE_CACHE)
            st.caption("Real data: GalaxyPPG (Park, Zheng & Lee, 2025; CC-BY-4.0). AI score = first eight principal "
                       "components of frozen PaPaGei-S embeddings.")
        else:
            df = cached_example(examples[choice])
            st.caption("Simulated data with a known answer (see avail_physio.teaching), not real recordings.")
        data_name = choice
    else:
        types = ["csv", "xlsx"] if HAS_EXCEL else ["csv"]
        up = st.file_uploader("Upload a CSV" + (" or Excel" if HAS_EXCEL else "") + " file", type=types,
                              help="Your file stays on this computer when the app runs locally.", key="upload")
        if up is not None:
            try:
                df = pd.read_excel(up) if up.name.lower().endswith(".xlsx") else pd.read_csv(up)
                data_name = up.name
            except Exception as exc:  # noqa: BLE001 - show any reader error in plain words
                st.error(f"The file could not be read ({exc}). Save it as CSV and try again.")

    if df is not None:
        with st.expander(f"Preview: {len(df)} rows, {df.shape[1]} columns", expanded=False):
            st.dataframe(df.head(20), hide_index=True, width="stretch")

        st.markdown("**Step B. Tell AVAIL which column is which.** Guesses are filled in; change anything that is wrong.")
        g = guess_roles(df)
        cols = list(df.columns)
        none = "(choose a column)"
        r1, r2, r3, r4 = st.columns(4)
        participant = r1.selectbox("Participant ID", [none] + cols,
                                   index=(cols.index(g["participant"]) + 1) if g["participant"] else 0,
                                   help=HELP["participant"], key=f"map_participant_{data_name}")
        condition = r2.selectbox("Condition / label", [none] + cols,
                                 index=(cols.index(g["condition"]) + 1) if g["condition"] else 0,
                                 help=HELP["condition"], key=f"map_condition_{data_name}")
        participant = None if participant == none else participant
        condition = None if condition == none else condition
        target = comparison = None
        if condition is not None:
            values = list(pd.unique(df[condition].dropna()))
            if len(values) >= 2:
                dt = default_target(values)
                target = r3.selectbox("Condition to detect", values, index=values.index(dt) if dt in values else 0,
                                      help=HELP["target"], key=f"map_target_{data_name}")
                rest = [v for v in values if v != target]
                comparison = r4.selectbox("Compare against", rest, help=HELP["comparison"], key=f"map_comparison_{data_name}")
        m1, m2, m3 = st.columns(3)
        numeric_cols = [c for c in cols if c not in (participant, condition)]
        wearable = m1.multiselect("Wearable baseline", numeric_cols, default=[c for c in g["wearable"] if c in numeric_cols],
                                  help=HELP["wearable"], key=f"map_wearable_{data_name}")
        reference = m2.multiselect("Clean reference (optional)", numeric_cols,
                                   default=[c for c in g["reference"] if c in numeric_cols],
                                   help=HELP["reference"], key=f"map_reference_{data_name}")
        ai = m3.multiselect("AI score", numeric_cols, default=[c for c in g["ai"] if c in numeric_cols],
                            help=HELP["ai"], key=f"map_ai_{data_name}")

        prep = prepare(df, participant, condition, wearable, reference, ai, target=target, comparison=comparison)
        st.markdown("**Step C. Data check.**")
        for e in prep.errors:
            st.error(e)
        for w in prep.warnings:
            st.warning(w)
        if prep.ok:
            st.success(f"Ready: {prep.n_rows} rows from {prep.n_participants} participants, "
                       f"'{prep.target}' versus '{prep.comparison}'.")
            run = st.button("Compute my AVAIL Card", type="primary", key="run_card",
                            help="Fits the models once per participant, holding that person out each time. "
                                 "Usually takes a few seconds.")
            run_key = (data_name, participant, condition, str(target), str(comparison), tuple(wearable), tuple(reference), tuple(ai))
            if run:
                with st.spinner("Testing on each participant in turn..."):
                    res = incremental_lift(prep.labels, prep.ai, prep.wearable, prep.reference, prep.groups, n_boot=5000)
                st.session_state["card_result"] = (run_key, res)
            stored = st.session_state.get("card_result")
            if stored is not None and stored[0] == run_key:
                res = stored[1]
                v = plain_verdict(res)
                st.markdown("**Step D. Plain-English verdict.**")
                {"success": st.success, "warning": st.warning, "info": st.info, "error": st.error}[v.level](
                    f"**{v.headline}.** {v.explanation}")
                k1, k2, k3 = st.columns(3)
                k1.metric("Lift over wearable", f"{res.delta_w.mean:+.3f}", help=HELP["delta_w"])
                k1.caption(f"95% CI [{res.delta_w.t_lo:+.3f}, {res.delta_w.t_hi:+.3f}]")
                if res.delta_r is not None:
                    k2.metric("Lift over clean reference", f"{res.delta_r.mean:+.3f}", help=HELP["delta_r"])
                    k2.caption(f"95% CI [{res.delta_r.t_lo:+.3f}, {res.delta_r.t_hi:+.3f}]")
                    k3.metric("Sensor-cleanup part (M)", f"{res.M.mean:+.3f}", help=HELP["M"])
                    k3.caption(f"95% CI [{res.M.t_lo:+.3f}, {res.M.t_hi:+.3f}]")
                card = AVAILCard("AI score", data_name, f"{prep.target} vs. {prep.comparison}", res,
                                 notes={"Columns": f"wearable: {', '.join(wearable)}; reference: "
                                                   f"{', '.join(reference) or 'none'}; AI score: {', '.join(ai)}"})
                fig = card.to_figure()
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight", dpi=200)
                d1, d2, d3 = st.columns(3)
                d1.download_button("Download AVAIL Card (PNG)", buf.getvalue(), "avail_card.png", "image/png", key="dl_png")
                d2.download_button("Download AVAIL Card (Markdown)", card.to_markdown(), "avail_card.md", "text/markdown",
                                   key="dl_md")
                d3.download_button("Download numbers (CSV)", card.estimates().to_csv(index=False), "avail_card.csv",
                                   "text/csv", key="dl_csv")
                with st.expander("Show the full AVAIL Card"):
                    c1, c2 = st.columns([3, 2])
                    c1.markdown(card.to_markdown())
                    c2.image(buf.getvalue())

# ----------------------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("Explore Public Datasets: which ones can test a stress claim?")
    st.markdown("A claim like 'this AI detects stress' needs data with the right comparisons, for example exercise "
                "(raises heart rate without stress) and a clean reference sensor. Filter the public datasets below.")
    atlas = load_atlas()
    c1, c2, c3 = st.columns(3)
    with c1:
        devices = ["Empatica E4", "Galaxy Watch", "Shimmer", "Polar H10", "RespiBAN"]
        dev = st.multiselect("Device", devices, key="atlas_device", help="Keep datasets recorded with any of these devices.")
    with c2:
        controls = {"physical_arousal_control": "Physical exertion", "valence_control": "Amusement / affect",
                    "cognitive_load_control": "Cognitive tasks", "reference_ecg": "Chest-ECG reference"}
        need = st.multiselect("Must include", list(controls), format_func=controls.get, key="atlas_need",
                              help="Keep only datasets that contain all of these.")
    with c3:
        n_min = st.slider("Minimum participants", 0, 70, 0, 5, key="atlas_n",
                          help="Small datasets give wide confidence intervals.")
    view = atlas.copy()
    if dev:
        dev_text = view["ppg_devices"].fillna("") + " " + view["reference_device"].fillna("")
        view = view[dev_text.apply(lambda s: any(k.lower() in s.lower() for k in dev))]
    for k in need:
        view = view[view[k].astype(str).str.lower() == "true"]
    view = view[view["n_participants"] >= n_min]
    st.dataframe(view[["cohort", "n_participants", "ppg_devices", "reference_device", "conditions", "license",
                       "verification_status"]], width="stretch", hide_index=True)
    if len(view):
        cov = coverage(view, "psychological stress")
        m = cov.matrix.reset_index(names="cohort").melt("cohort", var_name="requirement", value_name="met")
        m["status"] = np.where(m["met"], "met", "not met or unknown")
        heat = alt.Chart(m).mark_rect(stroke="white", strokeWidth=2).encode(
            x=alt.X("requirement:N", title=None, sort=list(REQUIREMENTS["psychological stress"]), axis=alt.Axis(labelAngle=-35)),
            y=alt.Y("cohort:N", title=None),
            color=alt.Color("status:N", scale=alt.Scale(domain=["met", "not met or unknown"], range=[BLUE, "#e6e6e6"]), title=None),
            tooltip=["cohort", "requirement", "status"])
        st.altair_chart(heat.properties(height=36 * len(view) + 60), width="stretch")
        st.markdown("**Requirements met by none of the selected datasets:** " + (", ".join(cov.gaps) if cov.gaps else "none"))
        with st.expander("What each requirement means"):
            st.table(cov.by_requirement[["requirement", "description", "n_cohorts"]])
    else:
        st.info("No dataset matches all filters. Try removing one.")
    st.caption("Entries marked NEEDS_VERIFICATION or PARTIAL_REGISTRY_DESCRIPTION have not been checked against the "
               "dataset files; 'unknown' counts as not met.")
