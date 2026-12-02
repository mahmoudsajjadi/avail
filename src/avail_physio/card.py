"""The AVAIL Card: a one-page report of what a physiological model's lift does and does not show.

An AVAILCard collects the estimates a reader needs before interpreting a
stress score as evidence about a psychological state:

1. Incremental lift over a wrist baseline (Delta_w) and over a reference
   baseline (Delta_r), and the reference-sensitive lift M = Delta_w - Delta_r.
2. Optional specificity estimates against alternative conditions.
3. Optional validation-coverage gaps for the target claim.
4. Design notes (dataset, windows, probe, seeds) and the uncertainty definition.

Exports: Markdown, CSV, LaTeX table, and a PNG/PDF figure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .audit import AuditResult
from .coverage import CoverageResult
from .lift import LiftResult
from .specificity import SpecificityResult
from .uncertainty import Summary

if TYPE_CHECKING:
    from matplotlib.figure import Figure

UNCERTAINTY_NOTE = (
    "Uncertainty is participant-level: mean of per-participant held-out log-loss differences, "
    "standard error across participants, 95% paired t interval, and 95% BCa bootstrap interval "
    "resampling participants."
)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def _interpret(dw: Summary, dr: Summary | None, M: Summary | None) -> list[str]:
    """Plain, rule-based reading of the estimates. Thresholds are the CI bounds, nothing else."""
    label_note = "For experimental conditions, interpreting a score as a psychological state requires construct validation."
    if dw.n < 2:
        return [
            "Participant-level confidence intervals require at least two participants with both labels.",
            label_note,
        ]
    out = []
    if dw.t_lo > 0:
        out.append("Adding the representation lowered held-out loss relative to the wrist baseline (95% t-CI excludes 0).")
    elif dw.t_hi < 0:
        out.append("Adding the representation raised held-out loss relative to the wrist baseline (95% t-CI excludes 0).")
    else:
        out.append("Lift over the wrist baseline is not distinguishable from 0 at the 95% level.")
    if dr is not None:
        if dr.t_lo > 0:
            out.append("Lift remains when the baseline is measured with the reference device (Delta_r CI excludes 0).")
        elif dr.t_hi < 0:
            out.append("Over the reference-device baseline, adding the representation raised held-out loss (Delta_r CI below 0).")
        else:
            out.append("Lift over the reference-device baseline is not distinguishable from 0 at the 95% level.")
    if M is not None:
        if M.t_lo > 0:
            out.append("Lift was higher over the wrist baseline (M CI above 0).")
        elif M.t_hi < 0:
            out.append("Lift was higher over the reference baseline (M CI below 0).")
        else:
            out.append("The 95% t interval for the reference-sensitive difference (M) includes zero.")
    out.append(label_note)
    return out


@dataclass(frozen=True)
class Verdict:
    """A plain-English reading of a LiftResult for non-specialists.

    ``level`` is one of "success", "warning", "info" or "error" (used for color coding).
    The rules use only whether 95% t intervals exclude zero.
    """

    level: str
    headline: str
    explanation: str


def plain_verdict(
    lift: LiftResult, *, shortcut_passed: bool | None = None, design_passed: bool | None = None,
    max_ci_width: float | None = None, min_meaningful: float | None = None,
) -> Verdict:
    """Describe the lift estimates using their paired t intervals.

    Parameters
    ----------
    lift:
        AVAIL estimates from a fitted probe or matched held-out probabilities.
    shortcut_passed, design_passed:
        Explicit failed checks take precedence over lift. None leaves a check unassessed.
    max_ci_width:
        Optional legacy override for a zero-spanning interval width. No fixed
        width is applied by default.
    min_meaningful:
        Prespecified equivalence margin in the loss units. None uses the
        legacy directional interpretation. An explicit margin requires the
        complete interval to fit within the equivalence band.

    Examples
    --------
    >>> from .lift import from_predictions
    >>> lift = from_predictions([0, 1, 0, 1], ["A", "A", "B", "B"], [0.5] * 4, [0.5] * 4)
    >>> plain_verdict(lift).headline
    'No reliable improvement'
    """
    if shortcut_passed is False or design_passed is False:
        return Verdict("warning", "Specificity not established",
                       "A shortcut or design check failed, which limits the interpretation of the lift.")
    dw, dr, M = lift.delta_w, lift.delta_r, lift.M
    if min_meaningful is not None and (not np.isfinite(min_meaningful) or min_meaningful < 0):
        raise ValueError("min_meaningful must be non-negative and finite")
    margin = min_meaningful if min_meaningful is not None else 0.0
    if max_ci_width is not None:
        if not np.isfinite(max_ci_width) or max_ci_width <= 0:
            raise ValueError("max_ci_width must be positive and finite")
        if any(ci is not None and ci.t_lo <= 0 <= ci.t_hi and ci.t_hi - ci.t_lo > max_ci_width
               for ci in (dw, dr, M)):
            return Verdict("info", "Inconclusive", "A lift interval includes zero and exceeds the supplied width.")

    def equivalent(ci: Summary) -> bool:
        return -margin <= ci.t_lo <= ci.t_hi <= margin

    caveat = (" Even then, the extra information could come from movement, posture, speech or the order of the "
              "conditions, so check the time and motion controls before calling it a measure of the mind.")
    if dw.n < 2 or not np.isfinite(dw.t_lo):
        return Verdict("info", "Not enough participants to judge",
                       "At least two participants who experienced both conditions are needed for a confidence interval.")
    if dr is None:
        if dw.t_lo > margin:
            return Verdict("warning", "Better than the wearable baseline, but the cause is unknown",
                           "The score improves on the wearable baseline. Without a clean reference, its source remains unresolved.")
        if dw.t_hi < -margin:
            return Verdict("error", "The AI score makes predictions worse",
                           "Adding the AI score raised the prediction error for new participants.")
        if min_meaningful is None:
            return Verdict("info", "No reliable improvement",
                           "The paired interval provides insufficient evidence of improvement.")
        if equivalent(dw):
            return Verdict("info", "Practically equivalent", "The operational interval lies inside the prespecified band.")
        return Verdict("info", "Inconclusive", "The operational interval leaves meaningful lift unresolved.")
    if dr.t_lo > margin and (dw.t_lo > margin or dw.t_hi < -margin):
        part = (" Its lift is larger over the wearable baseline (M above 0)."
                if M is not None and M.t_lo > margin else "")
        return Verdict("success", "Adds information beyond a clean reference measurement",
                       "The AI score improves prediction over the clean reference baseline." + part + caveat)
    if dw.t_lo > margin and M is not None and M.t_lo > margin and (
        min_meaningful is None or equivalent(dr)
    ):
        return Verdict("warning", "Looks like sensor cleanup",
                       "The positive wearable lift and the reference comparison are consistent with better measurement. "
                       "The interpretation depends on reference quality and shared errors.")
    if dw.t_hi < -margin and dr.t_hi < -margin:
        return Verdict("error", "The AI score makes predictions worse",
                       "Adding the AI score raised prediction error over both baselines.")
    if min_meaningful is not None:
        if equivalent(dw) and equivalent(dr):
            return Verdict("info", "Practically equivalent", "Both lift intervals lie inside the prespecified band.")
        return Verdict("info", "Inconclusive", "The paired intervals leave a meaningful effect unresolved.")
    if dw.t_lo > 0 or dr.t_lo > 0:
        return Verdict("info", "Inconclusive", "The paired reference and operational results leave the source of lift uncertain.")
    return Verdict("info", "No reliable improvement",
                   "The paired intervals provide insufficient evidence of improvement over either baseline.")


@dataclass
class AVAILCard:
    """Report paired lift estimates and optional validation diagnostics.

    Parameters
    ----------
    model_name, dataset, task:
        Labels shown in the exported card.
    lift:
        Lift estimates from an AVAIL estimator.
    specificity, coverage:
        Optional results to include.
    notes, created:
        Additional design context and ISO date.

    Examples
    --------
    >>> from .lift import from_predictions
    >>> lift = from_predictions([0, 1, 0, 1], ["A", "A", "B", "B"], [0.5] * 4, [0.5] * 4)
    >>> AVAILCard("Probe", "Synthetic", "Task", lift).to_markdown().splitlines()[0]
    '# AVAIL Card: Probe'
    """

    model_name: str
    dataset: str
    task: str
    lift: LiftResult | AuditResult
    specificity: SpecificityResult | None = None
    coverage: CoverageResult | None = None
    notes: dict[str, str] = field(default_factory=dict)
    created: str = field(default_factory=lambda: date.today().isoformat())

    @classmethod
    def from_audit(
        cls, result: AuditResult, *, model_name: str, dataset: str, task: str,
        claim: str, measurement: str = "", generalization: str = "",
        alternative_explanations: str = "",
    ) -> AVAILCard:
        """Build a six-section card from a generalized audit and study context."""
        return cls(model_name, dataset, task, result, notes={
            "Claim": claim, "Measurement": measurement, "Generalization": generalization,
            "Alternative Explanations": alternative_explanations,
        })

    def _generalized_sections(self, result: AuditResult) -> dict[str, str]:
        measurement = ("Operational and reference baselines were compared on matched rows."
                       if result.delta_r is not None else "Only the operational baseline was observed.")
        if result.has_covariates:
            measurement += " The same covariates enter every arm."
        if context := self.notes.get("Measurement"):
            measurement += " " + context
        pairs = [("Operational lift", result.delta_o), ("Reference lift", result.delta_r),
                 ("Reference-sensitive difference", result.M_C)]
        utility = f"Held-out {self._loss_description} using {result.probe_name}. " + " ".join(
            f"{label} {estimate.mean:+.4f} (95% t CI [{estimate.t_lo:+.4f}, {estimate.t_hi:+.4f}])."
            for label, estimate in pairs if estimate is not None
        )
        alternatives = ("Shortcut checks (pass/fail) " + ", ".join(
            f"{name} {'passed' if passed else 'failed'}" for name, passed in result.shortcut_flags.items()) + "."
            if result.shortcut_flags else "Shortcut checks were unassessed.")
        if result.reliability_curve is not None:
            values = result.reliability_curve.measurement_recovery_mse
            assumptions = result.reliability_assumptions
            assert assumptions is not None
            range_text = f"{values.min():.4f} to {values.max():.4f}"
            alternatives += (f" Gaussian sensitivity scenarios span {range_text} MSE recovery "
                             f"(tau={assumptions.tau:g}, beta={assumptions.beta:g}, "
                             f"assumed independent lift={assumptions.independent_lift:g}).")
        if context := self.notes.get("Alternative Explanations"):
            alternatives += " " + context
        generalization = f"{result.split}. The audit covers {result.n_units} units and {result.n_rows} rows."
        if context := self.notes.get("Generalization"):
            generalization += " " + context
        if any(not passed for passed in result.shortcut_flags.values()):
            interpretation = "Specificity not established. At least one shortcut check failed."
        elif result.delta_o.t_lo <= 0:
            interpretation = "Inconclusive operational lift. The paired interval includes zero or lower values."
        elif result.delta_r is None:
            interpretation = "Positive operational lift. Measurement recovery and other sources of lift remain unresolved."
        elif result.delta_r.t_lo > 0:
            interpretation = "Positive lift over both measured baselines. Construct specificity requires separate evidence."
        else:
            interpretation = "Positive operational lift. The reference interval leaves its source uncertain."
        return {"Claim": self.notes.get("Claim", self.task), "Measurement": measurement,
                "Incremental Utility": utility, "Alternative Explanations": alternatives,
                "Generalization": generalization, "Interpretation": interpretation}

    def _generalized_figure(self, result: AuditResult, path: str | Path | None, dpi: int) -> Figure:
        from textwrap import fill
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure as MatplotlibFigure

        sections = [(title, fill(body, width=99)) for title, body in self._generalized_sections(result).items()]
        height = 1.35 + sum(0.64 + 0.19 * body.count("\n") for _, body in sections)
        figure = MatplotlibFigure(figsize=(8.5, height), dpi=dpi, facecolor="white")
        FigureCanvasAgg(figure)
        figure.text(0.055, 1 - 0.31 / height, f"AVAIL Card | {self.model_name}", va="top",
                    fontsize=16, fontweight="bold", color="#17324d", parse_math=False)
        figure.text(0.055, 1 - 0.64 / height, f"{self.dataset}  |  {self.task}  |  {result.mode}",
                    va="top", fontsize=10, color="#4a5d69", parse_math=False)
        top = 1.10
        for i, (title, body) in enumerate(sections, 1):
            figure.text(0.055, 1 - top / height, f"{i}. {title}", va="top", fontsize=11,
                        fontweight="bold", color="#17324d")
            figure.text(0.055, 1 - (top + 0.25) / height, body, va="top", fontsize=9,
                        color="#22313c", linespacing=1.35, parse_math=False)
            top += 0.64 + 0.19 * body.count("\n")
        if path is not None:
            figure.savefig(path)
        return figure

    @property
    def _loss_description(self) -> str:
        if isinstance(self.lift, AuditResult):
            return {"log_loss": "log loss, nats", "brier": "Brier score", "mse": "mean squared error"}[self.lift.loss]
        return "log loss, nats" if self.lift.metric == "logloss" else "Brier score"

    # ------------------------------------------------------------------ tables
    def estimates(self) -> pd.DataFrame:
        """Return matched lift estimates, standard errors, and confidence intervals."""
        if isinstance(self.lift, AuditResult):
            return pd.DataFrame([
                {"quantity": label, "metric": self.lift.loss, "mean": est.mean, "se": est.se,
                 "t_ci_lo": est.t_lo, "t_ci_hi": est.t_hi, "bca_ci_lo": est.bca_lo,
                 "bca_ci_hi": est.bca_hi, "n_participants": est.n}
                for label, est in (("Operational lift", self.lift.delta_o), ("Reference lift", self.lift.delta_r),
                                   ("Reference-sensitive difference", self.lift.M_C)) if est is not None
            ])
        rows = []
        for name, s in (("Delta_w (lift over wrist baseline)", self.lift.delta_w),
                        ("Delta_r (lift over reference baseline)", self.lift.delta_r),
                        ("M = Delta_w - Delta_r (reference-sensitive lift)", self.lift.M)):
            if s is None:
                continue
            rows.append({"quantity": name, "mean": s.mean, "se": s.se, "t_ci_lo": s.t_lo, "t_ci_hi": s.t_hi,
                         "bca_ci_lo": s.bca_lo, "bca_ci_hi": s.bca_hi, "n_participants": s.n})
        frame = pd.DataFrame(rows)
        if self.lift.metric != "logloss":
            frame.insert(1, "metric", self.lift.metric)
        return frame

    def to_csv(self, path: str | Path) -> Path:
        """Write a CSV with study metadata and return its path."""
        path = Path(path)
        df = self.estimates()
        df.insert(0, "task", self.task)
        df.insert(0, "dataset", self.dataset)
        df.insert(0, "model", self.model_name)
        df.to_csv(path, index=False)
        return path

    def to_latex(self, path: str | Path | None = None) -> str:
        """Return a LaTeX summary table and optionally save it."""
        df = self.estimates()
        lines = [
            r"\begin{tabular}{lrrcc}",
            r"\hline",
            r"Quantity & Mean & SE & 95\% $t$-CI & 95\% BCa CI \\",
            r"\hline",
        ]
        for _, r in df.iterrows():
            q = r["quantity"].split(" (")[0].replace("Delta_w", r"$\Delta_w$").replace("Delta_r", r"$\Delta_r$")
            q = q.replace("M = $\\Delta_w$ - $\\Delta_r$", r"$M$")
            lines.append(f"{q} & {r['mean']:+.4f} & {r['se']:.4f} & [{r['t_ci_lo']:+.4f}, {r['t_ci_hi']:+.4f}] & "
                         f"[{r['bca_ci_lo']:+.4f}, {r['bca_ci_hi']:+.4f}] \\\\")
        lines += [r"\hline", r"\end{tabular}"]
        if isinstance(self.lift, LiftResult) and self.lift.metric == "brier":
            lines.insert(0, "% Lift estimated using Brier score")
        tex = "\n".join(lines)
        if path is not None:
            Path(path).write_text(tex, encoding="utf-8")
        return tex

    def to_markdown(self, path: str | Path | None = None) -> str:
        """Return the Markdown report and optionally save it."""
        if isinstance(self.lift, AuditResult):
            blocks = [f"# AVAIL Card: {self.model_name}", f"{self.dataset} | {self.task} | {self.lift.mode}"]
            blocks.extend(f"## {i}. {title}\n\n{body}"
                          for i, (title, body) in enumerate(self._generalized_sections(self.lift).items(), 1))
            report = "\n\n".join(blocks) + "\n"
            if path is not None:
                Path(path).write_text(report, encoding="utf-8")
            return report
        est = self.estimates()
        md = [f"# AVAIL Card: {self.model_name}", "",
              f"- **Dataset:** {self.dataset}", f"- **Task:** {self.task}",
              f"- **Windows / participants:** {self.lift.n_windows} / {self.lift.n_participants}",
              f"- **Created:** {self.created}"]
        md += [f"- **{k}:** {v}" for k, v in self.notes.items()]
        md += ["", f"## Incremental and reference-sensitive lift (held-out {self._loss_description})", "",
               "| Quantity | Mean | SE | 95% t-CI | 95% BCa CI | n |", "|---|---:|---:|---|---|---:|"]
        for _, r in est.iterrows():
            md.append(f"| {r['quantity']} | {r['mean']:+.4f} | {r['se']:.4f} | [{r['t_ci_lo']:+.4f}, {r['t_ci_hi']:+.4f}] | "
                      f"[{r['bca_ci_lo']:+.4f}, {r['bca_ci_hi']:+.4f}] | {int(r['n_participants'])} |")
        if warning := self.lift.meta.get("prediction_warning"):
            md += ["", str(warning)]
        if np.isfinite(self.lift.reference_share):
            md += ["", f"Descriptive ratio of reference-sensitive to wrist lift (M / Delta_w): {self.lift.reference_share:.1%}"]
        md += ["", "Pooled out-of-fold AUROC: " + ", ".join(f"{k} = {v:.3f}" for k, v in self.lift.auroc.items()),
               "(w = wrist baseline, wz = wrist baseline + representation, r = reference baseline, rz = reference + representation)"]
        if self.specificity is not None:
            md += ["", "## Specificity against alternative conditions", "", _md_table(self.specificity.table.round(3))]
        if self.coverage is not None:
            gaps = self.coverage.gaps
            md += ["", f"## Validation coverage for '{self.coverage.claim}'", "",
                   "Requirements met by no cohort in the atlas: " + (", ".join(gaps) if gaps else "none")]
        v = plain_verdict(self.lift)
        md += ["", "## Plain-English verdict", "", f"**{v.headline}.** {v.explanation}"]
        md += ["", "## Reading", ""] + [f"- {s}" for s in _interpret(self.lift.delta_w, self.lift.delta_r, self.lift.M)]
        uncertainty = UNCERTAINTY_NOTE if self.lift.metric == "logloss" else UNCERTAINTY_NOTE.replace("log-loss", "Brier score")
        md += ["", f"_{uncertainty}_", ""]
        text = "\n".join(md)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    # ------------------------------------------------------------------ figure
    def to_figure(self, path: str | Path | None = None, dpi: int = 200) -> Figure:
        """Return the AVAIL plot and save it when a path is supplied."""
        if isinstance(self.lift, AuditResult):
            return self._generalized_figure(self.lift, path, dpi)
        import matplotlib
        if path is not None:
            matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt

        est = self.estimates()
        fig = plt.figure(figsize=(7.0, 4.6), dpi=dpi)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.36, 0.40, 0.58, 0.40])
        labels = ["$\\Delta_w$ (wrist)", "$\\Delta_r$ (reference)", "$M$"][: len(est)]
        colors = ["#257de0", "#f47230", "#191919"][: len(est)]
        ypos = np.arange(len(est))[::-1]
        for yv, (_, r), c in zip(ypos, est.iterrows(), colors):
            ax.plot([r["bca_ci_lo"], r["bca_ci_hi"]], [yv, yv], color=c, lw=2, solid_capstyle="round")
            ax.plot([r["t_ci_lo"], r["t_ci_hi"]], [yv - 0.18, yv - 0.18], color=c, lw=1, alpha=0.6)
            ax.plot(r["mean"], yv, "o", color=c, ms=8, mec="white", mew=1.5)
            ax.text(1.02, yv, f"{r['mean']:+.3f} [{r['bca_ci_lo']:+.3f}, {r['bca_ci_hi']:+.3f}]",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="#191919")
        ax.axvline(0, color="#666666", lw=0.8, ls="--")
        ax.set_yticks(ypos, labels, fontsize=9)
        label = "log-loss lift (nats)" if self.lift.metric == "logloss" else "Brier score lift"
        ax.set_xlabel(f"Held-out {label} (thick: 95% BCa CI, thin: 95% t-CI)", fontsize=8, color="#666666")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors="#666666")
        fig.text(0.04, 0.93, f"AVAIL Card: {self.model_name}", fontsize=13, weight="bold", color="#191919")
        fig.text(0.04, 0.875, f"{self.dataset} | {self.task} | {self.lift.n_participants} participants, "
                              f"{self.lift.n_windows} windows | {self.created}", fontsize=8, color="#666666")
        v = plain_verdict(self.lift)
        status = {"success": "#0aac23", "warning": "#fbb315", "info": "#666666", "error": "#dc3c3d"}[v.level]
        fig.text(0.04, 0.838, "●", fontsize=11, color=status, va="center")  # status mark; the text stays ink
        fig.text(0.065, 0.838, f"Verdict: {v.headline}", fontsize=9, weight="bold", color="#191919", va="center")
        reading = _interpret(self.lift.delta_w, self.lift.delta_r, self.lift.M)
        import textwrap
        y0 = 0.27
        for s in reading:
            wrapped = textwrap.fill(s, 110)
            fig.text(0.04, y0, "- " + wrapped, fontsize=7.2, color="#191919", va="top")
            y0 -= 0.045 * (wrapped.count("\n") + 1) + 0.01
        if path is not None:
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
        return fig
