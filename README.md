# AVAIL — Auditing Incremental Predictive Validity Under Imperfect Measurement

**Live Interactive Demo:** [https://mahmoudsajjadi.github.io/avail/](https://mahmoudsajjadi.github.io/avail/)

> *Incremental predictive lift is evidence about the baseline as well as about the model.*

When a wearable or physiological model outperforms a conventional baseline, the gain can come from recovering information that the noisy baseline missed—not necessarily from new information about the target psychological or clinical construct. **AVAIL** (`avail-physio`) contrasts held-out predictive lift over an operational baseline ($B_o$) and a higher-fidelity reference ($B_r$) and packages the result into a reproducible **AVAIL Card**.

<p align="center">
  <img src="docs/fig_overview.png" alt="AVAIL reference-degradation curves" width="640" />
</p>

## Quickstart (3 Lines of Python)

```bash
pip install -e .
```

```python
from avail_physio import audit

res = audit(outcome=y, representation=Z, baseline=B_operational, reference=B_reference, groups=subject_ids)
print(res.summary())
```

## Interactive Web Panel (Local Streamlit)

```bash
streamlit run app/app.py
```

## License & Citation
Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
