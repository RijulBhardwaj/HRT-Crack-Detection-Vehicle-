"""Printable HTML inspection report (self-contained; use the browser's Print > Save as PDF)."""

import base64
import html
import io
from datetime import datetime

import pandas as pd

DISCLAIMER = (
    "Automated screening aid. Severity is a heuristic from model probability and Grad-CAM area, "
    "not an engineering rating. The model was trained on concrete wall crops and is not validated on "
    "asphalt; a person must confirm findings on site."
)


def _b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def build_html(df: pd.DataFrame, title: str = "Road Crack Inspection Report", threshold: float = 0.5) -> str:
    counts = df["severity"].value_counts()
    summary = "".join(
        f"<li>{s}: <b>{int(counts.get(s, 0))}</b></li>" for s in ["high", "medium", "low", "none"]
    )
    order = {"high": 0, "medium": 1, "low": 2, "none": 3}
    rows = []
    for _, r in (
        df.assign(_o=df["severity"].map(order).fillna(4))
        .sort_values(["_o", "crack_probability"], ascending=[True, False])
        .iterrows()
    ):
        img = (
            f'<img src="data:image/jpeg;base64,{_b64(r["thumb"])}" width="72">'
            if r.get("thumb") is not None
            else ""
        )
        loc = f"{r['lat']:.5f}, {r['lon']:.5f}" if pd.notna(r["lat"]) else "n/a"
        p = "n/a" if pd.isna(r["crack_probability"]) else f"{r['crack_probability']:.1%}"
        rows.append(
            f'<tr class="{html.escape(str(r["severity"]).split(":")[0])}"><td>{img}</td><td>{html.escape(str(r["file"]))}</td>'
            f"<td>{p}</td><td>{html.escape(str(r['severity']))}</td><td>{loc}</td><td>{r['time'] or 'n/a'}</td></tr>"
        )
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:14px sans-serif;margin:24px;color:#222}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:4px 6px;text-align:left}}tr.high{{background:#fde2e2}}tr.medium{{background:#fff0d6}}
tr.low{{background:#fffbd6}}.note{{color:#555;font-size:12px}}@media print{{tr{{page-break-inside:avoid}}}}</style></head><body>
<h1>{html.escape(title)}</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M} &middot; {len(df)} photos &middot; crack threshold {threshold:.2f}</p>
<ul>{summary}</ul><p class="note">{DISCLAIMER}</p>
<table><tr><th>Photo</th><th>File</th><th>Crack prob.</th><th>Severity</th><th>Lat, Lon</th><th>Taken</th></tr>{"".join(rows)}</table>
</body></html>"""
