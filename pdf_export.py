"""
pdf_export.py — Rich PDF report generator
Produces a colourful, data-dense district report card with:
  • Rendered WB bubble map (matplotlib)
  • Key metrics table
  • Time-series chart
  • Peer comparison table
  • GS algorithm output
  • Policy recommendations
  • Confidence indicator
"""

import io
from datetime import datetime
from typing import List, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, HRFlowable, KeepTogether,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# ─── Matplotlib helpers ────────────────────────────────────────────────────────

def _cd_color(cd: float) -> str:
    if cd < 40:  return "#E74C3C"
    if cd < 60:  return "#E67E22"
    if cd < 75:  return "#F1C40F"
    return               "#27AE60"


def render_map_image(all_df: pd.DataFrame, highlight: str) -> io.BytesIO:
    """Render WB bubble map as a matplotlib PNG for PDF embedding."""
    fig, ax = plt.subplots(figsize=(8, 9), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    latest = all_df[all_df.year == 2023].copy()
    max_dep = latest["deposits_cr"].max()

    for _, row in latest.iterrows():
        c     = _cd_color(row["cd_ratio"])
        size  = max(60, (row["deposits_cr"] / max_dep) * 700)
        is_hl = row["district"] == highlight
        ax.scatter(
            row["lon"], row["lat"],
            s=size, c=c,
            alpha=1.0 if is_hl else 0.72,
            edgecolors="white" if is_hl else c,
            linewidths=2.5 if is_hl else 0.6,
            zorder=4 if is_hl else 3,
        )
        ax.annotate(
            row["district"],
            (row["lon"], row["lat"]),
            textcoords="offset points", xytext=(6, 3),
            fontsize=5.8, color="white",
            alpha=1.0 if is_hl else 0.80,
            weight="bold" if is_hl else "normal",
        )

    # Highlight label
    hl_row = latest[latest.district == highlight].iloc[0]
    ax.annotate(
        f"► {highlight}  {hl_row['cd_ratio']:.1f}%",
        (hl_row["lon"], hl_row["lat"]),
        textcoords="offset points", xytext=(8, -14),
        fontsize=7, color="#4FC3F7", weight="bold",
        arrowprops=dict(arrowstyle="->", color="#4FC3F7", lw=1.2),
    )

    # Legend
    patches = [
        mpatches.Patch(color="#E74C3C", label="Critical  (<40%)"),
        mpatches.Patch(color="#E67E22", label="Below Target  (40–60%)"),
        mpatches.Patch(color="#F1C40F", label="Adequate  (60–75%)"),
        mpatches.Patch(color="#27AE60", label="Optimal  (>75%)"),
    ]
    legend = ax.legend(
        handles=patches, loc="lower left", fontsize=6.5,
        framealpha=0.85, facecolor="#1a1a2e",
        labelcolor="white", edgecolor="#444",
    )

    ax.set_xlim(85.5, 90.5)
    ax.set_ylim(21.0, 28.2)
    ax.set_title(
        "West Bengal Districts — CD Ratio (2023)\n"
        "Bubble size ∝ Deposit volume",
        color="white", fontsize=11, weight="bold", pad=10,
    )
    ax.set_xlabel("Longitude", color="#777", fontsize=8)
    ax.set_ylabel("Latitude",  color="#777", fontsize=8)
    ax.tick_params(colors="#777", labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor("#2a2a3a")
    ax.grid(True, alpha=0.12, color="white", linestyle="--")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="#0d1117")
    buf.seek(0)
    plt.close(fig)
    return buf


def render_timeseries_image(ts: pd.DataFrame) -> io.BytesIO:
    """Render 2019–2023 CD ratio trend as a matplotlib PNG."""
    fig, ax = plt.subplots(figsize=(7.5, 3.5), facecolor="#0d1117")
    ax.set_facecolor("#1a1a2e")

    ax.fill_between(ts["year"], ts["cd_ratio"], alpha=0.18, color="#4FC3F7")
    ax.plot(ts["year"], ts["cd_ratio"], color="#4FC3F7", lw=2.5,
            marker="o", ms=7, mfc="white", mec="#4FC3F7", label="CD Ratio")

    ax.axhline(60, color="#27AE60", ls="--", lw=1.4, alpha=0.8, label="Target 60%")
    ax.axhline(40, color="#E74C3C", ls="--", lw=1.2, alpha=0.65, label="Critical 40%")

    for _, r in ts.iterrows():
        ax.annotate(
            f"{r['cd_ratio']:.1f}%",
            (r["year"], r["cd_ratio"]),
            textcoords="offset points", xytext=(0, 11),
            fontsize=8, color="white", ha="center",
        )

    ax.set_xlabel("Year", color="#aaa", fontsize=9)
    ax.set_ylabel("CD Ratio (%)", color="#aaa", fontsize=9)
    ax.set_title("CD Ratio Trend (2019–2023)", color="white", fontsize=11, weight="bold")
    ax.legend(fontsize=8, framealpha=0.5, facecolor="#111", labelcolor="white")
    ax.tick_params(colors="#aaa", labelsize=8)
    ax.set_ylim(max(0, ts["cd_ratio"].min() - 12), min(100, ts["cd_ratio"].max() + 15))
    ax.set_xticks(ts["year"].tolist())
    for sp in ax.spines.values(): sp.set_edgecolor("#2a2a3a")
    ax.grid(True, alpha=0.15, color="white", ls="--")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="#0d1117")
    buf.seek(0)
    plt.close(fig)
    return buf


def render_peer_chart(district: str, row: "pd.Series", peers: pd.DataFrame) -> io.BytesIO:
    """Horizontal bar chart comparing district to peers."""
    combined = pd.concat([
        pd.DataFrame([{"district": district, "cd_ratio": row["cd_ratio"], "current": True}]),
        peers[["district", "cd_ratio"]].assign(current=False),
    ], ignore_index=True)
    combined = combined.sort_values("cd_ratio")

    fig, ax = plt.subplots(figsize=(7, max(2.5, len(combined) * 0.55)), facecolor="#0d1117")
    ax.set_facecolor("#1a1a2e")

    bar_colors = [
        "#4FC3F7" if r["current"] else _cd_color(r["cd_ratio"])
        for _, r in combined.iterrows()
    ]
    bars = ax.barh(combined["district"], combined["cd_ratio"],
                   color=bar_colors, height=0.6, edgecolor="#333")

    for bar, (_, r) in zip(bars, combined.iterrows()):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{r['cd_ratio']:.1f}%", va="center", fontsize=8, color="white")

    ax.axvline(60, color="#27AE60", ls="--", lw=1.3, alpha=0.8, label="Target 60%")
    ax.axvline(40, color="#E74C3C", ls="--", lw=1.0, alpha=0.65, label="Critical 40%")

    ax.set_xlabel("CD Ratio (%)", color="#aaa", fontsize=8)
    ax.set_title("Peer District Comparison", color="white", fontsize=10, weight="bold")
    ax.tick_params(colors="#aaa", labelsize=8)
    ax.legend(fontsize=7, framealpha=0.4, facecolor="#111", labelcolor="white")
    for sp in ax.spines.values(): sp.set_edgecolor("#2a2a3a")
    ax.grid(True, alpha=0.1, color="white", axis="x")
    ax.set_xlim(0, max(90, combined["cd_ratio"].max() + 15))

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="#0d1117")
    buf.seek(0)
    plt.close(fig)
    return buf


# ─── ReportLab styles ─────────────────────────────────────────────────────────

def _make_styles():
    base = getSampleStyleSheet()

    styles = {
        "doc_title": ParagraphStyle(
            "doc_title", parent=base["Normal"],
            fontSize=22, textColor=colors.HexColor("#1565C0"),
            alignment=TA_CENTER, spaceAfter=4, fontName="Helvetica-Bold",
        ),
        "doc_sub": ParagraphStyle(
            "doc_sub", parent=base["Normal"],
            fontSize=10, textColor=colors.HexColor("#546E7A"),
            alignment=TA_CENTER, spaceAfter=10,
        ),
        "section": ParagraphStyle(
            "section", parent=base["Normal"],
            fontSize=12, textColor=colors.white,
            fontName="Helvetica-Bold",
            backColor=colors.HexColor("#1565C0"),
            leftIndent=6, rightIndent=6,
            spaceBefore=12, spaceAfter=6,
            borderPad=6,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"],
            fontSize=9, textColor=colors.HexColor("#333"),
            spaceAfter=4, leading=14,
        ),
        "policy_head": ParagraphStyle(
            "policy_head", parent=base["Normal"],
            fontSize=10, textColor=colors.HexColor("#0d47a1"),
            fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=3,
        ),
        "policy_body": ParagraphStyle(
            "policy_body", parent=base["Normal"],
            fontSize=8.5, textColor=colors.HexColor("#444"),
            spaceAfter=3, leading=13, leftIndent=12,
        ),
        "footer": ParagraphStyle(
            "footer", parent=base["Normal"],
            fontSize=7, textColor=colors.HexColor("#999"),
            alignment=TA_CENTER,
        ),
    }
    return styles


# ─── Main PDF builder ─────────────────────────────────────────────────────────

def generate_pdf(
    district: str,
    row: "pd.Series",
    ts_data: pd.DataFrame,
    peers: pd.DataFrame,
    policies: List[Dict],
    gs_row: "pd.Series",
    all_data: pd.DataFrame,
    year: int,
) -> bytes:
    """Assemble and return the full district PDF as bytes."""
    from core import cd_status

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=1.5*cm, rightMargin=1.5*cm,
        topMargin=1.5*cm, bottomMargin=1.5*cm,
    )
    S = _make_styles()
    story = []

    # ── PAGE HEADER ──────────────────────────────────────────────────────────
    story.append(Paragraph("West Bengal Credit Intelligence Report", S["doc_title"]))
    status_label, status_color = cd_status(row["cd_ratio"])
    story.append(Paragraph(
        f"<b>{district}</b>  ·  {row['type']}  ·  CD Status: "
        f"<font color='{status_color}'><b>{status_label}</b></font>  ·  Year: {year}  ·  "
        f"Generated: {datetime.now().strftime('%d %b %Y %H:%M')}",
        S["doc_sub"],
    ))
    story.append(HRFlowable(width="100%", thickness=2,
                             color=colors.HexColor("#1565C0"), spaceAfter=10))

    # ── KEY METRICS ──────────────────────────────────────────────────────────
    story.append(Paragraph("📊  Key Financial Metrics", S["section"]))

    bpl = (row["banks"] / row["population"]) * 100000
    metrics = [
        ["Metric", "Value", "RBI Benchmark"],
        ["Credit Deployed",       f"₹{row['credit_cr']:>12,.0f} Cr",  "—"],
        ["Total Deposits",        f"₹{row['deposits_cr']:>12,.0f} Cr", "—"],
        ["CD Ratio",              f"{row['cd_ratio']:.1f} %",           "≥ 60 %"],
        ["Status",                status_label,                         "—"],
        ["Bank Branches",         str(int(row["banks"])),               "—"],
        ["Branches / lakh pop.",  f"{bpl:.1f}",                        "≥ 7"],
        ["Registered Industries", str(int(row["industries"])),          "—"],
        ["Population",            f"{row['population']:,}",            "—"],
        ["Area",                  f"{row['area_sqkm']:,} sq.km",       "—"],
    ]

    mt = Table(metrics, colWidths=[5.5*cm, 5*cm, 6*cm])
    mt.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#0d47a1")),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",    (0, 0), (-1, 0),  10),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EEF5FB"), colors.white]),
        ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
        ("FONTSIZE",    (0, 1), (-1, -1), 9),
        ("PADDING",     (0, 0), (-1, -1), 6),
        # Highlight CD ratio row
        ("BACKGROUND",  (0, 3), (-1, 3),  colors.HexColor("#E3F2FD")),
        ("FONTNAME",    (0, 3), (-1, 3),  "Helvetica-Bold"),
    ]))
    story.append(mt)
    story.append(Spacer(1, 10))

    # ── STATE MAP ────────────────────────────────────────────────────────────
    story.append(Paragraph("🗺️  West Bengal Districts — CD Ratio Overview (2023)", S["section"]))
    story.append(Spacer(1, 4))
    map_buf = render_map_image(all_data, highlight=district)
    story.append(Image(map_buf, width=14*cm, height=15.5*cm, hAlign="CENTER"))
    story.append(Spacer(1, 6))

    # ── TIME SERIES ─────────────────────────────────────────────────────────
    story.append(Paragraph("📈  CD Ratio Trend (2019–2023)", S["section"]))
    story.append(Spacer(1, 4))
    ts_buf = render_timeseries_image(ts_data)
    story.append(Image(ts_buf, width=14*cm, height=6.5*cm, hAlign="CENTER"))
    story.append(Spacer(1, 6))

    # ── PEER COMPARISON ─────────────────────────────────────────────────────
    story.append(Paragraph("🔄  Peer District Comparison", S["section"]))
    story.append(Spacer(1, 4))

    # Chart
    peer_chart_buf = render_peer_chart(district, row, peers)
    story.append(Image(peer_chart_buf, width=14*cm, height=max(4*cm, len(peers)*1.2*cm + 2*cm),
                        hAlign="CENTER"))
    story.append(Spacer(1, 4))

    # Table
    peer_hdr = [["District", "Type", "CD Ratio", "vs. 60% Target", "Banks", "Industries"]]
    diff = row["cd_ratio"] - 60
    peer_rows = [[
        f"► {district}  (this)",
        row["type"], f"{row['cd_ratio']:.1f} %",
        f"+{diff:.1f}%" if diff >= 0 else f"{diff:.1f}%",
        str(int(row["banks"])), str(int(row["industries"])),
    ]]
    for _, pr in peers.iterrows():
        pd_ = pr["cd_ratio"] - 60
        peer_rows.append([
            pr["district"], pr["type"], f"{pr['cd_ratio']:.1f} %",
            f"+{pd_:.1f}%" if pd_ >= 0 else f"{pd_:.1f}%",
            str(int(pr["banks"])), str(int(pr["industries"])),
        ])

    pt = Table(peer_hdr + peer_rows, colWidths=[5*cm, 3*cm, 2.5*cm, 3*cm, 1.8*cm, 2.2*cm])
    pt.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#37474F")),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("BACKGROUND",  (0, 1), (-1, 1),  colors.HexColor("#E8F5E9")),
        ("FONTNAME",    (0, 1), (-1, 1),  "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.HexColor("#FAFAFA"), colors.white]),
        ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#CFD8DC")),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE",    (0, 0), (-1, -1), 8.5),
        ("PADDING",     (0, 0), (-1, -1), 6),
    ]))
    story.append(pt)
    story.append(Spacer(1, 10))

    # ── GS ALGORITHM OUTPUT ──────────────────────────────────────────────────
    story.append(Paragraph("⚡  Gale-Shapley Allocation Model Output", S["section"]))

    gs_data = [
        ["Parameter", "Value"],
        ["Current Credit",                  f"₹{gs_row['credit_cr']:,.0f} Cr"],
        ["Credit Gap (to 60 % target)",      f"₹{gs_row['credit_gap']:,.0f} Cr"],
        ["GS-Recommended Allocation",        f"₹{gs_row['potential_credit_cr']:,.0f} Cr"],
        ["Post-Allocation Credit",           f"₹{gs_row['post_gs_credit']:,.0f} Cr"],
        ["Post-Allocation CD Ratio",         f"{gs_row['post_gs_cd']:.1f} %"],
        ["CD Improvement",                   f"+{gs_row['gs_improvement']:.1f} %"],
        ["Bank Preference Score",            f"{gs_row['bank_score']:.0f} / 100"],
        ["District Demand Score",            f"{gs_row['district_score']:.0f} / 100"],
    ]
    gt = Table(gs_data, colWidths=[9*cm, 8*cm])
    gt.setStyle(TableStyle([
        ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#4A148C")),
        ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F3E5F5"), colors.white]),
        ("GRID",        (0, 0), (-1, -1), 0.4, colors.HexColor("#CE93D8")),
        ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE",    (0, 0), (-1, -1), 9),
        ("PADDING",     (0, 0), (-1, -1), 7),
    ]))
    story.append(gt)
    story.append(Spacer(1, 10))

    # ── POLICY RECOMMENDATIONS ──────────────────────────────────────────────
    story.append(Paragraph("🎯  Policy Recommendations", S["section"]))
    story.append(Spacer(1, 6))

    for i, p in enumerate(policies, 1):
        block = []
        block.append(Paragraph(
            f"{i}.  [{p['priority']}]  {p['category']}",
            S["policy_head"],
        ))
        block.append(Paragraph(f"<b>Action:</b>  {p['action']}", S["policy_body"]))
        block.append(Paragraph(f"<b>Policy Reference:</b>  {p['policy_ref']}", S["policy_body"]))
        block.append(Paragraph(f"<b>Expected Impact:</b>  {p['impact']}", S["policy_body"]))
        block.append(HRFlowable(width="100%", thickness=0.4,
                                 color=colors.HexColor("#CFD8DC"), spaceAfter=4))
        story.append(KeepTogether(block))

    # ── CONFIDENCE ──────────────────────────────────────────────────────────
    story.append(Spacer(1, 6))
    conf_pct = int(row["confidence"] * 100)
    conf_bg  = "#E8F5E9" if conf_pct >= 85 else "#FFF8E1" if conf_pct >= 70 else "#FFEBEE"
    conf_txt = (
        "High — based on published RBI BSR district returns."
        if conf_pct >= 85 else
        "Moderate — some values estimated from state-level aggregates. Verify against latest BSR."
        if conf_pct >= 70 else
        "Lower — district data partially estimated. Cross-check with SLBC / NABARD reports."
    )
    story.append(Paragraph(
        f"<b>Data Confidence Score: {conf_pct} %</b>  —  {conf_txt}",
        ParagraphStyle(
            "conf", parent=S["body"], fontSize=8.5,
            backColor=colors.HexColor(conf_bg),
            borderPad=6, leading=13,
        ),
    ))

    # ── FOOTER ───────────────────────────────────────────────────────────────
    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#546E7A")))
    story.append(Paragraph(
        f"WB Credit Intelligence Dashboard  ·  Data: RBI BSR (Synthetic Demo)  ·  "
        f"Algorithm: Adapted Gale-Shapley  ·  {datetime.now().strftime('%d %b %Y %H:%M')}",
        S["footer"],
    ))

    doc.build(story)
    return buf.getvalue()
