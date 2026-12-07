"""PDF report generation (reportlab)."""

import textwrap
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _num(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _wrap_code(code: str, width: int = 100) -> str:
    lines = []
    for line in code.splitlines():
        if len(line) <= width:
            lines.append(line)
        else:
            indent = len(line) - len(line.lstrip())
            lines.extend(
                textwrap.wrap(
                    line,
                    width=width,
                    subsequent_indent=" " * (indent + 4),
                    break_long_words=True,
                    replace_whitespace=False,
                )
                or [""]
            )
    return "\n".join(lines)


def _table(data, col_widths=None, header=True):
    table = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3b5c")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
        ]
    table.setStyle(TableStyle(style))
    return table


def build_report(
    path,
    objective: str,
    success: bool,
    profile: str,
    plan: str,
    eda: dict,
    metrics: dict,
    narrative: str,
    figures: list,
    codes: dict,
    error: str = "",
    stage: str = "",
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10, textColor=colors.grey)
    bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=2)
    h1, h2 = styles["Heading1"], styles["Heading2"]
    code_style = ParagraphStyle("code", fontName="Courier", fontSize=6.5, leading=8)
    red = ParagraphStyle("red", parent=body, textColor=colors.HexColor("#b00020"))

    story = [
        Paragraph("Agentic Data Scientist - Analysis Report", styles["Title"]),
        Paragraph(f"Generated on {datetime.now():%Y-%m-%d %H:%M}", small),
        Spacer(1, 10),
        Paragraph("Objective", h1),
        Paragraph(escape(objective), body),
    ]

    # ---- status / narrative
    if not success:
        story += [
            Paragraph("Run status: INCOMPLETE", h2),
            Paragraph(
                escape(
                    f"The agent could not finish the '{stage}' stage within the allowed number of "
                    "debugging attempts. Partial results (if any) are shown below."
                ),
                red,
            ),
        ]
        if error:
            story.append(Preformatted(_wrap_code(error[-1500:], 100), code_style))
    elif narrative.strip():
        story.append(Spacer(1, 6))
        for raw in narrative.splitlines():
            line = raw.strip().replace("**", "").lstrip("#").strip()
            if not line:
                continue
            if line.endswith(":") and len(line) < 60:
                story.append(Paragraph(escape(line.rstrip(":")), h2))
            elif line.startswith(("- ", "* ", "\u2022 ")):
                story.append(Paragraph(escape(line[2:]), bullet, bulletText="\u2022"))
            else:
                story.append(Paragraph(escape(line), body))

    # ---- plan
    if plan:
        story.append(Paragraph("Analysis plan", h1))
        for line in plan.splitlines():
            story.append(Paragraph(escape(line), body))

    # ---- dataset & cleaning
    story.append(Paragraph("Dataset and cleaning", h1))
    if eda:
        rows = [
            ["Rows (before -> after)", f"{eda.get('rows_before', '-')} -> {eda.get('rows_after', '-')}"],
            ["Columns (before -> after)", f"{eda.get('cols_before', '-')} -> {eda.get('cols_after', '-')}"],
            ["Duplicates removed", str(eda.get("duplicates_removed", "-"))],
            ["Missing values left", str(eda.get("missing_after_total", "-"))],
            ["Target", str(eda.get("target", "-"))],
        ]
        dropped = eda.get("dropped_columns")
        if dropped:
            rows.append(["Dropped columns", ", ".join(map(str, dropped))[:120]])
        story.append(_table([["Item", "Value"]] + rows, [6 * cm, 10 * cm]))

        steps = eda.get("cleaning_steps")
        if isinstance(steps, list) and steps:
            story.append(Paragraph("Cleaning steps performed", h2))
            for step in steps:
                story.append(Paragraph(escape(str(step)), bullet, bulletText="\u2022"))

        dist = eda.get("target_distribution")
        if isinstance(dist, dict) and dist:
            story.append(Paragraph("Target distribution", h2))
            story.append(
                _table([["Class", "Count"]] + [[str(k), str(v)] for k, v in dist.items()], [6 * cm, 4 * cm])
            )

        missing = eda.get("missing_before")
        if isinstance(missing, dict):
            top = sorted(((k, v) for k, v in missing.items() if v), key=lambda kv: -kv[1])[:15]
            if top:
                story.append(Paragraph("Missing values before cleaning", h2))
                story.append(
                    _table([["Column", "Missing"]] + [[str(k), str(v)] for k, v in top], [8 * cm, 4 * cm])
                )
    else:
        story.append(Paragraph("No cleaning summary was produced.", body))

    # ---- models
    models = metrics.get("models") if isinstance(metrics, dict) else None
    if models:
        story.append(PageBreak())
        story.append(Paragraph("Model comparison", h1))
        story.append(
            Paragraph(
                escape(
                    f"Task: {metrics.get('task_type', '-')}  |  primary metric (CV): "
                    f"{metrics.get('primary_metric', '-')}  |  train/test rows: "
                    f"{metrics.get('n_train', '-')}/{metrics.get('n_test', '-')}"
                ),
                body,
            )
        )
        metric_names = []
        for m in models:
            for key in (m.get("test") or {}):
                if key not in metric_names:
                    metric_names.append(key)
        metric_names = metric_names[:6]
        rows = [["Model", "CV mean", "CV std"] + metric_names]
        for m in models:
            test = m.get("test") or {}
            rows.append(
                [str(m.get("name", "?")), _num(m.get("cv_mean")), _num(m.get("cv_std"))]
                + [_num(test.get(k)) for k in metric_names]
            )
        story.append(Spacer(1, 6))
        story.append(_table(rows))
        story.append(Spacer(1, 6))
        story.append(Paragraph(f"<b>Best model:</b> {escape(str(metrics.get('best_model', '-')))}", body))

        failed = [m for m in models if m.get("error")]
        for m in failed:
            story.append(Paragraph(escape(f"{m.get('name')}: failed - {str(m['error'])[:150]}"), small))

        fi = metrics.get("feature_importance")
        if isinstance(fi, list) and fi:
            story.append(Paragraph("Top features (best model)", h2))
            story.append(
                _table(
                    [["Feature", "Importance"]]
                    + [[str(f.get("feature", "?"))[:60], _num(f.get("importance"))] for f in fi[:15]],
                    [10 * cm, 4 * cm],
                )
            )

    # ---- figures
    if figures:
        story.append(PageBreak())
        story.append(Paragraph("Figures", h1))
        for fig in figures[:12]:
            try:
                iw, ih = ImageReader(str(fig)).getSize()
            except Exception:
                continue
            w = min(15 * cm, float(iw))
            h = w * ih / iw
            if h > 11 * cm:
                h = 11 * cm
                w = h * iw / ih
            story.append(Image(str(fig), width=w, height=h))
            story.append(Paragraph(escape(Path(fig).stem.replace("_", " ")), small))
            story.append(Spacer(1, 8))

    # ---- appendix
    story.append(PageBreak())
    story.append(Paragraph("Appendix - dataset profile", h1))
    story.append(Preformatted(_wrap_code(profile, 100), code_style))
    for name, code in codes.items():
        story.append(PageBreak())
        story.append(Paragraph(f"Appendix - generated code ({name} stage)", h1))
        story.append(Preformatted(_wrap_code(code, 100), code_style))

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="Agentic Data Scientist Report",
    )
    doc.build(story)
    return path
