"""
JIVA Consolidated Report Generator.
Generates multi-format diagnostic screening reports from a unified AggregatedResult:
- PDF (ReportLab in-memory flowables)
- DOCX (python-docx editable document)
- JSON (structured audit-ready machine payload)
- HTML (responsive self-contained styled report)
Preserves original findings, disclaimers, and never invents missing data.
"""

import html
import io
import json

# ReportLab imports
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

# python-docx imports
import docx
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

from agent.schemas import AggregatedResult, ModuleStatus


class ReportGenerator:
    """Multi-format consolidated report generator for JIVA."""

    @staticmethod
    def _esc(val: object) -> str:
        """Escapes XML/HTML special characters for ReportLab Paragraph and HTML safety."""
        if val is None:
            return "N/A"
        return html.escape(str(val), quote=False)

    # -------------------------------------------------------------
    # 1. JSON EXPORT
    # -------------------------------------------------------------
    def generate_json(self, result: AggregatedResult, indent: int = 2) -> str:
        """Exports the aggregated result as a structured JSON string."""
        return json.dumps(result.to_dict(), indent=indent, default=str)

    # -------------------------------------------------------------
    # 2. HTML EXPORT
    # -------------------------------------------------------------
    def generate_html(self, result: AggregatedResult) -> str:
        """Exports a self-contained, modern HTML report with full provenance tracking."""
        modules_html = []
        for name, mod in result.module_results.items():
            status_color = "#10B981" if mod.status == ModuleStatus.SUCCESS else "#EF4444"
            status_bg = "#ECFDF5" if mod.status == ModuleStatus.SUCCESS else "#FEF2F2"

            data_rows = "".join(
                f"<tr><td style='padding:6px 12px; font-weight:600; color:#374151; width:35%;'>{self._esc(k)}</td>"
                f"<td style='padding:6px 12px; color:#4B5563;'>{self._esc(v)}</td></tr>"
                for k, v in mod.data.items()
                if k not in ["all_biomarkers", "rppg_signal", "raw_rppg", "time_axis", "psd_freqs", "psd_power"]
            )

            modules_html.append(f"""
            <div style="background:#FFFFFF; border:1px solid #E5E7EB; border-radius:12px; padding:18px; margin-bottom:18px;">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; border-bottom:1px solid #F3F4F6; padding-bottom:10px;">
                    <h3 style="margin:0; font-size:1.15rem; color:#1F2937; text-transform:uppercase; letter-spacing:0.04em;">{self._esc(name)} Analysis</h3>
                    <span style="background:{status_bg}; color:{status_color}; font-weight:700; font-size:0.8rem; padding:4px 10px; border-radius:9999px;">
                        {mod.status.value.upper()}
                    </span>
                </div>
                <p style="color:#4B5563; font-size:0.92rem; line-height:1.5; margin-bottom:12px;"><b>Summary:</b> {self._esc(mod.summary or 'No summary recorded.')}</p>
                {f"<table style='width:100%; border-collapse:collapse; font-size:0.88rem; background:#F9FAFB; border-radius:8px;'>{data_rows}</table>" if data_rows else ""}
                {f"<p style='color:#DC2626; font-size:0.88rem; margin-top:8px;'><b>Error details:</b> {self._esc(mod.error)}</p>" if mod.error else ""}
            </div>
            """)

        correlations_html = "".join(f"<li style='margin-bottom:6px;'>{self._esc(c)}</li>" for c in result.cross_modal_correlations)
        discrepancies_html = "".join(f"<li style='margin-bottom:6px;'>{self._esc(d)}</li>" for d in result.discrepancies)
        actions_html = "".join(f"<li style='margin-bottom:6px;'>{self._esc(a)}</li>" for a in result.recommended_actions)

        # Mode banner & provenance styling
        is_demo = getattr(result, "evaluation_mode", "USER") == "DEMO"
        mode_badge_html = (
            """<div style="background:#FEF3C7; border:1px solid #F59E0B; border-left:5px solid #D97706; padding:12px 18px; border-radius:8px; margin-bottom:16px;">
                <b style="color:#92400E; font-size:1.0rem;">🔬 DEMONSTRATION BENCHMARK EVALUATION ONLY — RESEARCH DEMO DATA</b>
                <p style="color:#B45309; font-size:0.88rem; margin:4px 0 0 0;">
                    This report was generated using pre-configured research demonstration assets.
                    Findings represent experimental benchmark inputs and <b>MUST NOT be interpreted as actual patient clinical findings</b>.
                </p>
            </div>"""
            if is_demo else
            """<div style="background:#ECFDF5; border:1px solid #10B981; border-left:5px solid #059669; padding:12px 18px; border-radius:8px; margin-bottom:16px;">
                <b style="color:#065F46; font-size:1.0rem;">👤 CLINICAL USER EVALUATION — PATIENT DATA</b>
                <p style="color:#047857; font-size:0.88rem; margin:4px 0 0 0;">
                    This report evaluates files explicitly uploaded during the current user clinical screening session.
                </p>
            </div>"""
        )

        # Files evaluated table
        files_evaluated = getattr(result, "files_evaluated", [])
        files_rows = "".join(
            f"<tr><td style='padding:6px 10px; font-weight:600;'>{self._esc(f.get('filename'))}</td>"
            f"<td style='padding:6px 10px; text-transform:uppercase;'>{self._esc(f.get('modality'))}</td>"
            f"<td style='padding:6px 10px;'>{self._esc(f.get('source_type'))}</td>"
            f"<td style='padding:6px 10px; font-weight:700;'>{self._esc(str(f.get('status', '')).upper())}</td></tr>"
            for f in files_evaluated
        )

        incomplete_list = result.failed_modules + result.skipped_modules + result.unavailable_modules
        incomplete_str = ", ".join(incomplete_list).upper() if incomplete_list else "None"

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>JIVA Consolidated Health Screening Report - {result.session_id}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; background:#F9FAFB; color:#1F2937; padding:2rem; max-width:960px; margin:0 auto; line-height:1.6; }}
        .header {{ background:#FFFFFF; border:1px solid #E5E7EB; border-radius:16px; padding:24px; margin-bottom:24px; border-top:5px solid #4B63E6; }}
        .card {{ background:#FFFFFF; border:1px solid #E5E7EB; border-radius:14px; padding:20px; margin-bottom:20px; }}
        h1 {{ margin:0 0 4px 0; color:#1E293B; font-size:1.8rem; font-weight:800; }}
        h2 {{ color:#4B63E6; font-size:1.2rem; border-bottom:1px solid #E5E7EB; padding-bottom:8px; margin-top:0; }}
        .meta-pill {{ font-size:0.85rem; color:#6B7280; }}
        .alert-box {{ background:#FEF3C7; border-left:4px solid #F59E0B; padding:12px 16px; border-radius:8px; font-size:0.88rem; color:#92400E; margin-top:20px; }}
        table.audit-tbl {{ width:100%; border-collapse:collapse; font-size:0.85rem; margin-top:10px; }}
        table.audit-tbl th {{ background:#EDF1FF; color:#1E3A8A; text-align:left; padding:6px 10px; }}
        table.audit-tbl td {{ border-bottom:1px solid #E5E7EB; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>JIVA MULTIMODAL INTELLIGENCE</h1>
        <div class="meta-pill">Consolidated Health-Risk Screening Report &nbsp;|&nbsp; Session: <b>{result.session_id}</b> &nbsp;|&nbsp; Generated: {result.timestamp}</div>
    </div>

    {mode_badge_html}

    <div class="card">
        <h2>Provenance & Modality Audit</h2>
        <div style="font-size:0.9rem; color:#374151; margin-bottom:10px;">
            <b>Evaluation Mode:</b> {"DEMONSTRATION (BENCHMARK DATA)" if is_demo else "USER EVALUATION (PATIENT DATA)"}<br/>
            <b>Data Source Type:</b> {getattr(result, "data_source_type", "Patient Files")}<br/>
            <b>Modalities Requested:</b> {", ".join(result.execution_plan).upper() or "None"}<br/>
            <b>Successfully Executed:</b> {", ".join(result.successful_modules).upper() or "None"}<br/>
            <b>Failed or Skipped:</b> {incomplete_str}
        </div>
        {f'''<table class="audit-tbl">
            <thead><tr><th>File Evaluated</th><th>Modality</th><th>Data Source</th><th>Execution Status</th></tr></thead>
            <tbody>{files_rows}</tbody>
        </table>''' if files_rows else ""}
    </div>

    <div class="card">
        <h2>Overall Analysis Summary</h2>
        <p style="white-space:pre-line; color:#374151;">{self._esc(result.overall_summary)}</p>
        <div style="background:#EDF1FF; border-left:4px solid #4B63E6; padding:12px 16px; border-radius:8px; margin-top:14px;">
            <b style="color:#1E3A8A;">Clinical Screening Impression:</b><br>
            <span style="color:#1E3A8A;">{self._esc(result.clinical_impression)}</span>
        </div>
    </div>

    {f'''<div class="card">
        <h2>Cross-Modality Observations</h2>
        {f"<h4>Correlations & Congruences</h4><ul>{correlations_html}</ul>" if correlations_html else ""}
        {f"<h4>Discrepancies & Divergences</h4><ul>{discrepancies_html}</ul>" if discrepancies_html else ""}
    </div>''' if (correlations_html or discrepancies_html) else ""}

    <div class="card">
        <h2>Individual Modality Results</h2>
        {"".join(modules_html)}
    </div>

    {f'''<div class="card">
        <h2>Recommended Follow-up Actions</h2>
        <ul>{actions_html}</ul>
    </div>''' if actions_html else ""}

    <div class="alert-box">
        <b>Healthcare Disclaimer:</b> {result.disclaimer}
    </div>
</body>
</html>"""
        return html

    # -------------------------------------------------------------
    # 3. DOCX EXPORT
    # -------------------------------------------------------------
    def generate_docx(self, result: AggregatedResult) -> bytes:
        """Exports an editable, cleanly styled DOCX document with provenance tracking."""
        doc = docx.Document()

        is_demo = getattr(result, "evaluation_mode", "USER") == "DEMO"

        # Title & Mode Banner
        title = doc.add_heading("JIVA MEDINTELL", level=0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER

        sub = doc.add_paragraph("Consolidated Multimodal Health-Risk Screening Report")
        sub.alignment = WD_ALIGN_PARAGRAPH.CENTER

        if is_demo:
            demo_warn = doc.add_paragraph("*** DEMONSTRATION BENCHMARK EVALUATION ONLY — RESEARCH DEMO DATA ***\n"
                                          "Findings represent experimental sample inputs and MUST NOT be interpreted as patient clinical findings.")
            demo_warn.alignment = WD_ALIGN_PARAGRAPH.CENTER
            demo_warn.runs[0].bold = True
            demo_warn.paragraph_format.space_after = Pt(12)
        else:
            user_lbl = doc.add_paragraph("[CLINICAL USER EVALUATION — PATIENT DATA]")
            user_lbl.alignment = WD_ALIGN_PARAGRAPH.CENTER
            user_lbl.paragraph_format.space_after = Pt(12)

        # 1. Provenance & Execution Audit Table
        doc.add_heading("1. Provenance & Modality Execution Audit", level=1)
        prov_table = doc.add_table(rows=4, cols=2)
        prov_table.alignment = WD_TABLE_ALIGNMENT.CENTER
        prov_table.rows[0].cells[0].text = f"Evaluation Mode: {'DEMO (Benchmark)' if is_demo else 'USER (Clinical Patient Data)'}"
        prov_table.rows[0].cells[1].text = f"Report ID: {result.session_id}"
        prov_table.rows[1].cells[0].text = f"Execution Timestamp: {result.timestamp}"
        prov_table.rows[1].cells[1].text = f"Data Source: {getattr(result, 'data_source_type', 'Patient Files')}"
        prov_table.rows[2].cells[0].text = f"Requested Modalities: {', '.join(result.execution_plan).upper() or 'None'}"
        prov_table.rows[2].cells[1].text = f"Successfully Executed: {', '.join(result.successful_modules).upper() or 'None'}"

        incomplete = result.failed_modules + result.skipped_modules + result.unavailable_modules
        prov_table.rows[3].cells[0].text = f"Failed / Skipped: {', '.join(incomplete).upper() if incomplete else 'None'}"
        prov_table.rows[3].cells[1].text = f"Coverage: {len(result.successful_modules)} / {len(result.execution_plan)} completed"

        files_evaluated = getattr(result, "files_evaluated", [])
        if files_evaluated:
            doc.add_paragraph().paragraph_format.space_after = Pt(6)
            doc.add_heading("Evaluated Files Inventory", level=2)
            f_table = doc.add_table(rows=1, cols=4)
            f_hdr = f_table.rows[0].cells
            f_hdr[0].text = "Filename"
            f_hdr[1].text = "Modality"
            f_hdr[2].text = "Data Source"
            f_hdr[3].text = "Execution Status"
            for f in files_evaluated:
                row = f_table.add_row().cells
                row[0].text = str(f.get("filename", ""))
                row[1].text = str(f.get("modality", "")).upper()
                row[2].text = str(f.get("source_type", ""))
                row[3].text = str(f.get("status", "")).upper()

        doc.add_paragraph().paragraph_format.space_after = Pt(10)

        # 2. Overall Summary
        doc.add_heading("2. Executive Summary & Clinical Impression", level=1)
        doc.add_paragraph(result.overall_summary)

        callout = doc.add_paragraph()
        run = callout.add_run(f"Clinical Impression: {result.clinical_impression}")
        run.bold = True
        callout.paragraph_format.space_after = Pt(12)

        # 3. Cross-Modality Observations
        if result.cross_modal_correlations or result.discrepancies:
            doc.add_heading("3. Cross-Modality Findings", level=1)
            if result.cross_modal_correlations:
                doc.add_heading("Congruent Observations", level=2)
                for corr in result.cross_modal_correlations:
                    doc.add_paragraph(corr, style="List Bullet")
            if result.discrepancies:
                doc.add_heading("Discrepancies & Divergences", level=2)
                for disc in result.discrepancies:
                    doc.add_paragraph(disc, style="List Bullet")

        # 4. Modality Details
        doc.add_heading("4. Detailed Modality Results", level=1)
        for name, mod in result.module_results.items():
            mod_title = (
                f"Modality: {name.upper()} (Status: {mod.status.value.upper()}) - "
                f"{'Experimental Signal Heuristic' if name == 'audio' else 'Analysis'}"
            )
            doc.add_heading(mod_title, level=2)
            doc.add_paragraph(f"Summary: {mod.summary or 'None'}")

            # Key data points
            if mod.data:
                table = doc.add_table(rows=1, cols=2)
                hdr = table.rows[0].cells
                hdr[0].text = "Metric / Field"
                hdr[1].text = "Evaluated Finding"
                for k, v in mod.data.items():
                    if k not in ["all_biomarkers", "rppg_signal", "raw_rppg", "time_axis", "psd_freqs", "psd_power"]:
                        row = table.add_row().cells
                        row[0].text = str(k)
                        row[1].text = str(v)
            doc.add_paragraph().paragraph_format.space_after = Pt(8)

        # 5. Recommended Actions
        if result.recommended_actions:
            doc.add_heading("5. Recommended Follow-up Actions", level=1)
            for act in result.recommended_actions:
                doc.add_paragraph(act, style="List Bullet")

        # 6. Disclaimer
        doc.add_heading("6. Clinical Disclaimer", level=1)
        disc_p = doc.add_paragraph(result.disclaimer)
        disc_p.runs[0].italic = True

        buf = io.BytesIO()
        doc.save(buf)
        buf.seek(0)
        return buf.getvalue()

    # -------------------------------------------------------------
    # 4. PDF EXPORT (ReportLab)
    # -------------------------------------------------------------
    def generate_pdf(self, result: AggregatedResult) -> bytes:
        """Exports a high-fidelity, standardized PDF using ReportLab with full provenance tracking."""
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=letter,
            leftMargin=36,
            rightMargin=36,
            topMargin=36,
            bottomMargin=36
        )

        styles = getSampleStyleSheet()

        brand_style = ParagraphStyle(
            "JIVABrand", parent=styles["Normal"],
            fontName="Helvetica-Bold", fontSize=22, leading=26,
            textColor=colors.HexColor("#4B63E6")
        )
        report_title_style = ParagraphStyle(
            "JIVAReportTitle", parent=styles["Normal"],
            fontName="Helvetica-Bold", fontSize=15, leading=19,
            textColor=colors.HexColor("#1E293B")
        )
        meta_style = ParagraphStyle(
            "JIVAMeta", parent=styles["Normal"],
            fontName="Helvetica", fontSize=9, leading=12,
            textColor=colors.HexColor("#64748B")
        )
        h2_style = ParagraphStyle(
            "JIVAH2", parent=styles["Normal"],
            fontName="Helvetica-Bold", fontSize=11, leading=15,
            textColor=colors.HexColor("#4B63E6"), spaceBefore=10, spaceAfter=6
        )
        body_style = ParagraphStyle(
            "JIVABody", parent=styles["Normal"],
            fontName="Helvetica", fontSize=8.5, leading=12,
            textColor=colors.HexColor("#252525")
        )
        th_style = ParagraphStyle(
            "JIVATH", parent=styles["Normal"],
            fontName="Helvetica-Bold", fontSize=8, leading=10,
            textColor=colors.HexColor("#1E293B")
        )
        td_style = ParagraphStyle(
            "JIVATD", parent=styles["Normal"],
            fontName="Helvetica", fontSize=8, leading=10,
            textColor=colors.HexColor("#252525")
        )
        disclaimer_style = ParagraphStyle(
            "JIVADisc", parent=styles["Normal"],
            fontName="Helvetica-Oblique", fontSize=7.5, leading=10,
            textColor=colors.HexColor("#64748B")
        )

        story = []
        is_demo = getattr(result, "evaluation_mode", "USER") == "DEMO"

        # Header Banner
        story.append(Paragraph("JIVA MEDINTELL", brand_style))
        story.append(Paragraph("Consolidated Multimodal Health-Risk Screening Report", report_title_style))
        story.append(Paragraph(
            f"Report ID: {result.session_id} &nbsp;|&nbsp; Generated: {result.timestamp} &nbsp;|&nbsp; Evaluated: {len(result.successful_modules)} modalities",
            meta_style
        ))
        story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#4B63E6"), spaceBefore=4, spaceAfter=6))

        # Provenance / Mode Callout Box
        if is_demo:
            demo_p = Paragraph(
                "<b>[DEMONSTRATION BENCHMARK EVALUATION ONLY — RESEARCH DEMO DATA]</b><br/>"
                "This report was generated using pre-configured demonstration benchmark assets. "
                "Findings represent experimental sample inputs and <b>MUST NOT be interpreted as actual patient clinical findings</b>.",
                body_style
            )
            demo_table = Table([[demo_p]], colWidths=[540])
            demo_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#F59E0B")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(demo_table)
            story.append(Spacer(1, 6))
        else:
            user_p = Paragraph(
                "<b>[CLINICAL USER EVALUATION — PATIENT DATA]</b><br/>"
                "This report evaluates files explicitly uploaded during the current user clinical screening session.",
                body_style
            )
            user_table = Table([[user_p]], colWidths=[540])
            user_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#ECFDF5")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#10B981")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(user_table)
            story.append(Spacer(1, 6))

        # 1. Provenance & Files Evaluated Table
        story.append(Paragraph("1. Provenance & Modality Execution Audit", h2_style))
        incomplete_list = result.failed_modules + result.skipped_modules + result.unavailable_modules
        incomplete_str = ", ".join(incomplete_list).upper() if incomplete_list else "None"

        audit_meta = [
            [
                Paragraph(f"<b>Mode:</b> {'DEMO (Benchmark)' if is_demo else 'USER EVALUATION'}", td_style),
                Paragraph(f"<b>Data Source:</b> {getattr(result, 'data_source_type', 'Patient Files')}", td_style)
            ],
            [
                Paragraph(f"<b>Requested:</b> {', '.join(result.execution_plan).upper() or 'None'}", td_style),
                Paragraph(f"<b>Executed:</b> {', '.join(result.successful_modules).upper() or 'None'}", td_style)
            ],
            [
                Paragraph(f"<b>Failed / Skipped:</b> {incomplete_str}", td_style),
                Paragraph(f"<b>Coverage:</b> {len(result.successful_modules)} / {len(result.execution_plan)} completed", td_style)
            ]
        ]
        audit_meta_table = Table(audit_meta, colWidths=[270, 270])
        audit_meta_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(audit_meta_table)

        files_evaluated = getattr(result, "files_evaluated", [])
        if files_evaluated:
            story.append(Spacer(1, 4))
            file_rows = [
                [
                    Paragraph("<b>Filename</b>", th_style),
                    Paragraph("<b>Modality</b>", th_style),
                    Paragraph("<b>Data Source</b>", th_style),
                    Paragraph("<b>Status</b>", th_style)
                ]
            ]
            for f in files_evaluated:
                file_rows.append([
                    Paragraph(self._esc(f.get("filename", "")), td_style),
                    Paragraph(self._esc(str(f.get("modality", "")).upper()), td_style),
                    Paragraph(self._esc(f.get("source_type", "")), td_style),
                    Paragraph(self._esc(str(f.get("status", "")).upper()), td_style)
                ])
            file_table = Table(file_rows, colWidths=[160, 100, 160, 120])
            file_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDF1FF")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(file_table)

        story.append(Spacer(1, 8))

        # 2. Executive Summary Table
        story.append(Paragraph("2. Executive Summary & Clinical Impression", h2_style))
        summary_p = Paragraph(self._esc(result.overall_summary).replace("\n", "<br/>"), body_style)
        impression_p = Paragraph(f"<b>Clinical Impression:</b> {self._esc(result.clinical_impression)}", body_style)

        sum_table = Table([[summary_p], [impression_p]], colWidths=[540])
        sum_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ]))
        story.append(sum_table)
        story.append(Spacer(1, 8))

        # 3. Cross-Modality Observations
        if result.cross_modal_correlations or result.discrepancies:
            story.append(Paragraph("3. Cross-Modality Observations", h2_style))
            obs_rows = []
            for c in result.cross_modal_correlations:
                obs_rows.append([Paragraph(f"&bull; <b>[CONGRUENCE]</b> {self._esc(c)}", body_style)])
            for d in result.discrepancies:
                obs_rows.append([Paragraph(f"&bull; <b>[DISCREPANCY]</b> {self._esc(d)}", body_style)])
            if obs_rows:
                obs_table = Table(obs_rows, colWidths=[540])
                obs_table.setStyle(TableStyle([
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]))
                story.append(obs_table)
                story.append(Spacer(1, 8))

        # 4. Individual Modality Results Table
        story.append(Paragraph("4. Multimodal Execution Coverage & Findings", h2_style))
        mod_table_data = [
            [
                Paragraph("<b>Modality</b>", th_style),
                Paragraph("<b>Status</b>", th_style),
                Paragraph("<b>Core Finding / Prediction</b>", th_style),
                Paragraph("<b>Confidence / Metrics</b>", th_style)
            ]
        ]

        for name, mod in result.module_results.items():
            st_text = mod.status.value.upper()
            d = mod.data
            core_finding = "Not evaluated"
            conf_metrics = "N/A"

            if name == "voc" and mod.status == ModuleStatus.SUCCESS:
                core_finding = f"Class: {d.get('predicted_class', 'N/A')}"
                conf_metrics = f"{d.get('confidence_pct', 0)}% (27 VOCs)"
            elif name == "audio" and mod.status == ModuleStatus.SUCCESS:
                core_finding = f"{d.get('sound_type', 'N/A')}"
                is_ai = bool(d.get("is_validated_clinical_model", False))
                src = d.get("inference_source", "fallback_heuristic")
                mid = d.get("model_id", "")
                if is_ai:
                    conf_metrics = f"Model Probability: {d.get('confidence_pct', 0)}% ({mid}, {src})"
                else:
                    conf_metrics = f"Heuristic Score: {d.get('confidence_pct', 0)}% (Experimental Heuristic)"
            elif name == "xray" and mod.status == ModuleStatus.SUCCESS:
                core_finding = f"{d.get('primary_finding', 'N/A')}"
                is_ai = bool(d.get("is_validated_clinical_model", False))
                src = d.get("inference_source", "fallback_heuristic")
                mid = d.get("model_id", "")
                if is_ai:
                    conf_metrics = f"{d.get('risk_assessment', 'N/A')} ({d.get('confidence_pct', 0)}% · {mid}, {src})"
                else:
                    conf_metrics = f"{d.get('risk_assessment', 'N/A')} ({d.get('confidence_pct', 0)}% heuristic)"
            elif name == "video" and mod.status == ModuleStatus.SUCCESS:
                core_finding = f"Heart Rate: {d.get('heart_rate', 0)} BPM ({d.get('status_classification')})"
                conf_metrics = f"Quality: {d.get('signal_quality')} (SNR: {d.get('snr_db')} dB)"
            elif mod.status != ModuleStatus.SUCCESS:
                core_finding = mod.error or "Module failed or unexecuted"

            mod_table_data.append([
                Paragraph(self._esc(name.upper()), td_style),
                Paragraph(self._esc(st_text), td_style),
                Paragraph(self._esc(core_finding), td_style),
                Paragraph(self._esc(conf_metrics), td_style)
            ])

        coverage_table = Table(mod_table_data, colWidths=[80, 70, 240, 150])
        coverage_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDF1FF")),
            ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#E2E8F0")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(coverage_table)
        story.append(Spacer(1, 8))

        # 5. Recommended Actions
        if result.recommended_actions:
            story.append(Paragraph("5. Recommended Follow-up Actions", h2_style))
            action_rows = [[Paragraph(f"&bull; {self._esc(a)}", body_style)] for a in result.recommended_actions]
            act_table = Table(action_rows, colWidths=[540])
            act_table.setStyle(TableStyle([
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(act_table)
            story.append(Spacer(1, 8))

        # 6. Disclaimer Block
        story.append(Spacer(1, 10))
        story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#E2E8F0"), spaceBefore=2, spaceAfter=4))
        story.append(Paragraph(f"<b>Disclaimer:</b> {self._esc(result.disclaimer)}", disclaimer_style))

        doc.build(story)
        buf.seek(0)
        return buf.getvalue()
