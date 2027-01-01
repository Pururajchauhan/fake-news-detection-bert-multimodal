"""Downloadable check report (PDF via reportlab, text fallback)."""

from __future__ import annotations

import io
from datetime import datetime


def _report_lines(data: dict) -> list[str]:
    return [
        "Fake News Detection Report",
        "==========================",
        f"Date and time: {data['timestamp']}",
        f"Input type: {data['input_type']}",
        f"Model: {data['model']}",
        "",
        f"Verdict: {data['label']} NEWS",
        f"Confidence: {data['confidence'] * 100:.1f}%",
        f"REAL probability: {data['probabilities'].get('REAL', 0) * 100:.1f}%",
        f"FAKE probability: {data['probabilities'].get('FAKE', 0) * 100:.1f}%",
        "",
        "Extracted text:",
        "---------------",
        data["text"],
        "",
        "Disclaimer: This is a machine-learning prediction based on writing "
        "patterns, not a guaranteed fact-check. Always verify important news "
        "with trusted sources.",
        "Built by Pururaj Chauhan. BERT model credit: "
        "chathurab1120/bert-fake-news-detector.",
    ]


def make_report(data: dict) -> tuple[bytes, str, str]:
    """Return (file_bytes, filename, mime_type). PDF if reportlab is available."""
    data = dict(data)
    data.setdefault("timestamp", datetime.now().strftime("%d %B %Y, %I:%M %p"))
    lines = _report_lines(data)
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm
        from reportlab.pdfgen import canvas

        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=A4)
        width, height = A4
        y = height - 20 * mm
        for line in lines:
            # Simple wrapping for long lines
            while len(line) > 105:
                pdf.drawString(15 * mm, y, line[:105])
                line = line[105:]
                y -= 6 * mm
                if y < 15 * mm:
                    pdf.showPage()
                    y = height - 20 * mm
            pdf.drawString(15 * mm, y, line)
            y -= 6 * mm
            if y < 15 * mm:
                pdf.showPage()
                y = height - 20 * mm
        pdf.save()
        return buffer.getvalue(), "fake-news-check-report.pdf", "application/pdf"
    except ImportError:
        return (
            "\n".join(lines).encode("utf-8"),
            "fake-news-check-report.txt",
            "text/plain",
        )
