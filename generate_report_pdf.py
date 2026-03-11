"""Generate FINAL_REPORT.pdf from FINAL_REPORT.md with basic formatting."""

from pathlib import Path

from fpdf import FPDF, HTMLMixin
from markdown import markdown


class ReportPDF(FPDF, HTMLMixin):
    """FPDF class with HTML rendering support."""


def main() -> None:
    md_path = Path("FINAL_REPORT.md")
    pdf_path = Path("FINAL_REPORT.pdf")

    markdown_text = md_path.read_text(encoding="utf-8")
    html_body = markdown(
        markdown_text,
        extensions=["tables", "fenced_code"],
    )

    html = f"""
    <h1>Final Project Report</h1>
    {html_body}
    """

    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.write_html(html)
    pdf.output(str(pdf_path))

    print(f"Generated: {pdf_path}")


if __name__ == "__main__":
    main()
