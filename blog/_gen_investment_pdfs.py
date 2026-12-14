"""One-off: regenerate PDFs for the 9 new bilingual investment articles with
a CJK-capable font embedded (the shared md_to_pdf.py's Helvetica-only style
renders Chinese glyphs as tofu boxes on this machine). Uses a font file
temporarily copied into the working directory for embedding only; no font
file is committed to the repository.
"""
import markdown
from xhtml2pdf import pisa

from _gen_investment_pages import TITLES, convert_body

STYLE = """
<style>
  @font-face { font-family: CJK; src: url("_tmpfont.ttf"); }
  body { font-family: CJK, Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; }
  h1 { font-size: 19pt; color: #1a1a1a; border-bottom: 2px solid #333; padding-bottom: 6px; }
  h2 { font-size: 14pt; color: #222; margin-top: 16px; }
  table { border-collapse: collapse; width: 100%; font-size: 9pt; }
  th, td { border: 1px solid #b9c7d5; padding: 4px 6px; text-align: left; }
  th { background-color: #e9f2f9; }
  code, pre { font-family: Courier, monospace; background-color: #f2f2f2; }
  pre { padding: 8px; font-size: 8.5pt; white-space: pre-wrap; border: 1px solid #ddd; }
  a { color: #0366d6; text-decoration: none; }
  ul, ol { margin-top: 4px; margin-bottom: 4px; }
  li { margin-bottom: 3px; }
  .flow li { display: inline; }
</style>
"""


def main():
    for slug, (cn_title, en_title) in TITLES.items():
        for lang, title in (("CN", cn_title), ("EN", en_title)):
            md_path = f"md/investment/{slug}_{lang}.md"
            pdf_path = f"md/investment/{slug}_{lang}.pdf"
            with open(md_path, encoding="utf-8") as f:
                md_text = f.read()
            body = convert_body(md_text)
            full_html = f"<html><head>{STYLE}</head><body><h1>{title}</h1>{body}</body></html>"
            with open(pdf_path, "wb") as out_file:
                result = pisa.CreatePDF(full_html, dest=out_file)
            status = "ERROR" if result.err else "ok"
            print(f"{status}: {pdf_path}")


if __name__ == "__main__":
    main()
