"""Generate HTML and PDF versions of the "Company Research" deep-dive
Markdown articles in md/investment/ (Microsoft, Amazon, Meta, Alphabet,
Palantir, CrowdStrike, Palo Alto Networks).

Follows the same conventions as the existing CoreWeave/SpaceX investment
articles (breadcrumb to ../../../html/investment.html#company-research,
download links for the sibling .pdf/.md, print stylesheet) but is
single-language (English only, no hreflang alternate).

Usage: python _gen_company_research.py
"""
import re

import markdown
from xhtml2pdf import pisa

MD_DIR = "md/investment"
HTML_DIR = "html/investment"

# slug -> display title
TITLES = {
    "Microsoft_Deep_Dive": "Microsoft (MSFT): Business, Products and Financial Deep Dive",
    "Amazon_Deep_Dive": "Amazon (AMZN): Business, Products and Financial Deep Dive",
    "Meta_Deep_Dive": "Meta Platforms (META): Business, Products and Financial Deep Dive",
    "Alphabet_Deep_Dive": "Alphabet (GOOGL): Business, Products and Financial Deep Dive",
    "Palantir_Deep_Dive": "Palantir Technologies (PLTR): Business, Products and Financial Deep Dive",
    "CrowdStrike_Deep_Dive": "CrowdStrike Holdings (CRWD): Business, Products and Financial Deep Dive",
    "PaloAltoNetworks_Deep_Dive": "Palo Alto Networks (PANW): Business, Products and Financial Deep Dive",
}

SLUGS = list(TITLES.keys())

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <script src="/js/ga4-analytics.js" defer></script>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    body {{ margin: 0; color: #1c2733; font: 16px/1.6 system-ui, "Segoe UI", sans-serif; }}
    main {{ max-width: 55rem; margin: 2rem auto; padding: 0 1rem; }}
    a {{ color: #174f85; }}
    .breadcrumb {{ padding-bottom: .75rem; border-bottom: 1px solid #d8e0e8; }}
    .download a + a {{ margin-inline-start: .8em; }}
    .edition {{ color: #45566a; font-size: .875em; }}
    h1, h2, h3, h4 {{ line-height: 1.3; }}
    h2, h3, h4 {{ margin-top: 1.45em; }}
    table {{ width: 100%; border-collapse: collapse; font-size: .875em; }}
    .table-scroll {{ overflow-x: auto; }}
    th, td {{ padding: .35em .45em; border: 1px solid #b9c7d5; text-align: start; overflow-wrap: anywhere; }}
    th {{ background: #e9f2f9; }}
    code {{ font-family: "Consolas", "SFMono-Regular", monospace; }}
    pre {{ padding: .75em; background: #f1f5f9; border: 1px solid #d8e0e8; overflow-x: auto; font-size: .875em; line-height: 1.4; }}
    blockquote {{ margin: 1em 0; padding: .5em 1em; border-inline-start: 3px solid #b9c7d5; color: #45566a; font-size: .95em; }}
    @page {{ size: letter; margin: .55in .6in; }}
    @media print {{
      body {{ font-size: 10.5pt; print-color-adjust: exact; }}
      main {{ max-width: none; margin: 0; padding: 0; }}
      .breadcrumb, .download {{ display: none; }}
      h1, h2, h3, h4 {{ break-after: avoid; }}
      p {{ orphans: 3; widows: 3; }}
      tr, pre {{ break-inside: avoid; }}
      .table-scroll, pre {{ overflow: visible; }}
      pre {{ white-space: pre-wrap; }}
    }}
  </style>
</head>
<body>
  <main>
    <nav class="breadcrumb" aria-label="Breadcrumb">
      <a href="../../../index.html">Home</a> / <a href="../../../html/investment.html#company-research">Investment &middot; Company Research</a>
    </nav>
    <p class="download">
      <a href="../../md/investment/{slug}.pdf" type="application/pdf" download>Download PDF</a>
      <a href="../../md/investment/{slug}.md" download>Download Markdown</a>
    </p>
{body}
  </main>
</body>
</html>
"""

PDF_STYLE = """
<style>
  body { font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; }
  h1 { font-size: 19pt; color: #1a1a1a; border-bottom: 2px solid #333; padding-bottom: 6px; }
  h2 { font-size: 14pt; color: #222; margin-top: 16px; }
  h3 { font-size: 12pt; color: #333; margin-top: 12px; }
  table { border-collapse: collapse; width: 100%; font-size: 9pt; }
  th, td { border: 1px solid #b9c7d5; padding: 4px 6px; text-align: left; }
  th { background-color: #e9f2f9; }
  code, pre { font-family: Courier, monospace; background-color: #f2f2f2; }
  pre { padding: 8px; font-size: 8.5pt; white-space: pre-wrap; border: 1px solid #ddd; }
  a { color: #0366d6; text-decoration: none; }
  ul, ol { margin-top: 4px; margin-bottom: 4px; }
  li { margin-bottom: 3px; }
  blockquote { margin: 1em 0; padding: .4em .8em; border-left: 3px solid #b9c7d5; color: #45566a; }
</style>
"""


def convert_body(md_text: str) -> str:
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    html_body = re.sub(r"(<table>.*?</table>)", r'<div class="table-scroll">\1</div>', html_body, flags=re.DOTALL)
    html_body = re.sub(r"<p>(<img [^>]+>)</p>", r"<figure>\1</figure>", html_body)
    return html_body


def main():
    for slug in SLUGS:
        title = TITLES[slug]
        md_path = f"{MD_DIR}/{slug}.md"
        with open(md_path, encoding="utf-8") as f:
            md_text = f.read()
        body = convert_body(md_text)

        html = HTML_TEMPLATE.format(title=title, body=body, slug=slug)
        html_out = f"{HTML_DIR}/{slug}.html"
        with open(html_out, "w", encoding="utf-8") as f:
            f.write(html)
        print(f"wrote {html_out}")

        full_html = f"<html><head>{PDF_STYLE}</head><body><h1>{title}</h1>{body}</body></html>"
        pdf_out = f"{MD_DIR}/{slug}.pdf"
        with open(pdf_out, "wb") as out_file:
            result = pisa.CreatePDF(full_html, dest=out_file)
        status = "ERROR" if result.err else "ok"
        print(f"{status}: {pdf_out}")


if __name__ == "__main__":
    main()
