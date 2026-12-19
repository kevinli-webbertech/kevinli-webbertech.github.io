"""One-off generator: convert the 9 new bilingual investment articles (md)
into static HTML wrapper pages matching the broad_market_etf_CN/EN.html template.
Run once, then delete this script.
"""
import re
import markdown

MD_DIR = "md/investment"
HTML_DIR = "html/investment"

# slug -> (CN title, EN title)
TITLES = {
    "what_is_aum": ("什么是 AUM（管理资产规模）", "What Is AUM (Assets Under Management)"),
    "market_makers": ("什么是做市商（Market Maker）", "Market Makers"),
    "brokerages_broker_dealers": ("什么是 Broker（券商/经纪商）", "Brokerages and Broker-Dealers"),
    "fomo_investing": ("什么是 FOMO 情绪", "What Is FOMO (Fear of Missing Out)"),
    "why_invest_in_etfs": ("为什么要投资 ETF", "Why Invest in ETFs"),
    "why_choose_etf_portfolio": ("散户投资系列：为什么要选择 ETF 组合", "Why Choose an ETF Portfolio"),
    "essence_of_buying_stocks": ("散户买股票的本质是什么", "What Buying Stocks Actually Means for Retail Investors"),
    "financial_product_investment_risks": ("金融产品投资风险", "Financial Product Investment Risk"),
    "patience_pays_off": ("机会是等出来的", "Why Patience Pays Off in Investing"),
}

SLUGS = list(TITLES.keys())

MERMAID_RE = re.compile(r"```mermaid\n(.*?)```\n", re.DOTALL)
NODE_LABEL_RE = re.compile(r'\["([^"]+)"\]')


def mermaid_to_flow_html(mermaid_src: str) -> str:
    """Pull quoted node labels out of a simple mermaid flowchart and render
    them as a lightweight left-to-right HTML flow (no JS dependency)."""
    labels = NODE_LABEL_RE.findall(mermaid_src)
    labels = [l.replace("\\n", " ") for l in labels]
    items = "".join(f"<li>{l}</li>" for l in labels)
    return f'<div class="flow" role="img" aria-label="flow diagram"><ol>{items}</ol></div>\n\n'


def strip_frontmatter(md_text: str) -> str:
    """Remove the H1 title (the template renders its own) and the italic
    metadata blockquote line, but keep the companion-graphic image line so
    it renders as a figure at the top of the article body."""
    lines = md_text.splitlines()
    out = []
    skip_quote = False
    started_body = False
    for line in lines:
        if not started_body:
            if line.startswith("# "):
                continue
            if line.strip().startswith(">"):
                skip_quote = True
                continue
            if skip_quote and line.strip() == "":
                continue
            if line.strip() == "":
                continue
            started_body = True
        out.append(line)
    return "\n".join(out)


TEMPLATE = """<!doctype html>
<html lang="{lang_attr}">
<head>
  <script src="/js/ga4-analytics.js" defer></script>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} | {section_label}</title>
  <link rel="alternate" hreflang="{alt_hreflang}" href="{alt_file}">
  <style>
    body {{ margin: 0; color: #1c2733; font: 16px/1.6 system-ui, "Microsoft YaHei", sans-serif; }}
    main {{ max-width: 55rem; margin: 2rem auto; padding: 0 1rem; }}
    a {{ color: #174f85; }}
    .breadcrumb {{ padding-bottom: .75rem; border-bottom: 1px solid #d8e0e8; }}
    .breadcrumb {{ display: flex; flex-wrap: wrap; gap: .25rem .875rem; }}
    h1, h2 {{ line-height: 1.25; }}
    h2 {{ margin-top: 1.5em; }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; min-width: 30rem; border-collapse: collapse; font-size: .9em; }}
    th, td {{ padding: .45em .55em; border: 1px solid #b9c7d5; text-align: start; }}
    th {{ background: #e9f2f9; }}
    tbody th {{ background: inherit; }}
    li + li {{ margin-top: .5em; }}
    figure {{ margin: 1rem 0; }}
    figure img {{ max-width: 100%; height: auto; border-radius: .5rem; }}
    pre {{ padding: .75em; background: #f1f5f9; border: 1px solid #d8e0e8; overflow-x: auto; font-size: .875em; line-height: 1.4; }}
    .flow ol {{ display: flex; flex-wrap: wrap; gap: .5rem; list-style: none; padding: 0; margin: 1rem 0; }}
    .flow li {{ background: #e9f2f9; border: 1px solid #b9c7d5; border-radius: .5rem; padding: .5em .75em; font-size: .9em; }}
    .flow li + li::before {{ content: "\\2192"; margin-inline-end: .5rem; color: #174f85; }}
    blockquote {{ margin: 1em 0; padding: .5em 1em; border-inline-start: 3px solid #b9c7d5; color: #45566a; font-size: .95em; }}
    @page {{ size: letter; margin: .5in; }}
    @media print {{
      body {{ font-size: 10.5pt; line-height: 1.35; print-color-adjust: exact; }}
      main {{ max-width: none; margin: 0; padding: 0; }}
      .breadcrumb, .print-actions {{ display: none; }}
      h1, h2 {{ break-after: avoid; }}
      h1 {{ margin: 0 0 .45em; font-size: 1.8em; }}
      h2 {{ margin: .85em 0 .35em; font-size: 1.35em; }}
      p {{ margin: .6em 0; orphans: 3; widows: 3; }}
      ol {{ margin: .5em 0; }}
      tr, li {{ break-inside: avoid; }}
      .table-scroll {{ overflow: visible; }}
      pre {{ overflow: visible; white-space: pre-wrap; break-inside: avoid; }}
      table {{ min-width: 0; }}
      th, td {{ padding: .3em .45em; }}
    }}
  </style>
</head>
<body>
  <main>
    <nav class="breadcrumb" aria-label="{breadcrumb_label}">
      <a href="../../../index.html">{home_label}</a>
      <a href="../../../html/investment.html#{section_id}">{section_label}</a>
      <a href="{alt_file}" lang="{alt_lang_attr}" hreflang="{alt_hreflang}">{alt_label}</a>
    </nav>
    <p class="print-actions">
      <button type="button" onclick="window.print()">{print_label}</button>
    </p>
    <h1>{title}</h1>
{body}
  </main>
</body>
</html>
"""

LANG_STRINGS = {
    "CN": dict(
        lang_attr="zh-Hans", section_label="投资研究", breadcrumb_label="路径导航",
        home_label="首页", alt_label="English", alt_hreflang="en", alt_lang_attr="en",
        print_label="另存为 PDF",
    ),
    "EN": dict(
        lang_attr="en", section_label="Investment", breadcrumb_label="Breadcrumb",
        home_label="Home", alt_label="中文", alt_hreflang="zh-Hans", alt_lang_attr="zh-Hans",
        print_label="Save as PDF",
    ),
}


BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def convert_body(md_text: str) -> str:
    md_text = strip_frontmatter(md_text)

    def repl(m):
        return mermaid_to_flow_html(m.group(1))

    md_text = MERMAID_RE.sub(repl, md_text)
    # python-markdown's default strong/em processor fails to match **bold**
    # when the closing ** is immediately followed by a CJK character (no
    # intervening whitespace/punctuation), because CJK ideographs count as
    # "word" characters for its negative lookahead. Convert bold manually
    # first so it is unaffected by that limitation.
    md_text = BOLD_RE.sub(lambda m: f"<strong>{m.group(1)}</strong>", md_text)
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    # Wrap each <table> in a scrollable div, and each remaining <img> in a <figure>
    html_body = re.sub(r"(<table>.*?</table>)", r'<div class="table-scroll">\1</div>', html_body, flags=re.DOTALL)
    html_body = re.sub(r"<p>(<img [^>]+>)</p>", r"<figure>\1</figure>", html_body)
    # Cross-references between our own articles point at the sibling .md file
    # (correct for GitHub/raw viewing); rewrite to the sibling .html page here.
    html_body = re.sub(
        r'href="([A-Za-z_]+_(?:CN|EN))\.md"', r'href="\1.html"', html_body
    )
    return html_body


def main():
    for slug in SLUGS:
        cn_title, en_title = TITLES[slug]
        for lang, title in (("CN", cn_title), ("EN", en_title)):
            md_path = f"{MD_DIR}/{slug}_{lang}.md"
            with open(md_path, encoding="utf-8") as f:
                md_text = f.read()
            body = convert_body(md_text)
            other_lang = "EN" if lang == "CN" else "CN"
            strings = LANG_STRINGS[lang]
            html = TEMPLATE.format(
                title=title,
                body=body,
                slug=slug,
                lang=lang,
                alt_file=f"{slug}_{other_lang}.html",
                section_id="fin-products",
                **strings,
            )
            out_path = f"{HTML_DIR}/{slug}_{lang}.html"
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(html)
            print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
