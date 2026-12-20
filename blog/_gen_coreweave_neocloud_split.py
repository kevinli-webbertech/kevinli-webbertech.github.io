"""One-off generator: split the CoreWeave_Neocloud_Updated_EN/CN investment
article into two standalone bilingual articles —
CoreWeave_EN/CN.md (CoreWeave only) and Neocloud_Industry_EN/CN.md (the
Neocloud industry overview and equity valuations) — matching the original
hand-authored CoreWeave_Neocloud_Updated_EN/CN.html template (breadcrumb to
../../../html/investment.html, hreflang alternate, print button, "Web
edition prepared" timestamp line).

Usage: python _gen_coreweave_neocloud_split.py
"""
import datetime
import re

import markdown

MD_DIR = "md/investment"
HTML_DIR = "html/investment"

# slug -> (CN title, EN title)
TITLES = {
    "CoreWeave": ("CoreWeave（纳斯达克股票代码 CRWV）", "CoreWeave (NASDAQ: CRWV)"),
    "Neocloud_Industry": ("新型云计算行业", "The Neocloud Industry"),
}

SLUGS = list(TITLES.keys())

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")

TEMPLATE = """<!doctype html>
<html lang="{lang_attr}">
<head>
  <script src="/js/ga4-analytics.js" defer></script>
  <script src="/js/site-notice-banner.js?v=2" defer></script>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <link rel="alternate" hreflang="{alt_hreflang}" href="{alt_file}">
  <style>
    body {{ margin: 0; color: #1c2733; font: 16px/1.6 system-ui, "Noto Sans SC", "Microsoft YaHei", sans-serif; }}
    main {{ max-width: 55rem; margin: 2rem auto; padding: 0 1rem; }}
    a {{ color: #174f85; }}
    .breadcrumb {{ padding-bottom: .75rem; border-bottom: 1px solid #d8e0e8; }}
    .language-link, .download a + a {{ margin-inline-start: .8em; }}
    .edition {{ color: #45566a; font-size: .875em; }}
    h1, h2, h3, h4 {{ line-height: 1.3; }}
    h2, h3, h4 {{ margin-top: 1.45em; }}
    table {{ width: 100%; border-collapse: collapse; font-size: .875em; }}
    .table-scroll {{ overflow-x: auto; }}
    th, td {{ padding: .35em .45em; border: 1px solid #b9c7d5; text-align: start; overflow-wrap: anywhere; }}
    th {{ background: #e9f2f9; }}
    code {{ font-family: "SimHei", "SimSun", monospace; }}
    pre {{ padding: .75em; background: #f1f5f9; border: 1px solid #d8e0e8; overflow-x: auto; font-size: .875em; line-height: 1.4; }}
    @page {{ size: letter; margin: .55in .6in; }}
    @media print {{
      body {{ font-size: 10.5pt; print-color-adjust: exact; }}
      main {{ max-width: none; margin: 0; padding: 0; }}
      .breadcrumb, .print-actions {{ display: none; }}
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
    <nav class="breadcrumb" aria-label="{breadcrumb_label}">
      <a href="../../../index.html">{home_label}</a> / <a href="../../../html/investment.html">{section_label}</a>
      <a class="language-link" href="{alt_file}" lang="{alt_lang_attr}" hreflang="{alt_hreflang}">{alt_label}</a>
    </nav>
    <p class="print-actions">
      <button type="button" onclick="window.print()">{print_label}</button>
    </p>
{body}
  </main>
</body>
</html>
"""

LANG_STRINGS = {
    "CN": dict(
        lang_attr="zh-Hans", section_label="投资研究", breadcrumb_label="路径导航",
        home_label="首页", alt_label="English", alt_hreflang="en", alt_lang_attr="en",
        print_label="另存为 PDF", edition_prefix="网页版本编制时间 ·",
    ),
    "EN": dict(
        lang_attr="en", section_label="Investment", breadcrumb_label="Breadcrumb",
        home_label="Home", alt_label="中文", alt_hreflang="zh-Hans", alt_lang_attr="zh-Hans",
        print_label="Save as PDF", edition_prefix="Web edition prepared ·",
    ),
}


def convert_body(md_text: str) -> str:
    # python-markdown's default strong/em processor fails to match **bold**
    # when the closing ** is immediately followed by a CJK character (no
    # intervening whitespace/punctuation). Convert bold manually first.
    md_text = BOLD_RE.sub(lambda m: f"<strong>{m.group(1)}</strong>", md_text)
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    html_body = re.sub(r"(<table>.*?</table>)", r'<div class="table-scroll">\1</div>', html_body, flags=re.DOTALL)
    html_body = re.sub(r"<p>(<img [^>]+>)</p>", r"<figure>\1</figure>", html_body)
    # Cross-references between our own articles point at the sibling .md file
    # (correct for GitHub/raw viewing); rewrite to the sibling .html page here.
    html_body = re.sub(r'href="([A-Za-z_]+_(?:CN|EN))\.md"', r'href="\1.html"', html_body)
    return html_body


def main():
    now = datetime.datetime.now().astimezone()
    now_iso = now.strftime("%Y-%m-%dT%H:%M:%S%z")
    now_iso = f"{now_iso[:-2]}:{now_iso[-2:]}"
    now_cn = now.strftime("%Y-%m-%d %H:%M:%S EST（纽约时间）")
    now_en = now.strftime("%Y-%m-%d %H:%M:%S EST (New York)")

    for slug in SLUGS:
        cn_title, en_title = TITLES[slug]
        for lang, title in (("CN", cn_title), ("EN", en_title)):
            md_path = f"{MD_DIR}/{slug}_{lang}.md"
            with open(md_path, encoding="utf-8") as f:
                md_text = f.read()
            body = convert_body(md_text)
            other_lang = "EN" if lang == "CN" else "CN"
            strings = LANG_STRINGS[lang]
            edition_text = now_cn if lang == "CN" else now_en
            edition_html = (
                f'<p class="edition">{strings["edition_prefix"]} '
                f'<time datetime="{now_iso}">{edition_text}</time></p>\n'
            )
            # Insert the edition timestamp right after the rendered <h1>
            # (the md source's leading "# Title" line), matching the
            # original hand-authored template's element order.
            body = re.sub(r"(</h1>\n)", r"\1" + edition_html, body, count=1)
            html = TEMPLATE.format(
                title=title,
                body=body,
                alt_file=f"{slug}_{other_lang}.html",
                **strings,
            )
            out_path = f"{HTML_DIR}/{slug}_{lang}.html"
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(html)
            print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
