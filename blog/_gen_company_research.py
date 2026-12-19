"""Render the bilingual Company Research Markdown as static article pages."""

from html import escape
from pathlib import Path

from _gen_investment_pages import LANG_STRINGS, TEMPLATE, convert_body

BLOG_DIR = Path(__file__).resolve().parent
SLUGS = (
    "Microsoft_Deep_Dive",
    "Amazon_Deep_Dive",
    "Meta_Deep_Dive",
    "Alphabet_Deep_Dive",
    "Palantir_Deep_Dive",
    "CrowdStrike_Deep_Dive",
    "PaloAltoNetworks_Deep_Dive",
)
SECTION_LABELS = {"CN": "公司研究", "EN": "Company Research"}


def main():
    for slug in SLUGS:
        for language, alternate in (("CN", "EN"), ("EN", "CN")):
            stem = f"{slug}_{language}"
            source = BLOG_DIR / "md" / "investment" / f"{stem}.md"
            md_text = source.read_text(encoding="utf-8")
            title_line, _, _ = md_text.partition("\n")
            if not title_line.startswith("# "):
                raise ValueError(f"Expected a level-one title in {source}")

            labels = dict(LANG_STRINGS[language], section_label=SECTION_LABELS[language])
            page = TEMPLATE.format(
                title=escape(title_line[2:]),
                body=convert_body(md_text),
                alt_file=f"{slug}_{alternate}.html",
                section_id="company-research",
                **labels,
            )
            output = BLOG_DIR / "html" / "investment" / f"{stem}.html"
            output.write_text(page, encoding="utf-8", newline="\n")
            print(f"wrote {output.relative_to(BLOG_DIR)}")


if __name__ == "__main__":
    main()
