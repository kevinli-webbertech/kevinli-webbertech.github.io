"""Generate the SVG bar/pie charts used by the SpaceX AI/energy infrastructure
article (blog/md/investment/SpaceX_AI_Infrastructure_EN.md and _CN.md).

Charts are written as standalone .svg files under blog/images/investment/ and
are referenced from the Markdown with normal image syntax
(![alt](../../images/investment/<file>.svg)) rather than being pasted as raw
<svg>/<img> markup into the .md source. This keeps the Markdown portable
(renders the same on GitHub, in the static site, and in the generated PDF)
and keeps the chart-drawing logic in one place if the underlying figures
ever need to be updated.

Usage: python _gen_spacex_energy_charts.py
"""
import math
import os

OUT_DIR = "images/investment"

FONT = "Arial, \"Noto Sans SC\", \"Microsoft YaHei\", sans-serif"

# Site-ish palette (matches the blue/slate tones used elsewhere in
# blog/images/*.svg and the investment page stylesheets).
COLOR_AXIS = "#45566a"
COLOR_GRID = "#d8e0e8"
COLOR_BG = "#fbfbfd"
BAR_COLORS = ["#174f85", "#2f8f5b"]
PIE_COLORS = ["#b9c7d5", "#2f8f5b", "#174f85"]


def bar_chart(path, title, categories, values, value_labels, unit_suffix, caption):
    """Simple single-series vertical bar chart."""
    width, height = 720, 420
    margin_left, margin_right, margin_top, margin_bottom = 70, 40, 70, 90
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    max_val = max(values) * 1.15

    n = len(categories)
    gap = plot_w / n
    bar_w = gap * 0.45

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        f'<desc id="d">{caption}</desc>',
        f'<rect width="{width}" height="{height}" fill="{COLOR_BG}"/>',
        f'<text x="{width/2}" y="34" font-family=\'{FONT}\' font-size="20" '
        f'text-anchor="middle" fill="#1c2733" font-weight="bold">{title}</text>',
    ]

    # Gridlines (4 horizontal bands).
    for i in range(5):
        y = margin_top + plot_h - (plot_h * i / 4)
        svg.append(f'<line x1="{margin_left}" y1="{y:.1f}" x2="{width - margin_right}" '
                    f'y2="{y:.1f}" stroke="{COLOR_GRID}" stroke-width="1"/>')

    for i, (cat, val, label) in enumerate(zip(categories, values, value_labels)):
        bar_h = plot_h * (val / max_val)
        x = margin_left + gap * i + (gap - bar_w) / 2
        y = margin_top + plot_h - bar_h
        color = BAR_COLORS[i % len(BAR_COLORS)]
        svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
                    f'rx="4" fill="{color}"/>')
        svg.append(f'<text x="{x + bar_w/2:.1f}" y="{y - 10:.1f}" font-family=\'{FONT}\' '
                    f'font-size="16" text-anchor="middle" fill="#1c2733" font-weight="bold">{label}</text>')
        # Category label (wraps across up to 2 lines on "\n").
        lines = cat.split("\n")
        for li, line in enumerate(lines):
            svg.append(f'<text x="{x + bar_w/2:.1f}" y="{margin_top + plot_h + 24 + li*18:.1f}" '
                       f'font-family=\'{FONT}\' font-size="14" text-anchor="middle" fill="{COLOR_AXIS}">{line}</text>')

    svg.append(f'<line x1="{margin_left}" y1="{margin_top + plot_h:.1f}" '
               f'x2="{width - margin_right}" y2="{margin_top + plot_h:.1f}" stroke="{COLOR_AXIS}" stroke-width="1.5"/>')
    svg.append(f'<text x="{margin_left}" y="{height - 12}" font-family=\'{FONT}\' font-size="12" '
               f'fill="{COLOR_AXIS}">{unit_suffix}</text>')
    svg.append('</svg>')

    with open(os.path.join(OUT_DIR, path), "w", encoding="utf-8") as f:
        f.write("\n".join(svg))
    print(f"wrote {OUT_DIR}/{path}")


def pie_chart(path, title, labels, values, value_labels, caption):
    width, height = 720, 420
    cx, cy, r = 230, 220, 150
    total = sum(values)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
        f'<title id="t">{title}</title>',
        f'<desc id="d">{caption}</desc>',
        f'<rect width="{width}" height="{height}" fill="{COLOR_BG}"/>',
        f'<text x="{width/2}" y="34" font-family=\'{FONT}\' font-size="20" '
        f'text-anchor="middle" fill="#1c2733" font-weight="bold">{title}</text>',
    ]

    start_angle = -90.0
    legend_y = 100
    for i, (label, val, vlabel) in enumerate(zip(labels, values, value_labels)):
        frac = val / total
        sweep = frac * 360.0
        end_angle = start_angle + sweep

        def pt(angle_deg, radius=r):
            a = math.radians(angle_deg)
            return cx + radius * math.cos(a), cy + radius * math.sin(a)

        x1, y1 = pt(start_angle)
        x2, y2 = pt(end_angle)
        large_arc = 1 if sweep > 180 else 0
        color = PIE_COLORS[i % len(PIE_COLORS)]
        svg.append(
            f'<path d="M{cx},{cy} L{x1:.2f},{y1:.2f} A{r},{r} 0 {large_arc} 1 '
            f'{x2:.2f},{y2:.2f} Z" fill="{color}" stroke="#ffffff" stroke-width="2"/>'
        )

        # Percentage label placed mid-slice.
        mid_angle = start_angle + sweep / 2
        lx, ly = pt(mid_angle, r * 0.65)
        pct = round(frac * 100)
        if sweep > 18:
            svg.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-family=\'{FONT}\' font-size="15" '
                       f'text-anchor="middle" fill="#ffffff" font-weight="bold">{pct}%</text>')

        # Legend entry.
        ly2 = legend_y + i * 34
        svg.append(f'<rect x="420" y="{ly2 - 14}" width="16" height="16" fill="{color}"/>')
        svg.append(f'<text x="444" y="{ly2 - 1}" font-family=\'{FONT}\' font-size="14" fill="#1c2733">'
                   f'{label} &#8212; {vlabel} ({pct}%)</text>')

        start_angle = end_angle

    svg.append('</svg>')

    with open(os.path.join(OUT_DIR, path), "w", encoding="utf-8") as f:
        f.write("\n".join(svg))
    print(f"wrote {OUT_DIR}/{path}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- Bar chart: major project investment estimates ($ billions) -------
    bar_chart(
        "spacex_energy_investment_bar_EN.svg",
        "Major Project Investment Estimates ($ Billions)",
        ["Texas AI campus", "Southaven,\nMississippi"],
        [24, 45],
        ["$24B", ">$45B"],
        "Estimated total project investment, not isolated power-generation spend.",
        "Bar chart comparing estimated total project investment: Texas AI campus "
        "about 24 billion dollars versus Southaven, Mississippi more than 45 billion dollars.",
    )
    bar_chart(
        "spacex_energy_investment_bar_CN.svg",
        "重大项目投资估算（十亿美元）",
        ["得克萨斯州\nAI 园区", "密西西比州\nSouthaven"],
        [24, 45],
        ["240亿美元", "超450亿美元"],
        "项目总投资估算，并非仅发电部分的支出。",
        "柱状图比较据报道的项目总投资估算：得克萨斯州 AI 园区约 240 亿美元，"
        "密西西比州 Southaven 超过 450 亿美元。",
    )

    # --- Pie chart: share of combined quarterly AI segment revenue --------
    pie_chart(
        "spacex_ai_revenue_share_pie_EN.svg",
        "Share of Combined AI Segment Revenue",
        ["Q3 2025", "Q2 2026", "Q3 2026"],
        [0.813, 2.561, 7.560],
        ["$0.813B", "$2.561B", "$7.560B"],
        "Pie chart showing each quarter's share of the sum of the three reported "
        "AI segment revenue figures: Q3 2025 about 7 percent, Q2 2026 about 23 percent, "
        "Q3 2026 about 69 percent. Shares reflect only the three quarters shown, not a "
        "full-year or cumulative total.",
    )
    pie_chart(
        "spacex_ai_revenue_share_pie_CN.svg",
        "人工智能业务季度收入占比",
        ["2025年第三季度", "2026年第二季度", "2026年第三季度"],
        [0.813, 2.561, 7.560],
        ["8.13亿美元", "25.61亿美元", "75.60亿美元"],
        "饼图显示三个已披露季度的人工智能业务收入各自占三者合计的比例："
        "2025 年第三季度约 7%，2026 年第二季度约 23%，2026 年第三季度约 69%。"
        "占比仅反映图中列出的三个季度，并非全年或累计总额。",
    )


if __name__ == "__main__":
    main()
