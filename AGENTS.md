# Website maintenance

- Keep changes scoped to the requested work and preserve existing local edits.
- The Featured Classes default view in `courses.htm` shows 14 cards before Load more.
- `notices.html` and the page-load popup share `js/latest-changes.js`. It displays the latest five commit subjects from the public repository main branch, with `js/latest-changes.json` as a fallback.
- Before completing website changes, run `node scripts/generate-notices.cjs` to refresh the saved commit messages. The saved copy reflects existing commits; the live GitHub feed includes new commits after they are pushed.
- Keep the popup on both `index.html` and `courses.htm`, shown only once per browser tab session using sessionStorage. Keep a keyboard-accessible Confirm and close button; never show a second popup inside the Notices iframe.
- Validate changed JavaScript with `node --check` and run `git diff --check`.
- Commit and push only when the user authorizes it.
- Every HTML page (including any new page and any new markdown-to-HTML wrapper output) must load Google Analytics 4 via `<script src="/js/ga4-analytics.js" defer></script>` in `<head>` (or right after `<body>` for headless fragment pages with no `<head>`). `js/ga4-analytics.js` is the single shared file holding the GA4 Measurement ID — never paste Google's inline gtag.js snippet directly into a page; always reference this one file so the Measurement ID only has to be updated in one place. This tag is already baked into `blog/html/template.html` (used by `create_blog.py`) and the HTML templates in `blog/_gen_investment_pages.py` and `blog/_gen_company_research.py`, so pages generated from those keep it automatically — if you add another HTML-generating script, add the same tag to its template too.
