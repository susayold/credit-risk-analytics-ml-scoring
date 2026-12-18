# Credit Risk Portfolio Website

Recruiter-facing case study for the Credit Risk Analytics & ML Scoring project.

The first viewport introduces the project, followed immediately by the actual six-page Power BI dashboard. The remaining sections explain business findings, ML validation, governance, and links to reproducible evidence.

## Local Preview

```bash
# From the repository root, hydrate this single Git LFS asset.
git lfs install --local --skip-repo
git lfs pull --include="site/public/credit-risk-power-bi-dashboard.pdf" --exclude=""
cd site
npm ci
npm run dev
```

If the PDF is unavailable and you are offline, open the six committed PNGs
in `public/dashboard/` directly. They are static screenshots. The preview
and production start checks report a missing PDF rather than serving a
Git LFS placeholder.

## Verification

```bash
npm test
```

The site is intended to be self-contained after fetching the pinned PDF. The build verifies the PDF bytes and the test checks that both download links point to the built asset. No live data service is used.
