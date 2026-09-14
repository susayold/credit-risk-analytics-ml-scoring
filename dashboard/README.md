# Power BI Dashboard

This folder contains the primary business deliverable for the project: a six-page Power BI report covering portfolio health, borrower profile, affordability, credit history, payment behavior, and review prioritization.

> **Recruiter quick view:** all six Power BI pages are shown below. Click any image to open it at full size.

## Dashboard pages

| 01 · Portfolio Overview | 02 · Customer Profile |
| --- | --- |
| [![Portfolio Overview](screenshots/dashboard_page_01.png)](screenshots/dashboard_page_01.png) | [![Customer Profile](screenshots/dashboard_page_02.png)](screenshots/dashboard_page_02.png) |
| Portfolio size, default baseline and concentration. | Borrower demographics and customer composition. |

| 03 · Loan & Affordability | 04 · Credit History |
| --- | --- |
| [![Loan and Affordability](screenshots/dashboard_page_03.png)](screenshots/dashboard_page_03.png) | [![Credit History](screenshots/dashboard_page_04.png)](screenshots/dashboard_page_04.png) |
| Credit size, income and repayment-burden context. | Bureau exposure, overdue accounts and prior application outcomes. |

| 05 · Payment Behavior | 06 · Risk Segmentation |
| --- | --- |
| [![Payment Behavior](screenshots/dashboard_page_05.png)](screenshots/dashboard_page_05.png) | [![Risk Segmentation](screenshots/dashboard_page_06.png)](screenshots/dashboard_page_06.png) |
| Late payment, underpayment and revolving utilization signals. | Rule-based risk bands translated into review priorities. |

## Review flow

1. **Portfolio Overview** — How large is the portfolio and where is default concentrated?
2. **Customer Profile** — Which customer groups require descriptive monitoring?
3. **Loan & Affordability** — Is requested credit proportionate to income and repayment burden?
4. **Credit History** — Do external obligations and prior refusals reveal hidden risk?
5. **Payment Behavior** — Are late payment, underpayment or revolving utilization signals deteriorating?
6. **Risk Segmentation** — Which applications should be processed quickly, reviewed manually or controlled more closely?

## Files

- [`dashboard.pbix`](dashboard.pbix) — editable six-page Power BI report
- [`dashboard.pdf`](dashboard.pdf) — complete exported report for reviewers without Power BI Desktop
- [`screenshots/`](screenshots/) — full-resolution exports of all six pages

The dashboard's rule-based segments are designed for descriptive monitoring and review prioritization. They are separate from the LightGBM score bands reported in Step 8.
