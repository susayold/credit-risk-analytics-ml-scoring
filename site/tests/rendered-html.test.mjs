import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";
import { checkDashboardPdf, DASHBOARD_PDF } from "../scripts/check-dashboard-pdf.mjs";

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);
  return worker.fetch(new Request("http://localhost/", { headers: { accept: "text/html" } }), {
    ASSETS: { fetch: async () => new Response("Not found", { status: 404 }) },
  }, { waitUntil() {}, passThroughOnException() {} });
}

test("server-renders the credit risk portfolio", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  assert.match(response.headers.get("content-type") ?? "", /^text\/html\b/i);
  const html = await response.text();
  assert.match(html, /Credit Risk Analytics &amp; ML Scoring Pipeline/i);
  assert.match(html, /307,511/);
  assert.match(html, /Power BI/);
  assert.match(html, /0\.7907/);
  assert.match(html, /69\.1%/);
  const card = JSON.parse(readFileSync(new URL("../../models/champion_model_card.json", import.meta.url), "utf8"));
  const [, inventory] = readFileSync(new URL("../../outputs/final/feature_inventory.csv", import.meta.url), "utf8").trim().split(/\r?\n/);
  const [columns, , , features] = inventory.split(",");
  assert.ok(html.includes(`<strong>${columns}</strong><span>master columns (${features} base features)</span>`));
  assert.ok(html.includes(`${card.split.validation_rows.toLocaleString("en-US")} labeled validation rows`));
  assert.ok(html.includes(`${(100 * card.split.validation_default_rate).toFixed(2)}% defaults`));
  assert.ok(html.includes(`${card.split.calibration_rows.toLocaleString("en-US")}-row split was used for calibration`));
  assert.match(html, /fixed holdout, not out-of-time data/);
  assert.doesNotMatch(html, /codex-preview|Your site is taking shape|react-loading-skeleton/i);
});

test("separates the six-page dashboard from the original 204-page full report", async () => {
  const html = await (await render()).text();
  const fullReport = "https://github.com/susayold/credit-risk-analytics-ml-scoring/blob/bd7509675ea72661409c117abfc22bac2320688a/reports/credit_risk_full_report.pdf";
  const anchors = Array.from(html.matchAll(/<a\b([^>]*)>([\s\S]*?)<\/a>/g));
  for (const [href, label] of [
    [`/${DASHBOARD_PDF}`, "Dashboard PDF · 6 pages"],
    [fullReport, "Full report · 204 pages"],
  ]) {
    const links = anchors.filter(([, attrs]) => attrs.includes(`href="${href}"`));
    assert.equal(links.length, 2, label);
    for (const [, , body] of links) assert.ok(body.includes(label), label);
  }
});

test("published page description uses master columns, not feature count", async () => {
  const html = await (await render()).text();
  const description = html.match(/<meta name="description" content="([^"]+)"/)?.[1];
  const [, inventory] = readFileSync(new URL("../../outputs/final/feature_inventory.csv", import.meta.url), "utf8").trim().split(/\r?\n/);
  const [columns, , , features] = inventory.split(",");
  assert.ok(description?.includes(`${columns}-column customer master table (${features} base features)`), description);
});

test("packages the exact downloadable PDF instead of a Git LFS pointer", () => {
  checkDashboardPdf(new URL(`../dist/client/${DASHBOARD_PDF}`, import.meta.url));
});
