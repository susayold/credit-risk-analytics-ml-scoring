import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

export const DASHBOARD_PDF = "credit-risk-power-bi-dashboard.pdf";
const SHA256 = "2341efb5b2615ac8ea68596d0fdae7f626d5672c2329ec9a4085e12031a1301a";
const FETCH_PDF = 'git lfs pull --include="site/public/credit-risk-power-bi-dashboard.pdf" --exclude=""';

const RECOVERY = `From the repository root run git lfs install --local --skip-repo and then: ${FETCH_PDF}. For a production preview, run npm run build from site before starting. If offline, open the six PNGs in site/public/dashboard/ directly.`;

export function checkDashboardPdf(path) {
  let file;
  try {
    file = readFileSync(path);
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
    throw new Error(`Dashboard PDF is missing. ${RECOVERY}`);
  }
  if (file.subarray(0, 5).toString() !== "%PDF-") {
    throw new Error(`Expected the dashboard PDF, not a Git LFS pointer. ${RECOVERY}`);
  }
  if (createHash("sha256").update(file).digest("hex") !== SHA256) {
    throw new Error("Unexpected dashboard PDF revision; check the published LFS object before rebuilding.");
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const directory = process.argv.includes("--built") ? "dist/client" : "public";
  checkDashboardPdf(new URL(`../${directory}/${DASHBOARD_PDF}`, import.meta.url));
}
