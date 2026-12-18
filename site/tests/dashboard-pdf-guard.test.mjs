import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { checkDashboardPdf } from "../scripts/check-dashboard-pdf.mjs";

test("missing or pointer-only PDF explains the offline screenshot fallback", (t) => {
  const temporary = mkdtempSync(join(tmpdir(), "dashboard-guard-"));
  t.after(() => rmSync(temporary, { recursive: true, force: true }));
  const filename = join(temporary, "dashboard.pdf");
  assert.throws(() => checkDashboardPdf(filename), /Dashboard PDF is missing.*six PNGs/);
  writeFileSync(filename, "version https://git-lfs.github.com/spec/v1\n");
  assert.throws(() => checkDashboardPdf(filename), /not a Git LFS pointer.*six PNGs/);
});
