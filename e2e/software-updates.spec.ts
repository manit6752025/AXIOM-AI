import { expect, test } from "@playwright/test";
import { ensureAuthenticated } from "./helpers/auth";

const detectedUpdate = {
  channel: "beta",
  current_version: "0.3.0-beta.8",
  latest_version: "0.4.0-beta.1",
  update_available: true,
  release: {
    tag_name: "v0.4.0-beta.1",
    name: "AXIOM Beta 1",
    html_url: "https://github.com/manit6752025/AXIOM-AI/releases/tag/v0.4.0-beta.1",
    published_at: "2026-12-01T00:00:00Z",
    prerelease: true,
  },
  installation: {
    channel: "linux_onedir",
    label: "Linux standalone bundle",
    release_tag: "v0.3.0-beta.8",
    source_ref: "v0.3.0-beta.8",
    release_channel: "beta",
    update_supported: true,
    detection: "installer_marker",
  },
  update_method: "linux_onedir",
};

test("Software Updates detects the install source and applies a confirmed verified update", async ({ page }) => {
  await ensureAuthenticated(page);
  const requested: string[] = [];
  const writes: Array<{ method: string; body: unknown }> = [];
  let installed = false;

  await page.route("**/api/diagnostics/update**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    requested.push(url.pathname + url.search);
    if (request.method() === "GET") {
      await route.fulfill({
        json: installed
          ? { ...detectedUpdate, current_version: "0.4.0-beta.1", latest_version: "0.4.0-beta.1", update_available: false }
          : detectedUpdate,
      });
      return;
    }
    const body = request.postDataJSON() as Record<string, unknown>;
    writes.push({ method: request.method(), body });
    installed = true;
    await route.fulfill({
      status: 200,
      json: {
        status: "installed",
        channel: "beta",
        previous_version: "0.3.0-beta.8",
        target_version: "0.4.0-beta.1",
        installation: detectedUpdate.installation,
        result: {
          installed_version: "0.4.0-beta.1",
          distribution: "linux_onedir",
          verified_sha256: "a".repeat(64),
          user_data_preserved: true,
          restart_required: true,
          activation: "atomic_symlink_swap",
        },
      },
    });
  });

  await page.goto("/?page=updates");
  await expect(page.getByRole("heading", { name: "Software updates", exact: true })).toBeVisible();
  await expect(page.getByText("Linux standalone bundle", { exact: true })).toBeVisible();
  await expect(page.getByText("v0.3.0-beta.8", { exact: true })).toBeVisible();
  await expect(page.getByText("v0.4.0-beta.1", { exact: true })).toBeVisible();
  await expect(page.getByLabel("AXIOM update channel")).toHaveValue("beta");
  await page.getByRole("button", { name: "Install v0.4.0-beta.1" }).click();

  await expect.poll(() => writes.length).toBe(1);
  expect(writes[0]).toEqual({ method: "POST", body: { channel: "beta", confirm: true } });
  await expect(page.getByRole("status").filter({ hasText: "AXIOM 0.4.0-beta.1 has been installed" })).toBeVisible();
  await expect(page.getByText("UP TO DATE", { exact: true })).toBeVisible();
  expect(requested.some((value) => value === "/api/diagnostics/update")).toBe(true);
});

test("Software Updates keeps custom source checkouts on the manual update path", async ({ page }) => {
  await ensureAuthenticated(page);
  await page.route("**/api/diagnostics/update**", (route) => route.fulfill({
    json: {
      ...detectedUpdate,
      installation: {
        channel: "source_checkout",
        label: "Pinned or local source checkout",
        release_tag: "v0.3.0-beta.8",
        source_ref: "implement/custom",
        release_channel: "beta",
        update_supported: false,
        detection: "installer_marker",
      },
      update_note: "This installation is a source checkout. Update it with Git in the checkout; AXIOM will not overwrite uncommitted source files.",
    },
  }));

  await page.goto("/?page=updates");
  await expect(page.getByText("Pinned or local source checkout", { exact: true })).toBeVisible();
  await expect(page.getByText("MANUAL SOURCE UPDATE", { exact: true })).toBeVisible();
  await expect(page.getByText(/will not overwrite uncommitted source files/)).toBeVisible();
  await expect(page.getByRole("button", { name: /Install v/ })).toHaveCount(0);
});
