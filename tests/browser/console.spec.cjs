const {test, expect} = require("@playwright/test");

test("video and webcam sources are selectable without starting inference", async ({page}) => {
  await page.goto("/");
  await expect(page.getByRole("heading", {name: "Bandwidth and performance"})).toBeVisible();
  await expect(page.locator("#source")).toHaveValue("video");
  await expect(page.locator("#every-frame")).toBeChecked();
  await expect(page.locator("#video-analysis")).toBeVisible();
  await expect(page.locator("#start")).toBeDisabled();

  await page.locator("#source").selectOption("camera");
  await expect(page.locator("#camera-source")).toBeVisible();
  await expect(page.locator("#video-source")).toBeHidden();
  await expect(page.locator("#video-analysis")).toBeHidden();
  await expect(page.locator("#start")).toBeEnabled();

  await page.locator("#mode").selectOption("target");
  await expect(page.locator("#target-section")).toBeVisible();
  await expect(page.locator("#mode-help")).toContainText("not a headcount");
  const hasTarget = await page.locator("#target option").count() > 0;
  expect(await page.locator("#start").isDisabled()).toBe(!hasTarget);
});

test("analytics, date filters, and retention controls are available", async ({page}) => {
  await page.goto("/");
  await expect(page.locator("#event-start")).toHaveAttribute("type", "date");
  await expect(page.locator("#event-end")).toHaveAttribute("type", "date");
  await expect(page.locator("#event-category")).toBeVisible();
  await expect(page.locator("#clear-events")).toBeVisible();
  await expect(page.locator("#fps-chart")).toBeVisible();
  await expect(page.locator("#bandwidth-chart")).toBeVisible();
});

test("custom object labels are available with YOLO-World", async ({page}) => {
  await page.goto("/");
  await expect(page.locator("#world-settings")).toBeHidden();
  await page.locator("#model").selectOption("yolov8s-world.pt");
  await expect(page.locator("#world-settings")).toBeVisible();
  await expect(page.locator("#world-classes")).toHaveValue("person, phone, pen, bag, laptop, car");
});
