const { expect, test } = require('@playwright/test');
const path = require('node:path');

const tensorflow = require.resolve('@tensorflow/tfjs/dist/tf.min.js');
const example = (page, name) => page.locator('[data-example="examples/' + name + '.jpg"]');

test.beforeEach(async ({ page }) => {
  await page.route('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js', route =>
    route.fulfill({ path: tensorflow, contentType: 'text/javascript' }));
});

test('анализирует четыре встроенных примера и освобождает тензоры', async ({ page }) => {
  await page.goto('/');
  const cases = [
    ['nev-phone', 'Когда стоит показать родинку врачу', 'Обычное фото'],
    ['mel-phone', 'Покажите этот участок кожи дерматологу', 'Обычное фото'],
    ['nev-dermoscopy', 'Когда стоит показать родинку врачу', 'Дерматоскопия'],
    ['mel-dermoscopy', 'Покажите родинку дерматологу', 'Дерматоскопия']
  ];
  for (const [name, title, capture] of cases) {
    await example(page, name).click();
    await expect(page.locator('#result-title')).toHaveText(title, { timeout: 15_000 });
    await expect(page.locator('#result-capture')).toHaveText(capture);
    if (name === 'mel-phone') {
      const melanomaScore = await page.locator('#details-metrics dd').first().textContent();
      const threshold = await page.evaluate(() => window.DERMASCREEN.models.photo.thresholds.melanoma);
      expect(Number.parseFloat(melanomaScore) / 100).toBeGreaterThan(threshold);
    }
    await page.locator('#again-button').click();
  }

  const tensorCount = () => page.evaluate(() => window.tf.memory().numTensors);
  const baseline = await tensorCount();
  for (let repeat = 0; repeat < 3; repeat++) {
    await page.locator('#submit-button').click();
    await expect(page.locator('#result')).toBeVisible();
    expect(await tensorCount()).toBe(baseline);
    await page.locator('#again-button').click();
  }
});

test('светлое оформление не зависит от системной темы и старой настройки', async ({ page }) => {
  await page.addInitScript(() => {
    try { localStorage.setItem('dermascreen-theme', 'ink'); } catch (e) { /* приватный режим */ }
  });
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.goto('/');

  await expect(page.locator('.styles')).toHaveCount(0);
  await expect(page.locator('[data-theme]')).toHaveCount(0);
  await expect(page.locator('html')).not.toHaveAttribute('data-style');
  expect(await page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue('--bg').trim()))
    .toBe('#f6f7fa');
  expect(await page.evaluate(() => getComputedStyle(document.documentElement).colorScheme)).toBe('light');
  expect(await page.evaluate(() => getComputedStyle(document.body).color)).toBe('rgb(29, 33, 41)');
});

test('главная и результат работают на 390 и 1350 px', async ({ page }) => {
  test.setTimeout(180_000);
  for (const width of [390, 1350]) {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/');

    const ordinaryRow = page.locator('.example-buttons').nth(0);
    const melanomaRow = page.locator('.example-buttons').nth(1);
    await expect(ordinaryRow).toContainText('Обычная родинка, фото с телефона');
    await expect(ordinaryRow).toContainText('Обычная родинка, дерматоскопия');
    await expect(melanomaRow).toContainText('Меланома, фото с телефона');
    await expect(melanomaRow).toContainText('Меланома, дерматоскопия');
    const ordinary = await ordinaryRow.boundingBox();
    const melanoma = await melanomaRow.boundingBox();
    expect(ordinary.y).toBeLessThan(melanoma.y);

    for (const [name, title, capture] of [
      ['nev-phone', 'Когда стоит показать родинку врачу', 'Обычное фото'],
      ['mel-dermoscopy', 'Покажите родинку дерматологу', 'Дерматоскопия']
    ]) {
      await example(page, name).click();
      await expect(page.locator('#result-title')).toHaveText(title, { timeout: 15_000 });
      await expect(page.locator('#result-capture')).toHaveText(capture);
      const overflow = await page.evaluate(() =>
        document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(overflow).toBeLessThanOrEqual(1);

      const guide = page.locator('#result .guide-link');
      await expect(guide).toHaveAttribute('href', '#abcde');
      await guide.click();
      await expect(page).toHaveURL(/#abcde$/);
      await expect(page.locator('#abcde')).toBeVisible();

      await page.locator('#result-back').click();
      await expect(page.locator('#result')).toBeHidden();
      await expect(page.locator('#upload-form')).toBeVisible();
    }
  }
});

test('смена режима отменяет незавершённый анализ', async ({ page }) => {
  let release;
  const held = new Promise(resolve => { release = resolve; });
  await page.route('**/models/phone/model.json*', async route => {
    await held;
    await route.continue();
  });
  try {
    await page.goto('/');
    await example(page, 'nev-phone').click();
    await expect(page.locator('#model-status')).toHaveText('Загружаем данные для анализа…');
    await page.locator('input[value="dermoscopy"]').check();
    await expect(page.locator('#submit-button')).toBeEnabled();
    await expect(page.locator('#result')).toBeHidden();
    release();

    await example(page, 'mel-dermoscopy').click();
    await expect(page.locator('#result-title')).toHaveText('Покажите родинку дерматологу', { timeout: 15_000 });
    await expect(page.locator('#result-capture')).toHaveText('Дерматоскопия');
  } finally {
    release();
  }
});

test('устаревшая загрузка примера не заменяет новый выбор', async ({ page }) => {
  let release;
  const held = new Promise(resolve => { release = resolve; });
  await page.route('**/examples/nev-phone.jpg', async route => {
    await held;
    await route.continue().catch(() => {});
  });
  try {
    await page.goto('/');
    await example(page, 'nev-phone').click();
    await expect(page.locator('#model-status')).toHaveText('Загружаем пример снимка…');
    await example(page, 'mel-dermoscopy').click();
    await expect(page.locator('#result-title')).toHaveText('Покажите родинку дерматологу', { timeout: 15_000 });
    release();
    await expect(page.locator('#result-capture')).toHaveText('Дерматоскопия');
  } finally {
    release();
  }
});

test('проверяет свет и резкость при загрузке фото в обоих режимах', async ({ page }) => {
  await page.goto('/');
  const file = page.locator('#photo');
  const submit = page.locator('#submit-button');
  const warning = page.locator('#quality-warning');
  const result = page.locator('#result');
  const cases = [
    ['nev-phone', 'photo', 'Обычное фото'],
    ['mel-dermoscopy', 'dermoscopy', 'Дерматоскопия']
  ];

  for (const [name, mode, capture] of cases) {
    await page.locator('input[value="' + mode + '"]').check();
    for (const [effect, hint] of [
      ['brightness(52%)', /Снимок слишком тёмный.*при хорошем рассеянном свете/],
      ['blur(8px)', /Снимок выглядит размытым.*Наведите фокус/]
    ]) {
      const base64 = await page.evaluate(async ({ name, effect }) => {
        const image = new Image();
        image.src = 'examples/' + name + '.jpg';
        await image.decode();
        const scale = 512 / Math.max(image.width, image.height);
        const width = Math.round(image.width * scale);
        const height = Math.round(image.height * scale);
        const canvas = document.createElement('canvas');
        const margin = 56;
        canvas.width = width + 2 * margin;
        canvas.height = height + 2 * margin;
        const context = canvas.getContext('2d');
        context.filter = effect;
        context.drawImage(image, 0, 0, canvas.width, canvas.height);

        const cropped = document.createElement('canvas');
        cropped.width = width;
        cropped.height = height;
        cropped.getContext('2d').drawImage(canvas, margin, margin, width, height, 0, 0, width, height);
        return cropped.toDataURL('image/png').split(',')[1];
      }, { name, effect });

      await file.setInputFiles({ name: name + '.png', mimeType: 'image/png', buffer: Buffer.from(base64, 'base64') });
      await submit.click();
      await expect(warning).toHaveText(hint);
      await expect(result).toBeHidden();
      await expect(submit).toHaveText('Всё равно проверить');
      await submit.click();
      await expect(result).toBeVisible({ timeout: 15_000 });
      await expect(page.locator('#result-capture')).toHaveText(capture);
      await page.locator('#again-button').click();
    }

    await file.setInputFiles(path.join(__dirname, '../../web/examples', name + '.jpg'));
    await expect(warning).toBeEmpty();
    await submit.click();
    await expect(result).toBeVisible({ timeout: 15_000 });
    await expect(page.locator('#result-capture')).toHaveText(capture);
    await page.locator('#again-button').click();
  }
});

test('различает корректный PNG без деталей и повреждённый файл', async ({ page }) => {
  await page.goto('/');
  const file = page.locator('#photo');
  await file.setInputFiles(path.join(__dirname, 'solid-224.png'));
  await page.locator('#submit-button').click();
  await expect(page.locator('#quality-warning')).toContainText('Снимок выглядит размытым');
  await expect(page.locator('#result')).toBeHidden();

  await file.setInputFiles({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('broken') });
  await page.locator('#submit-button').click();
  await expect(page.locator('#file-error')).toContainText('Снимок не открылся');
  await expect(page.locator('#quality-warning')).toBeEmpty();
  await expect(page.locator('#submit-button')).toHaveText('Проверить снимок');
  await expect(page.locator('#result')).toBeHidden();
});
