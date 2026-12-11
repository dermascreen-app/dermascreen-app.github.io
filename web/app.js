/* Анализ снимка в браузере. */
(() => {
  'use strict';

  const CFG = window.DERMASCREEN;
  const $ = (id) => document.getElementById(id);
  const INPUT_SIZE = 224;
  const MAX_PIXELS = 24_000_000;

  const state = {
    file: null,
    objectUrl: null,
    captureType: 'photo',
    qualityWarning: '',
    operation: null
  };
  const modelLoads = new Map();

  const el = {
    form: $('upload-form'),
    picker: $('file-picker'),
    input: $('photo'),
    prompt: $('picker-prompt'),
    preview: $('selected-photo'),
    replace: $('replace-photo'),
    fileName: $('file-name'),
    fileError: $('file-error'),
    qualityWarning: $('quality-warning'),
    submit: $('submit-button'),
    status: $('model-status'),
    result: $('result'),
    title: $('result-title'),
    lead: $('result-lead'),
    detailsMetrics: $('details-metrics'),
    detailsFact: $('details-fact'),
    resultPhoto: $('result-photo'),
    resultCapture: $('result-capture'),
    resultDimensions: $('result-dimensions'),
    again: $('again-button'),
    back: $('result-back'),
    workbench: document.querySelector('.workbench')
  };

  /* ---------- Сообщения ---------- */
  function setStatus(text, kind) {
    el.status.textContent = text;
    el.status.classList.toggle('is-ready', kind === 'ready');
    el.status.classList.toggle('is-busy', kind === 'busy');
  }

  function showError(text) {
    el.fileError.textContent = text;
    el.fileError.hidden = !text;
  }

  function clearError() { showError(''); }

  function setQualityWarning(text) {
    state.qualityWarning = text;
    el.qualityWarning.textContent = text;
  }

  /* ---------- Файл ---------- */
  function humanSize(bytes) {
    return bytes >= 1024 * 1024 ? `${(bytes / (1024 * 1024)).toFixed(1)} МБ` : `${Math.round(bytes / 1024)} КБ`;
  }

  function isHeic(file) {
    return /\.(heic|heif)$/i.test(file.name || '') || /heic|heif/i.test(file.type || '');
  }

  function validateFile(file) {
    if (!file) return 'Сначала выберите снимок.';
    if (isHeic(file)) {
      return 'Формат HEIC (так снимает iPhone по умолчанию) не поддерживается. Сохраните снимок как JPEG или загрузите PNG или WebP.';
    }
    const typeOk = CFG.formats.includes(file.type) || /\.(jpe?g|png|webp)$/i.test(file.name || '');
    if (!typeOk) return 'Поддерживаются JPEG, PNG и WebP. Выберите файл в одном из этих форматов.';
    if (file.size > CFG.maxFileBytes) {
      return `Файл весит ${humanSize(file.size)} — это больше 15 МБ. Уменьшите снимок и попробуйте снова.`;
    }
    if (file.size === 0) return 'Файл пуст. Выберите другой снимок.';
    return '';
  }

  function updateSubmit() {
    el.submit.disabled = Boolean(state.operation) || !state.file;
    const action = state.qualityWarning ? 'Всё равно проверить' : 'Проверить снимок';
    el.submit.textContent = state.operation ? 'Проверяю…' : action;
  }

  function setFile(file, sourceLabel) {
    const problem = validateFile(file);
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.file = problem ? null : file;
    state.objectUrl = state.file ? URL.createObjectURL(state.file) : null;

    if (state.objectUrl) {
      el.preview.src = state.objectUrl;
    } else {
      el.preview.removeAttribute('src');
      el.input.value = '';
    }
    el.preview.hidden = !state.file;
    el.prompt.hidden = Boolean(state.file);
    el.replace.hidden = !state.file;
    el.fileName.textContent = state.file ? sourceLabel || `${file.name} · ${humanSize(file.size)}` : '';
    showError(problem);
    updateSubmit();
    return !problem;
  }

  function cancelOperation() {
    state.operation?.abort();
    state.operation = null;
    setQualityWarning('');
    setStatus('');
    updateSubmit();
  }

  function selectFile(file) {
    cancelOperation();
    clearResult();
    setFile(file);
  }

  function clearResult() {
    el.result.hidden = true;
    el.result.classList.remove('is-danger', 'is-calm');
  }

  /* ---------- Загрузка данных для анализа ---------- */
  function loadModel(captureType) {
    if (!modelLoads.has(captureType)) {
      const load = (async () => {
        if (!window.tf) throw new Error('TFJS_UNAVAILABLE');
        await window.tf.ready();
        const url = CFG.models[captureType].url;
        return window.tf.loadLayersModel(url + '?v=' + CFG.version);
      })();
      modelLoads.set(captureType, load);
      load.catch(() => modelLoads.delete(captureType));
    }
    return modelLoads.get(captureType);
  }

  /* ---------- Подготовка снимка ---------- */
  async function decodeImage(file) {
    if (window.createImageBitmap) {
      try {
        return await createImageBitmap(file, { imageOrientation: 'from-image' });
      } catch (e) { /* запасной вариант ниже */ }
    }
    const url = URL.createObjectURL(file);
    try {
      return await new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => reject(new Error('DECODE_FAILED'));
        image.src = url;
      });
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function measurePhotoRegion(luminance, width, height, inset) {
    const left = Math.max(1, Math.round(width * inset));
    const top = Math.max(1, Math.round(height * inset));
    const right = width - left;
    const bottom = height - top;
    const pixelCount = (right - left) * (bottom - top);
    let brightnessSum = 0;
    let litPixels = 0;
    let squaredEdges = 0;

    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        const pixel = y * width + x;
        const brightness = luminance[pixel];
        brightnessSum += brightness;
        if (brightness >= 100) litPixels++;
        // Лапласиан оценивает резкость по перепадам яркости у соседних пикселей.
        const edge = 4 * brightness - luminance[pixel - 1] - luminance[pixel + 1]
          - luminance[pixel - width] - luminance[pixel + width];
        squaredEdges += edge * edge;
      }
    }

    return {
      brightness: brightnessSum / pixelCount,
      litShare: litPixels / pixelCount,
      edgeEnergy: squaredEdges / pixelCount
    };
  }

  function checkPhotoQuality(image, width, height) {
    // Единый масштаб позволяет сравнивать резкость кадров разного разрешения.
    const scale = Math.min(1, 256 / Math.max(width, height));
    const sampleWidth = Math.max(3, Math.round(width * scale));
    const sampleHeight = Math.max(3, Math.round(height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = sampleWidth;
    canvas.height = sampleHeight;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.imageSmoothingQuality = 'high';
    context.fillStyle = '#fff';
    context.fillRect(0, 0, sampleWidth, sampleHeight);
    context.drawImage(image, 0, 0, sampleWidth, sampleHeight);

    const { data } = context.getImageData(0, 0, sampleWidth, sampleHeight);
    const luminance = new Float32Array(sampleWidth * sampleHeight);
    for (let pixel = 0; pixel < luminance.length; pixel++) {
      const offset = pixel * 4;
      luminance[pixel] = 0.2126 * data[offset] + 0.7152 * data[offset + 1] + 0.0722 * data[offset + 2];
    }

    // Оцениваем освещение вдали от краёв, где часто видна рамка дерматоскопа.
    const region = measurePhotoRegion(luminance, sampleWidth, sampleHeight, 0.16);
    if (region.brightness < 80 && region.litShare <= 0.08) {
      return 'Снимок слишком тёмный. Переснимите при хорошем рассеянном свете, чтобы участок кожи был виден без теней.';
    }

    // Отдельная оценка центра сохраняет снимки с резким участком на гладком фоне.
    const minimumEdgeEnergy = 12;
    if (region.edgeEnergy < minimumEdgeEnergy &&
        measurePhotoRegion(luminance, sampleWidth, sampleHeight, 0.32).edgeEnergy < minimumEdgeEnergy) {
      return 'Снимок выглядит размытым. Наведите фокус на участок кожи и держите камеру неподвижно, пока снимаете.';
    }

    return '';
  }

  function toTensor(image) {
    // Для крупных кадров ограничиваем размер буфера Canvas.
    const maxCanvasPixels = 2_500_000;
    const width = image.naturalWidth || image.width;
    const height = image.naturalHeight || image.height;
    const scale = Math.min(1, Math.sqrt(maxCanvasPixels / (width * height)));
    const sourceWidth = Math.max(1, Math.round(width * scale));
    const sourceHeight = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = sourceWidth;
    canvas.height = sourceHeight;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.imageSmoothingEnabled = scale < 1;
    context.imageSmoothingQuality = 'high';
    context.fillStyle = '#fff';
    context.fillRect(0, 0, sourceWidth, sourceHeight);
    context.drawImage(image, 0, 0, sourceWidth, sourceHeight);
    const source = context.getImageData(0, 0, sourceWidth, sourceHeight).data;

    const output = new Float32Array(INPUT_SIZE * INPUT_SIZE * 3);
    const stepX = sourceWidth / INPUT_SIZE;
    const stepY = sourceHeight / INPUT_SIZE;
    const lastX = sourceWidth - 1;
    const lastY = sourceHeight - 1;

    // Полупиксельные центры соответствуют сетке tf.image.resize при обучении.
    for (let y = 0; y < INPUT_SIZE; y++) {
      const sourceY = Math.min(lastY, Math.max(0, (y + 0.5) * stepY - 0.5));
      const y0 = Math.floor(sourceY);
      const y1 = Math.min(lastY, y0 + 1);
      const fy = sourceY - y0;
      const row0 = y0 * sourceWidth;
      const row1 = y1 * sourceWidth;
      for (let x = 0; x < INPUT_SIZE; x++) {
        const sourceX = Math.min(lastX, Math.max(0, (x + 0.5) * stepX - 0.5));
        const x0 = Math.floor(sourceX);
        const x1 = Math.min(lastX, x0 + 1);
        const fx = sourceX - x0;
        const i00 = (row0 + x0) * 4;
        const i01 = (row0 + x1) * 4;
        const i10 = (row1 + x0) * 4;
        const i11 = (row1 + x1) * 4;
        const target = (y * INPUT_SIZE + x) * 3;
        for (let c = 0; c < 3; c++) {
          const top = source[i00 + c] * (1 - fx) + source[i01 + c] * fx;
          const bottom = source[i10 + c] * (1 - fx) + source[i11 + c] * fx;
          output[target + c] = top * (1 - fy) + bottom * fy;
        }
      }
    }

    return window.tf.tensor4d(output, [1, INPUT_SIZE, INPUT_SIZE, 3]).div(127.5).sub(1);
  }

  /* ---------- Результат ---------- */
  function percent(value) {
    const share = value * 100;
    return `${share < 10 ? share.toFixed(1).replace('.', ',') : Math.round(share)}%`;
  }

  const DANGER_LEAD = 'Запишитесь на очный осмотр и покажите врачу этот снимок. Автоматический анализ может ошибаться.';
  const CALM_LEAD = 'Если родинка появилась недавно, отличается от других, меняет размер, форму или цвет, зудит или кровоточит, запишитесь к дерматологу. По результату анализа исключить рак кожи нельзя.';

  function describePrediction(captureType, values) {
    const config = CFG.models[captureType];
    const isDermoscopy = captureType === 'dermoscopy';
    const expectedLength = isDermoscopy ? 1 : 6;
    if (values.length !== expectedLength || !values.every(value => value >= 0 && value <= 1)) {
      throw new Error('INVALID_SCORES');
    }

    const calmTitle = 'Когда стоит показать родинку врачу';
    if (isDermoscopy) {
      const [score] = values;
      const danger = score >= config.threshold;
      return {
        danger,
        title: danger ? 'Покажите родинку дерматологу' : calmTitle,
        metrics: [
          ['Балл анализа', percent(score)],
          ['Порог предупреждения', percent(config.threshold)]
        ]
      };
    }

    // Порядок выходов указан в config.js. Предупреждение по другим ракам учитывает BCC и SCC.
    const [melanoma, bcc, scc] = values;
    const otherCancer = bcc + scc;
    const danger = melanoma >= config.thresholds.melanoma || otherCancer >= config.thresholds.otherCancer;
    return {
      danger,
      title: danger ? 'Покажите этот участок кожи дерматологу' : calmTitle,
      metrics: [
        ['Балл анализа: меланома', percent(melanoma)],
        ['Порог предупреждения: меланома', percent(config.thresholds.melanoma)],
        ['Балл анализа: другие раки кожи', percent(otherCancer)],
        ['Порог предупреждения: другие раки кожи', percent(config.thresholds.otherCancer)]
      ]
    };
  }

  function renderResult({ captureType, objectUrl }, values, width, height) {
    const { danger, title, metrics } = describePrediction(captureType, values);

    el.title.textContent = title;
    el.lead.textContent = danger ? DANGER_LEAD : CALM_LEAD;
    el.result.classList.toggle('is-danger', danger);
    el.result.classList.toggle('is-calm', !danger);

    el.detailsMetrics.replaceChildren(...metrics.map(([term, value]) => {
      const wrap = document.createElement('div');
      const dt = document.createElement('dt');
      dt.textContent = term;
      const dd = document.createElement('dd');
      dd.textContent = value;
      wrap.append(dt, dd);
      return wrap;
    }));
    el.detailsFact.textContent = CFG.models[captureType].fact;

    el.resultPhoto.src = objectUrl;
    el.resultCapture.textContent = captureType === 'dermoscopy' ? 'Дерматоскопия' : 'Обычное фото';
    el.resultDimensions.textContent = width && height ? `${width} × ${height} пикс.` : '';

    el.result.hidden = false;
    el.workbench.hidden = true;
    el.result.scrollIntoView({ behavior: 'smooth', block: 'start' });
    el.title.setAttribute('tabindex', '-1');
    el.title.focus({ preventScroll: true });
  }

  async function fetchExample(button, signal) {
    const response = await fetch(button.dataset.example, { signal });
    if (!response.ok) throw new Error('EXAMPLE_FAILED');
    const blob = await response.blob();
    const name = button.dataset.example.split('/').pop();
    return new File([blob], name, { type: blob.type || 'image/jpeg' });
  }

  async function analyze(exampleButton = null, acceptQualityWarning = false) {
    if (state.operation && !exampleButton) return;

    cancelOperation();
    const operation = new AbortController();
    const { signal } = operation;
    state.operation = operation;
    updateSubmit();
    clearError();
    clearResult();

    let image;
    let prediction;
    let stage = 'file';
    try {
      if (exampleButton) {
        stage = 'example';
        setStatus('Загружаем пример снимка…', 'busy');
        const example = await fetchExample(exampleButton, signal);
        if (signal.aborted) return;
        if (!setFile(example, 'Пример снимка')) {
          setStatus('');
          return;
        }
        state.captureType = exampleButton.dataset.type;
        const radio = el.form.elements.capture;
        radio.value = state.captureType;
        el.input.value = '';
      }

      // Все асинхронные шаги одного запуска используют один снимок и один режим.
      const { file, captureType, objectUrl } = state;
      const problem = validateFile(file);
      if (problem) {
        showError(problem);
        setStatus('');
        return;
      }

      stage = 'decode';
      setStatus('Подготавливаем снимок…', 'busy');
      image = await decodeImage(file);
      if (signal.aborted) return;
      signal.addEventListener('abort', () => image.close?.(), { once: true });
      const width = image.naturalWidth || image.width;
      const height = image.naturalHeight || image.height;
      if (Math.min(width, height) < INPUT_SIZE || width * height > MAX_PIXELS) {
        showError(width * height > MAX_PIXELS
          ? 'Снимок больше 24 мегапикселей. Уменьшите его разрешение.'
          : 'Нужен снимок не меньше 224 × 224 пикселей.');
        setStatus('');
        return;
      }

      stage = 'quality';
      if (!acceptQualityWarning) {
        const warning = checkPhotoQuality(image, width, height);
        if (warning) {
          setQualityWarning(warning);
          setStatus('');
          return;
        }
      }

      stage = 'load';
      setStatus('Загружаем данные для анализа…', 'busy');
      const model = await loadModel(captureType);
      if (signal.aborted) return;

      stage = 'predict';
      setStatus('Анализируем снимок…', 'busy');
      prediction = window.tf.tidy(() => model.predict(toTensor(image)));
      const values = await prediction.data();
      if (signal.aborted) return;
      renderResult({ captureType, objectUrl }, values, width, height);
      setStatus('Анализ готов. Можно проверить другой снимок.', 'ready');
    } catch (error) {
      if (signal.aborted) return;
      console.error(error);
      const messages = {
        example: 'Не удалось загрузить пример. Выберите свой снимок.',
        decode: 'Снимок не открылся. Выберите исправный файл JPEG, PNG или WebP.',
        quality: 'Не удалось проверить качество снимка. Попробуйте выбрать снимок ещё раз.',
        load: 'Не удалось загрузить данные для анализа. Проверьте интернет и попробуйте ещё раз.',
        predict: 'Не удалось выполнить анализ. Попробуйте ещё раз или выберите другой снимок.'
      };
      showError(error.message === 'TFJS_UNAVAILABLE'
        ? 'Не удалось загрузить данные для анализа. Проверьте интернет и обновите страницу.'
        : messages[stage] || messages.predict);
      setStatus('');
    } finally {
      prediction?.dispose();
      image?.close?.();
      if (state.operation === operation) {
        state.operation = null;
        updateSubmit();
      }
    }
  }

  function resetView() {
    clearResult();
    clearError();
    setQualityWarning('');
    el.workbench.hidden = false;
    updateSubmit();
    el.workbench.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  /* ---------- События ---------- */
  function initEvents() {
    el.input.addEventListener('change', () => {
      const file = el.input.files && el.input.files[0];
      if (file) selectFile(file);
    });

    ['dragenter', 'dragover'].forEach((name) => {
      el.picker.addEventListener(name, (event) => {
        event.preventDefault();
        el.picker.classList.add('is-over');
      });
    });
    ['dragleave', 'drop'].forEach((name) => {
      el.picker.addEventListener(name, (event) => {
        event.preventDefault();
        el.picker.classList.remove('is-over');
      });
    });
    el.picker.addEventListener('drop', (event) => {
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) selectFile(file);
    });

    document.querySelectorAll('input[name="capture"]').forEach((radio) => {
      radio.addEventListener('change', () => {
        cancelOperation();
        state.captureType = radio.value;
        clearResult();
        loadModel(state.captureType).catch(() => {});
      });
    });

    document.querySelectorAll('[data-example]').forEach((button) => {
      button.addEventListener('click', () => analyze(button));
    });

    el.form.addEventListener('submit', (event) => {
      event.preventDefault();
      analyze(null, Boolean(state.qualityWarning));
    });

    el.again.addEventListener('click', resetView);
    el.back.addEventListener('click', (event) => {
      event.preventDefault();
      resetView();
    });
  }

  function initPreload() {
    const start = () => loadModel('photo').catch(() => {});
    if ('requestIdleCallback' in window) {
      requestIdleCallback(start, { timeout: 2500 });
    } else {
      setTimeout(start, 1200);
    }
  }

  initEvents();
  updateSubmit();
  initPreload();
})();
