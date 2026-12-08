# -*- coding: utf-8 -*-
"""Сборка минималистичной презентации «ДермаСкрин» (python-pptx)."""
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# --- Палитра (минимализм) ---
DARK   = RGBColor(0x11, 0x18, 0x27)   # почти чёрный
GRAY   = RGBColor(0x6B, 0x72, 0x80)   # серый
ACCENT = RGBColor(0x25, 0x63, 0xEB)   # синий акцент
LIGHT  = RGBColor(0xF3, 0xF4, 0xF6)   # светло-серый
GREEN  = RGBColor(0x16, 0xA3, 0x4A)
RED    = RGBColor(0xDC, 0x26, 0x26)
AMBER  = RGBColor(0xD9, 0x77, 0x06)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)

FONT = 'Segoe UI'

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_slide():
    return prs.slides.add_slide(BLANK)


def txt(slide, x, y, w, h, text, size=20, bold=False, color=DARK,
        align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.0):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = FONT
    return box


def rect(slide, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    return s


def rrect(slide, x, y, w, h, fill, text=None, tcolor=WHITE, tsize=16, bold=True):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if text:
        tf = s.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = text
        run.font.size = Pt(tsize)
        run.font.bold = bold
        run.font.color.rgb = tcolor
        run.font.name = FONT
    return s


def title_block(slide, text, num=None):
    txt(slide, 0.75, 0.55, 11.8, 0.9, text, size=30, bold=True, color=DARK)
    rect(slide, 0.78, 1.22, 1.4, 0.05, ACCENT)
    if num is not None:
        txt(slide, 12.3, 0.6, 0.8, 0.5, str(num), size=14, color=GRAY, align=PP_ALIGN.RIGHT)


def bullet(slide, x, y, w, lines, size=19, gap=10, color=DARK):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(5))
    tf = box.text_frame
    tf.word_wrap = True
    for i, (lead, rest) in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.15
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.bold = True
            r1.font.size = Pt(size)
            r1.font.color.rgb = color
            r1.font.name = FONT
        if rest:
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.color.rgb = color
            r2.font.name = FONT
    return box


# ================= 1. Титульный =================
s = add_slide()
txt(s, 0, 2.1, 13.333, 0.5, 'НЕЙРОСЕТЕВАЯ СИСТЕМА ОЦЕНКИ РИСКА', size=14, color=GRAY, align=PP_ALIGN.CENTER)
txt(s, 0, 2.6, 13.333, 1.2, 'ДермаСкрин', size=66, bold=True, color=DARK, align=PP_ALIGN.CENTER)
txt(s, 0, 3.9, 13.333, 0.7,
    'Умный помощник для оценки риска кожных новообразований по одной фотографии',
    size=22, color=GRAY, align=PP_ALIGN.CENTER)
rect(s, 6.17, 4.75, 1.0, 0.06, ACCENT)

# ================= 2. Проблема =================
s = add_slide()
title_block(s, 'Проблема', 2)
bullet(s, 0.75, 1.7, 11.8, [
    ('Рак кожи — ', 'одна из самых распространённых форм онкологии.'),
    ('Ранняя диагностика меланомы — ', 'выживаемость выше 95 %.'),
    ('На поздних стадиях ', 'прогноз резко ухудшается.'),
    ('Дерматолог ', 'доступен не всем и не сразу.'),
    ('Люди часто ', 'не замечают изменения родинок.'),
], size=20, gap=16)

# ================= 3. Решение =================
s = add_slide()
title_block(s, 'Решение', 3)
txt(s, 0.75, 1.6, 11.8, 0.8,
    'Помощник, который по одной фотографии оценивает визуальное сходство родинки с опасными образованиями.',
    size=20, color=DARK)
# поток
rrect(s, 0.75, 2.7, 3.5, 1.0, ACCENT, 'Фотография')
txt(s, 4.35, 2.95, 0.7, 0.5, '→', size=26, color=GRAY, align=PP_ALIGN.CENTER)
rrect(s, 5.15, 2.7, 3.5, 1.0, ACCENT, 'Нейросеть')
txt(s, 8.75, 2.95, 0.7, 0.5, '→', size=26, color=GRAY, align=PP_ALIGN.CENTER)
rrect(s, 9.55, 2.7, 3.0, 1.0, ACCENT, 'Оценка риска')
txt(s, 0.75, 4.15, 11.8, 0.7,
    'Это не диагноз — это первичная сортировка: «обратиться к врачу» или «наблюдать».',
    size=18, color=GRAY)

# ================= 4. Данные =================
s = add_slide()
title_block(s, 'Данные', 4)
txt(s, 0.75, 1.6, 11.8, 0.7, 'HAM10000 — открытый набор дерматоскопических снимков', size=20, color=DARK)
# три больших числа
stats = [('10 015', 'снимков'), ('7', 'классов диагнозов'), ('100 %', 'с медицинской разметкой')]
for i, (num, label) in enumerate(stats):
    x = 0.75 + i * 4.0
    txt(s, x, 2.6, 3.7, 1.0, num, size=44, bold=True, color=ACCENT)
    txt(s, x, 3.6, 3.7, 0.5, label, size=16, color=GRAY)
txt(s, 0.75, 4.6, 11.8, 0.6, 'Метаданные: возраст, пол, локализация, способ подтверждения диагноза.', size=17, color=GRAY)

# ================= 5. Разметка =================
s = add_slide()
title_block(s, 'Разметка: 7 классов → 2 группы риска', 5)
# высокий риск
rrect(s, 0.75, 1.7, 5.7, 3.4, RGBColor(0xFE, 0xF2, 0xF2))
txt(s, 1.05, 1.95, 5.2, 0.5, 'Высокий риск', size=20, bold=True, color=RED)
bullet(s, 1.05, 2.5, 5.1, [
    ('mel', ' — меланома'),
    ('bcc', ' — базалиома'),
    ('akiec', ' — актинический кератоз'),
], size=17, gap=8)
txt(s, 1.05, 4.35, 5.2, 0.5, '1 954 снимка', size=16, bold=True, color=RED)
# низкий риск
rrect(s, 6.9, 1.7, 5.7, 3.4, RGBColor(0xF0, 0xFD, 0xF4))
txt(s, 7.2, 1.95, 5.2, 0.5, 'Низкий риск', size=20, bold=True, color=GREEN)
bullet(s, 7.2, 2.5, 5.1, [
    ('nv', ' — невус'),
    ('bkl', ' — кератоз'),
    ('df', ' — дерматофиброма'),
    ('vasc', ' — сосудистые'),
], size=17, gap=8)
txt(s, 7.2, 4.35, 5.2, 0.5, '8 061 снимок', size=16, bold=True, color=GREEN)

# ================= 6. Анализ данных =================
s = add_slide()
title_block(s, 'Анализ данных', 6)
try:
    s.shapes.add_picture('C:/Users/Олег/Desktop/Родинки/eda_output/class_distribution.png',
                         Inches(0.75), Inches(1.55), Inches(11.8), Inches(5.3))
except Exception as e:
    txt(s, 0.75, 2.0, 11.8, 1.0, 'График распределения классов', size=20, color=GRAY)
txt(s, 0.75, 6.9, 11.8, 0.5, 'Дисбаланс классов: невусов в ~6 раз больше, чем меланом.', size=14, color=GRAY)

# ================= 7. Модель =================
s = add_slide()
title_block(s, 'Модель', 7)
bullet(s, 0.75, 1.7, 11.8, [
    ('MobileNetV2 ', '— свёрточная нейросеть (2.4 млн параметров).'),
    ('Transfer learning: ', 'предобучение на ImageNet, затем дообучение на HAM10000.'),
    ('Fine-tuning: ', 'разморозка и дообучение верхних слоёв.'),
    ('Задача: ', 'бинарная классификация — «низкий риск» / «высокий риск».'),
], size=20, gap=16)

# ================= 8. Результаты =================
s = add_slide()
title_block(s, 'Результаты', 8)
txt(s, 0.75, 1.9, 11.8, 1.0, 'ROC-AUC ≈ 0.65', size=54, bold=True, color=ACCENT)
bullet(s, 0.75, 3.2, 11.8, [
    ('Полнота (recall) по классу «высокий риск» ', '≈ 0.59'),
    ('Точность (precision) ', '≈ 0.29 — модель скорее «перестраховывается»'),
    ('Модель различает классы ', 'лучше случайного уровня'),
], size=20, gap=14)

# ================= 9. Продукт =================
s = add_slide()
title_block(s, 'Продукт', 9)
bullet(s, 0.75, 1.7, 11.8, [
    ('Веб-приложение: ', 'загрузка фото → оценка риска → рекомендация.'),
    ('Нейросеть работает в браузере ', '(TensorFlow.js) — без сервера.'),
    ('Вывод: ', 'цветовая индикация, риск-скор 0–100, памятка ABCDE.'),
], size=20, gap=16)
rrect(s, 0.75, 4.5, 7.5, 0.9, LIGHT, 'https://dermascreen-app.github.io/', tcolor=ACCENT, tsize=16, bold=False)

# ================= 10. Итоги =================
s = add_slide()
title_block(s, 'Итоги и ограничения', 10)
bullet(s, 0.75, 1.7, 11.8, [
    ('Полный цикл: ', 'данные → обучение → развёртывание.'),
], size=20, gap=16)
txt(s, 0.75, 2.7, 11.8, 0.5, 'Ограничения', size=18, bold=True, color=DARK)
bullet(s, 0.75, 3.3, 11.8, [
    ('Дерматоскоп vs смартфон — ', 'сдвиг домена.'),
    ('Обучение на CPU ', 'ограничило качество модели.'),
    ('Дисбаланс классов ', 'в исходных данных.'),
], size=18, gap=10)
txt(s, 0.75, 5.3, 11.8, 0.6, 'Направление развития: обучение на GPU и дообучение на клинических фото.',
    size=17, color=GRAY)

prs.save(Path(__file__).with_name('ДермаСкрин_презентация.pptx'))
print('Сохранено: ДермаСкрин_презентация.pptx, слайдов:', len(prs.slides._sldIdLst))
