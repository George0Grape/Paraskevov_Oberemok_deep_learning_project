from pathlib import Path
import csv
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'deliverables' / 'C1_TinyStories_защита.pptx'
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
navy = RGBColor(24, 38, 59)
blue = RGBColor(23, 95, 162)
grey = RGBColor(80, 91, 105)

def text(slide, x, y, w, h, content, size=22, color=navy, bold=False):
    frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    frame.word_wrap = True
    for i, line in enumerate(content.split('\n')):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.text = line
        p.font.name, p.font.size, p.font.bold, p.font.color.rgb = 'Arial', Pt(size), bold, color
        p.space_after = Pt(12)
    return frame

def slide(title, subtitle=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, .55, .35, 12.2, .6, title, 30, blue, True)
    if subtitle:
        text(s, .6, 1.05, 12.1, .5, subtitle, 15, grey)
    text(s, .6, 7.1, 11.9, .25, f'C1 TinyStories · Google Colab T4    |    {len(prs.slides)}', 10, grey)
    return s

s = slide('C1 TinyStories: размер и качество генерации', 'Экспериментальное исследование небольших языковых моделей')
text(s, .8, 1.8, 11.6, 3.5, 'Цель: получить воспроизводимую учебную абляцию TinyStories на одной Tesla T4 и проверить влияние ширины и глубины Transformer на качество текста.\n\n6 архитектур  ·  3 seed  ·  18 запусков\nРезультаты 18 запусков на GPU Tesla T4', 27)

s = slide('Протокол эксперимента', 'Одинаковое число шагов и токенов для всех моделей')
text(s, .8, 1.7, 11.8, 4.9, '• Ширина: 64 и 256; число блоков: 1, 4 и 8.\n• 2000 шагов, batch 8, длина 128 — 2 048 000 токенов на запуск.\n• 16 000 непересекающихся блоков; около 16,95% одного прохода по train.\n• 50 000 обучающих историй; 2000 validation; 2000 для тестовых промптов.\n• Validation: первые 30 пакетов; 50 промптов для генерации.', 21)

s = slide('Исправления и показатели', 'Корректная авторегрессионная модель и воспроизводимые запуски')
text(s, .8, 1.6, 11.8, 5, '• Причинная маска запрещает видеть будущие токены.\n• Исправлены пути конфигураций, токенизатор, словарь и разделение данных.\n• Validation loss — ошибка предсказания следующего токена.\n• Perplexity = exp(loss): меньше — лучше предсказание.\n• Distinct-2 измеряет разнообразие пар токенов, но не связность.', 22)

s = slide('Результаты по трём seed', 'Среднее ± стандартное отклонение; меньшая perplexity лучше')
rows = list(csv.DictReader((ROOT / 'colab_results/analysis/aggregate.csv').open(encoding='utf-8-sig')))
table = s.shapes.add_table(7, 5, Inches(.65), Inches(1.65), Inches(12), Inches(4.15)).table
for cell, label in zip(table.rows[0].cells, ['Ширина', 'Блоки', 'Параметры, млн', 'Perplexity', 'Distinct-2']): cell.text = label
for i, row in enumerate(rows, 1):
    vals = [row['width'], row['layers'], f"{int(row['parameters']) / 1e6:.3f}", f"{float(row['perplexity_mean']):.2f} ± {float(row['perplexity_sd']):.2f}", f"{float(row['distinct_2_mean']):.3f} ± {float(row['distinct_2_sd']):.3f}"]
    for cell, val in zip(table.rows[i].cells, vals): cell.text = val.replace('.', ',')
for ri, row in enumerate(table.rows):
    for cell in row.cells:
        for para in cell.text_frame.paragraphs:
            para.font.name, para.font.size, para.font.bold = 'Arial', Pt(17), ri == 0
text(s, .8, 6.15, 11.8, .6, 'Ширина 256 связана с меньшей perplexity в данной серии.', 20, blue, True)

s = slide('Размер модели и perplexity', 'На графике показаны результаты 18 запусков')
s.shapes.add_picture(str(ROOT / 'colab_results/analysis/perplexity_by_size.png'), Inches(.8), Inches(1.5), width=Inches(7.4))
text(s, 8.4, 1.8, 4.2, 4.6, '• Ширина 256: perplexity от 18,35 до 15,63.\n• У ширины 64 эффект глубины немонотонен.\n• Ширина меняет и число параметров, и стоимость вычислений.', 19)

s = slide('Дополнительные проверки', 'Какие результаты вошли в итоговую серию')
text(s, .8, 1.7, 11.7, 4.9, '• Итоговые показатели: validation loss, perplexity, distinct-1/2 и repetition-2.\n• WikiText-2 добавлен как отдельный контроль по трём seed на Tesla T4.\n• Human/GPT-Eval, Spearman и self-BLEU в серии не использовались.\n• Примеры TinyStories показывают короткие EOS-остановки и повторяющиеся циклы.\n• Все решения и отклонения собраны в DECISIONS.md.', 21)

s = slide('WikiText-2: статус контроля', 'Проверка локальных артефактов перед выводами')
text(s, .8, 1.55, 11.8, 5.2, 'TinyStories 256/4: loss 2,766 · PPL 15,90 ± 0,26\nWikiText-2: 160,89 ± 0,89, 3 seed на Tesla T4\n\n• в комплекте: log, runs.csv и aggregate.csv\n• контроль используется через агрегированные PPL по трём seed\n• TinyStories generation JSON приведены в отчёте', 20)

s = slide('Динамика обучения и pre-registration', 'Что было проверено и какие отклонения зафиксированы')
s.shapes.add_picture(str(ROOT / 'colab_results/analysis/loss_curves.png'), Inches(.7), Inches(1.45), width=Inches(7.2))
text(s, 8.25, 1.55, 4.4, 5.2, '• Более широкая модель получила меньшую perplexity.\n• WikiText-2 контроль собран по трём seed на Tesla T4.\n• Сетка: width 64/256 × depth 1/4/8.\n• Валидация — первые 30 пакетов на каждом запуске.\n• W&B/MLflow заменены локальными конфигами и логами.', 19)

s = slide('Выводы и ограничения', 'Полученные данные относятся к заданному бюджету и выбранной реализации')
text(s, .8, 1.6, 11.7, 5, '• У ширины 256 ниже perplexity во всех сопоставимых конфигурациях.\n• У 256/4 максимальный distinct-2, у 256/8 минимальная perplexity.\n• Примеры генераций показывают ранние EOS-остановки и повторяющиеся фразы.\n• Итоговые показатели: validation, perplexity и n-gram-статистики.\n• WikiText-2: 160,89 ± 0,89 по трём seed на Tesla T4.\n• Экспериментальная сетка и решения описаны в отчёте и DECISIONS.md.', 21)

prs.save(OUT)
print(OUT)
