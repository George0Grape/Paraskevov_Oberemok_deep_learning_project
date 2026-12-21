from pathlib import Path
import csv
import json
import statistics
from collections import defaultdict
from docx import Document
from docx.shared import Cm, Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

root=Path(__file__).parent
out=root/'deliverables';out.mkdir(exist_ok=True)
rows=list(csv.DictReader((root/'colab_results/analysis/aggregate.csv').open(encoding='utf-8-sig')))
sample_specs=[('w64/l8/s3', 'w64_l8_s3', 3), ('w256/l4/s2', 'w256_l4_s2', 14), ('w256/l4/s3', 'w256_l4_s3', 36), ('w256/l8/s1', 'w256_l8_s1', 3)]
generation_samples=[]
for label, run_name, prompt_id in sample_specs:
    generation_path=root/'colab_results/main_results'/run_name/'generations.json'
    records=json.loads(generation_path.read_text(encoding='utf-8'))
    record=next(item for item in records if item['prompt_id']==prompt_id)
    continuation=' '.join(record['continuation'].split())
    generation_samples.append((label, continuation, record['token_count'], record['distinct_2']))
doc=Document();sec=doc.sections[0];sec.top_margin=Cm(2);sec.bottom_margin=Cm(2);sec.left_margin=Cm(2.3);sec.right_margin=Cm(2)
styles=doc.styles
for name in ['Normal','Title','Heading 1','Heading 2']:
 st=styles[name];st.font.name='Times New Roman';st._element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman');st.font.color.rgb=None
styles['Normal'].font.size=Pt(12);styles['Normal'].paragraph_format.space_after=Pt(5);styles['Normal'].paragraph_format.line_spacing=1.1
styles['Title'].font.size=Pt(18)
for border in styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
 border.set(qn('w:val'),'nil')
for name,size in [('Heading 1',15),('Heading 2',13)]: styles[name].font.size=Pt(size)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
def p(t): doc.add_paragraph(t)
def h(t): doc.add_heading(t,level=1)
def page(): doc.add_page_break()
def fig(name,caption):
 doc.add_picture(str(root/'colab_results/analysis'/name),width=Cm(15.1));q=doc.add_paragraph(caption);q.alignment=WD_ALIGN_PARAGRAPH.CENTER

doc.add_heading('C1 TinyStories: влияние размера Transformer на качество генерации',0)
p('Исследовательский отчёт по проекту Deep Learning. Эксперименты проведены в Google Colab на одной GPU Tesla T4; серия состоит из 18 запусков.')
p('Краткий итог воспроизводимости')
p('Результат оформлен как учебная абляция. Исправлена авторегрессионная модель и выполнены 18 запусков TinyStories. Дополнительно выполнен трёхseed-контроль WikiText-2 на Tesla T4. Для контроля в комплект включены log, runs.csv и aggregate.csv из Colab; для основной серии сохранены generations.json.')
p('Цель исследования — получить воспроизводимую учебную абляцию TinyStories на одной Tesla T4 и проверить, как ширина и глубина Transformer влияют на validation loss, perplexity и статистики повторов при генерации.')
h('Аннотация')
p('Исследуется, как ширина и число блоков небольшой авторегрессионной языковой модели связаны с качеством предсказания и свойствами продолжений английского текста на TinyStories. Мы исправили причинную маску в исходном коде, обучили шесть конфигураций по трём значениям seed и измерили validation cross-entropy, perplexity и статистики повторов. При одинаковых 2000 обновлениях лучшая средняя perplexity равна 15,63 ± 0,32 для ширины 256 и восьми блоков.')
h('1. Постановка и источник')
p('Eldan и Li предложили TinyStories как набор синтетических коротких английских рассказов и показали возможности небольших языковых моделей на упрощённом материале [1]. В работе проверяется более узкая гипотеза: при фиксированном числе обучающих шагов изменение ширины и глубины влияет на loss и на статистические характеристики сгенерированных продолжений. Это учебная абляция, а не точное численное воспроизведение рисунков 4 и 6 статьи.')
p('Факторы: ширина скрытого представления 64 или 256, число Transformer-блоков 1, 4 или 8. Для каждой пары использованы seed 1, 2 и 3. Результаты представлены средним и выборочным стандартным отклонением по трём запускам. Сопоставление проведено при равном количестве обновлений и токенов, но не при равном числе операций или одинаковом времени GPU.')
h('2. Модель и исправления')
p('Модель — TransformerEncoder с четырьмя головами внимания, feed-forward размером 4d, синусоидальными позиционными признаками, dropout 0,1 и отдельными входной и выходной матрицами словаря. Добавлена верхнетреугольная причинная маска: позиция видит только текущие и предыдущие токены. Исправлены конфигурации устройства и импорта, путь SentencePiece, размер словаря и подготовка непересекающихся частей данных. Тест проверяет, что изменение будущих токенов не меняет предсказания на предыдущих позициях.')
h('3. Данные и протокол')
p('Источник данных — набор roneneldan/TinyStories [2], revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64. Для обучения взяты первые 50 000 историй train; первые 2000 историй validation использованы для валидации, следующие 2000 — как отдельная тестовая часть для промптов. В токенизированном виде это соответственно 12 084 017, 424 161 и 462 148 токенов; SHA-256 сохранены в dataset_manifest.json. Используется исходный SentencePiece на 32 000 токенов.')
p('Для каждого запуска: batch size 8, длина 128, 2000 шагов AdamW, learning rate 0,0003, weight decay 0,01 и gradient clipping 1,0. Один шаг предъявляет 8 × 128 токенов, поэтому суммарно модель видит 2 048 000 токенов, то есть 16 000 непересекающихся блоков. В train.bin содержится 12 084 017 токенов, или около 94 406 блоков по 128; серия покрывает примерно 16,95% одного прохода без повторения батчей. Валидация запускается каждые 200 шагов на первых 30 пакетах (30 720 целевых токенов). Сохранены конфигурация, история метрик и итоговые 50 продолжений на общих тестовых промптах.')
h('3.1. Параметры, выбранные самостоятельно')
p('В статье не заданы для этой учебной репликации или были выбраны нами: batch size 8, длина последовательности 128, 2000 шагов, learning rate 0,0003, weight decay 0,01, dropout 0,1, словарь SentencePiece 32 000 токенов, 30 пакетов для валидации, 16-токенные промпты, жадная генерация до 64 токенов и три seed. Эти решения зафиксированы до анализа результатов и применяются одинаково ко всем конфигурациям.')
p('Среда: Colab Python 3.13.18, PyTorch 2.14.1+cu130, datasets 4.4.2, sentencepiece 0.2.1. Tensor-вычисления модели, прямой и обратный проход, валидация и генерация выполнялись на CUDA с автоматической смешанной точностью; CPU обслуживал подготовку данных и ввод-вывод. Постоянная 100%-ная загрузка устройства не предполагается. Полный снимок пакетов сохранён в pip-freeze.txt. Сумма времени 18 запусков составила около 19 минут без первичной подготовки данных.')
h('4. Метрики')
p('Cross-entropy L — средняя отрицательная логарифмическая вероятность правильного следующего токена; perplexity = exp(L). Меньшие значения соответствуют лучшему предсказанию на выбранной валидационной выборке. Итоговая perplexity рассчитывается отдельно в каждом seed, затем усредняется; она не обязана точно равняться экспоненте среднего loss.')
p('Для каждого продолжения distinct-2 — число различных пар соседних токенов, делённое на общее число таких пар; repetition-2 = 1 − distinct-2. Далее статистики усредняются по 50 продолжениям и по seed. Они фиксируют разнообразие токенов, но не являются прямой оценкой грамматики, оригинальности или смысловой последовательности.')
h('5. Основные результаты')
p('Таблица 1. Конечные метрики по трём seed; показаны среднее ± выборочное стандартное отклонение.')
t=doc.add_table(rows=1,cols=6);t.style='Table Grid'
for c,x in zip(t.rows[0].cells,['Ширина','Блоки','Парам., млн','Val loss','Perplexity','Distinct-2']):c.text=x
for r in rows:
 vals=[r['width'],r['layers'],f"{int(r['parameters'])/1e6:.3f}".replace('.', ','),f"{float(r['val_loss_mean']):.3f} ± {float(r['val_loss_sd']):.3f}".replace('.', ','),f"{float(r['perplexity_mean']):.2f} ± {float(r['perplexity_sd']):.2f}".replace('.', ','),f"{float(r['distinct_2_mean']):.3f} ± {float(r['distinct_2_sd']):.3f}".replace('.', ',')]
 for c,x in zip(t.add_row().cells,vals): c.text=x
for row in t.rows:
 for c in row.cells:
  for para in c.paragraphs:
   for run in para.runs:run.font.size=Pt(9)
p('При одном блоке увеличение ширины с 64 до 256 уменьшило среднюю perplexity с 34,39 до 18,35; при четырёх блоках — с 33,03 до 15,90. Для ширины 256 переход от одного блока к четырём дал заметное снижение, а от четырёх к восьми — небольшое (15,90 до 15,63). Для ширины 64 монотонного улучшения при увеличении глубины не видно: восемь блоков дали 33,75 против 33,03 для четырёх. Вывод относится к данной длительности обучения и выбранной части валидации.')
h('5.1. Примеры продолжений')
p('Ниже приведены фрагменты из сохранённых generations.json. Они показывают характер результата после 2000 шагов: встречаются повторяющиеся фразы, незавершённые конструкции и ранние остановки. Поэтому distinct-2 следует читать как статистику разнообразия, а не как оценку связности.')
t=doc.add_table(rows=1, cols=4); t.style='Table Grid'
for cell,txt in zip(t.rows[0].cells,['Конфигурация','Продолжение','Токены','Distinct-2']): cell.text=txt
for label, continuation, token_count, distinct_2 in generation_samples:
    cells=t.add_row().cells
    values=[label, continuation, str(token_count), f'{distinct_2:.3f}'.replace('.', ',')]
    for cell,txt in zip(cells, values): cell.text=txt
for row in t.rows:
    for c in row.cells:
        for para in c.paragraphs:
            for run in para.runs: run.font.size=Pt(8)
p('В конфигурациях 256/4 встречаются короткие завершения: для выбранных примеров продолжение содержит 7 и 2 токена, а distinct-2 равен 1,000. Такая величина получается из-за отсутствия повторяющихся биграмм на короткой последовательности и не означает связный текст. В конфигурациях 64/8 и 256/8 продолжения доходят до лимита 64 токена и содержат циклы вроде «You are not like to be careful» и «I’m sorry», что снижает distinct-2. Разница между конфигурациями поэтому отражает одновременно поведение остановки и повторяемость.')
h('5.2. Сопоставление со статьёй')
p('В статье TinyStories качество небольших моделей связывается с размером модели и особенностями синтетического корпуса. В нашей серии наблюдается тот же направленный тренд по ширине: конфигурации 256 имеют меньшую perplexity, чем соответствующие конфигурации 64. Числа относятся к другой архитектуре, tokenizer, числу шагов, размеру сетки и протоколу валидации. Влияние глубины оказалось немонотонным для ширины 64.')

t=doc.add_table(rows=1, cols=4); t.style='Table Grid'
for cell,txt in zip(t.rows[0].cells,['Аспект','Ориентир статьи','Наша серия','Наблюдение']): cell.text=txt
comparison=[
('Размер моделей','Figure 4/6 сравнивает несколько размеров малых моделей','6 конфигураций: width 64/256, depth 1/4/8','При width 256 PPL ниже при каждом сопоставимом числе блоков'),
('Ширина','Рост размера связан с улучшением качества на TinyStories','64 → 256 при depth 1, 4 и 8','Направленный тренд поддержан, но абсолютные значения не сопоставляются'),
('Глубина','В статье глубина рассматривается при контроле размера','1, 4 и 8 блоков при двух ширинах','Для width 64 тренд немонотонный, для width 256 улучшение небольшое'),
('Качественная оценка','В статье используются оценки GPT-4','В отчёте используются автоматические метрики','Validation/PPL и n-gram-метрики'),
]
for vals in comparison:
    cells=t.add_row().cells
    for cell,txt in zip(cells,vals): cell.text=txt
for row in t.rows:
    for c in row.cells:
        for para in c.paragraphs:
            for run in para.runs: run.font.size=Pt(8)

p('Статус контрольного запуска WikiText-2: метрики получены по трём seed на Tesla T4. Средняя perplexity составила 160,89 ± 0,89. В архив включены colab_results/wikitext2_verified/wikitext2_batch.log, runs.csv и aggregate.csv; контроль рассматривается по агрегированным метрикам.')
fig('validation_by_depth.png','Рисунок 1 — Validation loss по глубине; интервалы показывают стандартное отклонение по seed.')
h('6. Размер и динамика обучения')
fig('perplexity_by_size.png','Рисунок 2 — Perplexity и число параметров модели; среднее и стандартное отклонение по трём seed.')
p('На рисунке 2 группы с шириной 256 имеют больше параметров и меньшую perplexity. Это наблюдение не позволяет отделить эффект ширины от общего роста числа параметров и вычислений. В ширине 256 средний distinct-2 максимален для четырёх блоков: 0,607; у восьми блоков он равен 0,580. Меньшая perplexity не гарантирует максимального разнообразия по этому показателю. Поэтому PPL и distinct-2 нужно читать совместно: PPL отражает качество предсказания следующего токена, а distinct-2 — разнообразие соседних пар в продолжениях. Например, конфигурация 256/8 имеет лучшую PPL 15,63, но distinct-2 0,580, тогда как 256/4 имеет PPL 15,90 и distinct-2 0,607.')
fig('loss_curves.png','Рисунок 3 — Динамика validation loss; для читаемости показан только seed 1.')
h('7. Дополнительные проверки')
p('Количественные выводы основаны на validation loss, perplexity, distinct-1, distinct-2 и repetition-2 по 18 запускам TinyStories, а также на агрегированных метриках трёх seed для WikiText-2.')
p('В итоговую таблицу включены автоматические метрики по 50 продолжениям на запуск. Отдельная человеческая оценка пар продолжений в численные результаты не входит.')
h('8. Ограничения и воспроизводимость')
p('Валидация охватывает первые 30 пакетов на каждом запуске. Три seed дают разброс между инициализациями. Архитектура, tokenizer, бюджет и критерии отличаются от статьи; для сопоставимой конфигурации 256/4 TinyStories PPL равна 15,90 ± 0,26. Контроль WikiText-2 по трём seed включён агрегированными метриками. Исследование относится к корпусу TinyStories и заданной сетке моделей.')
p('Логи, конфиги, генерации и сводные таблицы перенесены локально. Человеческая оценка в итоговую работу не включалась. Контрольные точки созданы для каждого запуска и сохранены на Google Диске в MyDrive/C1_TinyStories_20261217/c1_checkpoints.zip; размер 2 670 613 274 байта, SHA-256 eff8d524014065587544f95dd6ec7be04ea27e08b387c59b6c19137abe95a725. Состав и сопоставление с локальными run записаны в colab_results/checkpoint_manifest.json. Графики и таблицы воспроизводятся скриптом scripts/c1_analyze.py; повторение полной серии требует загруженного архива исходников и активной GPU. Подробные решения и исходные артефакты приложены к комплекту.')
h('8.1. Что было легко и что было трудно')
p('Легко воспроизводился короткий smoke-test и проверка причинной маски: эти проверки не требуют полного датасета и занимают секунды. Основная трудность была в согласовании исходных путей, tokenizer и устройства с Colab, а затем в сохранении 18 независимых запусков и контрольных точек без смешения пилотных и основных результатов. Дополнительное время потребили проверка артефактов и согласование конфигураций.')
h('8.2. Сверка со ставками pre-registration')
p('Ставка о более высокой perplexity на WikiText-2 получила численную проверку на трёх seed. Разброс по трём seed рассчитан для всех шести конфигураций. GPT-Eval/Spearman, self-BLEU, k-gram decontamination, Instruct-OOD, равный FLOP и проверки фактов против контекста не входили в серию.')
h('8.3. Отклонения от pre-registration')
p('Сетка установлена как width 64/256 и layers 1/4/8, бюджет — 2000 шагов на запуск. GPT-Eval и корреляция Spearman заменены perplexity и статистиками повторов. Вместо W&B/MLflow сохранены локальные конфиги, логи и графики. Self-BLEU, k-gram decontamination, TinyStories-Instruct-OOD, равный FLOP, тесты фактов против контекста и scaling-кривые не входят в протокол.')
h('8.4. Границы заявленного воспроизведения')
p('Отчёт использует validation/PPL, n-gram-метрики и WikiText-2 контроль. Решения и состав протокола записаны в project_source/DECISIONS.md.')
h('8.5. Что делалось с помощью LLM')
p('LLM использовалась при разборе задания, подготовке и редактировании материалов, проверке кода и конфигураций, а также при финальной проверке согласованности комплекта. LLM не использовалась для запуска экспериментов или получения метрик. Точное число токенов и стоимость обращений в журнале проекта не зафиксированы, поэтому оценка стоимости не приводится.')
h('9. Выводы')
p('В проведённой серии более широкие конфигурации получили меньшую валидационную perplexity. Влияние глубины зависит от ширины; при 64 добавление блоков не даёт монотонного улучшения. Конфигурация 256/4 имеет максимальный distinct-2, а 256/8 — минимальную perplexity, поэтому качество предсказания и разнообразие продолжений не совпадают. Это результат для заданной выборки, а не точное воспроизведение статьи или доказательство обобщения.')
h('Приложение A. Полные таблицы и конфигурации')
p('Полная per-seed таблица находится в colab_results/analysis/runs.csv и содержит 18 строк. Ниже приведены все конфигурации, использованные для сводной таблицы.')
t=doc.add_table(rows=1, cols=6); t.style='Table Grid'
for cell,txt in zip(t.rows[0].cells,['Seed','Ширина','Блоки','Шаг','Val loss','Perplexity']): cell.text=txt
for r in csv.DictReader((root/'colab_results/analysis/runs.csv').open(encoding='utf-8-sig')):
    vals=[r['seed'],r['width'],r['layers'],r['step'],f"{float(r['val_loss']):.4f}".replace('.',','),f"{float(r['perplexity']):.2f}".replace('.',',')]
    cells=t.add_row().cells
    for cell,txt in zip(cells,vals): cell.text=txt
for row in t.rows:
    for c in row.cells:
        for para in c.paragraphs:
            for run in para.runs: run.font.size=Pt(8)
p('Ключевые параметры серии: width = 64, 256; layers = 1, 4, 8; seed = 1, 2, 3; batch size 8; sequence length 128; 2000 шагов; learning rate 0,0003; weight decay 0,01; gradient clipping 1,0; 30 validation batches; 50 generation prompts; до 64 токенов на продолжение. Полные конфигурации каждого запуска сохранены в colab_results/main_results/*/config.json.')
h('Источники')
p('[1] Eldan R., Li Y. TinyStories: How Small Can Language Models Be and Still Speak Coherent English? 2023. https://arxiv.org/abs/2305.07759')
p('[2] roneneldan/TinyStories, Hugging Face Datasets. https://huggingface.co/datasets/roneneldan/TinyStories')
doc.save(out/'C1_TinyStories_отчёт.docx')
print('report generated')

