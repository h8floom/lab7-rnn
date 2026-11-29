"""Generate defensible, source-grounded lab report and a printable DOCX."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MODELS=('ours_gru_2x128','friend_gru_1x128','compromise_gru_1x192')
LABELS={'ours_gru_2x128':'Наша GRU (2×128)','friend_gru_1x128':'GRU товарища (1×128)',
        'compromise_gru_1x192':'Промежуточная GRU (1×192)'}

def load_summary(path):
    return json.loads(path.read_text(encoding='utf-8'))

def get_sample(path,limit=310):
    s=path.read_text(encoding='utf-8')
    parts=s.split('===')
    # take start of first generated sample, sanitized inline
    first=s.split('\n',1)[1].split('\n\n===')[0].replace('\n',' ')
    return first[:limit].strip()

def construct():
    original=[]
    for name in ('ru_rnn','ru_gru','ru_gru_large'):
        original.append((name,load_summary(ROOT/'runs'/name/'summary.json')))
    grid={}
    for lang in ('ru','en'):
        for model in MODELS:
            file=ROOT/'runs'/f'{lang}_{model}'/'summary.json'
            if not file.exists(): raise FileNotFoundError(f'Сначала выполнить python run_matrix.py: {file}')
            grid[(lang,model)]=load_summary(file)
    cmpfile=ROOT/'comparison'/'recommended_architecture.json'
    if not cmpfile.exists(): raise FileNotFoundError('Сначала выполнить python compare_matrix.py')
    chosen=json.loads(cmpfile.read_text(encoding='utf-8'))['selected_model']
    ru_best=min(MODELS,key=lambda m:grid[('ru',m)]['best_val_loss'])
    en_best=min(MODELS,key=lambda m:grid[('en',m)]['best_val_loss'])
    lines=[]
    def add(*vals): lines.extend(vals)
    add('# ЛАБОРАТОРНАЯ РАБОТА №7',
        '## Рекуррентная нейронная сеть и задача генерации текста',
        '**Дисциплина:** Машинное обучение. **Вариант:** чётный. **Среда:** Python, VS Code, PyTorch.',
        '',
        '## 1. Цель и постановка задачи',
        'Обучить рекуррентную нейронную сеть генерировать русскоязычный художественный текст; подобрать её параметры. Обменяться архитектурами с товарищем, работающим с английским текстом, проверить каждую архитектуру на обоих языках и выбрать единый компромиссный вариант.',
        '',
        '## 2. Выбранные художественные тексты',
        '**Русский:** А. С. Пушкин, «Капитанская дочка». Текст выбран из-за связного литературного повествования, диалогов и разнообразных грамматических конструкций; находится в общественном достоянии.',
        '**Английский:** Lewis Carroll, *Alice\'s Adventures in Wonderland*. Файл предоставлен товарищем и очищен от служебных заголовков/лицензии Project Gutenberg.',
        f'Размеры подготовленных корпусов: русский — **{grid[("ru",chosen)]["characters"]:,}** символов; английский — **{grid[("en",chosen)]["characters"]:,}** символов.',
        '',
        '## 3. Что содержалось в присланных архивах',
        'В «my.zip» находились исходники PyTorch, русский текст, три ранее обученные модели RNN/GRU и их результаты. В «friend.zip» находились исходный код TensorFlow/Keras и английский текст. Готового обученного checkpoint товарищ не прислал.',
        'Для единого экспериментального протокола была реализована архитектура товарища в PyTorch (Embedding 64 → GRU 128 → Dense). Её веса обучались заново; это не является переносом TensorFlow-весов. Код товарища сохранён без изменений в original_friend.',
        '',
        '## 4. Предобработка и организация экспериментов',
        'Содержимое каждого произведения нормализовано по Unicode, убраны лишние пробелы. Каждый текст разделён по порядку символов на непересекающиеся сегменты 80% train, 10% validation, 10% test. Словарь символов строится только по обучающему сегменту, неизвестные символы кодируются как специальный токен <UNK>.',
        'Сеть получает последовательности по 100 символов; правильный ответ — та же последовательность, сдвинутая на один символ. Используются Embedding, рекуррентные ячейки GRU и линейный выходной слой. Обучение: Adam, cross-entropy, batch 32, learning rate 0.002, ограничение нормы градиента 1.0.',
        'В парном сравнении фиксированы правила подготовки, длина последовательности, количество мини-батчей на эпоху (полный проход), максимальные 20 эпох, random_state 42 и early stopping. Отличается архитектура. При выборе лучшей конфигурации используются только validation loss, а тестовые значения сообщаются после выбора.',
        '',
        '## 5. Подбор русской модели до обмена',
        '| Модель | Слоёв | Параметров | Фактических эпох | Test loss | Test PPL |',
        '|---|---:|---:|---:|---:|---:|')
    for name,d in original:
        a=d['architecture'];add(f'| {name} | {a["num_layers"]} | {d["num_parameters"]:,} | {d["total_epochs"]} | {d["test_loss"]:.4f} | {d["test_perplexity"]:.2f} |')
    add('Более крупная русская GRU 2×192 продемонстрировала наименьшую Test Perplexity среди трёх первоначальных опытов. При этом архитектуры обучались с разными бюджетами: этот этап является предварительным подбором, а не полностью контролируемым сравнением.',
        '',
        '## 6. Сравнительный эксперимент на двух языках',
        '| Архитектура | Язык | Число параметров | Эпох | Validation loss | Test loss | Test PPL |',
        '|---|---|---:|---:|---:|---:|---:|')
    for model in MODELS:
        for lang in ('ru','en'):
            d=grid[(lang,model)]
            add(f'| {LABELS[model]} | {"Русский" if lang=="ru" else "Английский"} | {d["num_parameters"]:,} | {d["total_epochs"]} | {d["best_val_loss"]:.4f} | {d["test_loss"]:.4f} | {d["test_perplexity"]:.2f} |')
    add('',f'Лучшая validation loss отдельно на русском: **{LABELS[ru_best]}**. На английском: **{LABELS[en_best]}**.',
        '', '## 7. Выбор компромиссной архитектуры',
        'Для каждого языка validation loss каждого варианта сравнивалась с лучшей validation loss на том же языке. Компромисс выбирался по правилу: отставание не более 2% по validation loss на каждом языке, затем минимум параметров среди прошедших порог архитектур. Если бы никто не прошёл порог, использовали бы минимум наибольшего относительного отставания.',
        f'Выбранный компромисс по этому критерию — **{LABELS[chosen]}**. Это означает **одну и ту же архитектуру**, обученную **отдельно** на русском и английском корпусах; слова, алфавиты и веса при этом разные.',
        f'У компромиссной модели RU Test loss = **{grid[("ru",chosen)]["test_loss"]:.4f}**, Test PPL = **{grid[("ru",chosen)]["test_perplexity"]:.2f}**; EN Test loss = **{grid[("en",chosen)]["test_loss"]:.4f}**, Test PPL = **{grid[("en",chosen)]["test_perplexity"]:.2f}**.',
        'Критерий принят по валидационным значениям без подглядывания в тест. Значения PPL для двух разных языков напрямую не усреднялись из-за различий корпусов и словарей.',
        '', '## 8. Примеры сгенерированного текста (фактические результаты)',
        '**Русский, компромиссная модель, один из сохранённых примеров:**')
    add('> '+get_sample(ROOT/'runs'/f'ru_{chosen}'/'samples.txt'))
    add('', '**Английский, компромиссная модель, один из сохранённых примеров:**')
    add('> '+get_sample(ROOT/'runs'/f'en_{chosen}'/'samples.txt'))
    add('', 'Сгенерированные примеры следует оценивать с учётом ограничений: короткий обучающий корпус, символьная генерация и недостаток памяти для дальних сюжетных связей. Наличие орфографических ошибок и несуществующих слов не означает сбой кода — это реальное качество обученной модели.',
        '', '## 9. Интерпретация качества и ограничения',
        'Loss — средняя перекрёстная энтропия на символ. Perplexity = exp(loss), меньше — лучше при одинаковых условиях. Эти значения измеряют успешность предсказания следующего символа, а не полноценную семантическую связность. По кривым train/validation можно отслеживать динамику обучения и возможное переобучение.',
        'Символьная GRU может уловить характерные сочетания букв, имена и отдельные обороты, но не гарантирует связный сюжет на длинном промежутке. Логичность текста дополнительно проверяется чтением примеров при разных температурах.',
        '', '## 10. Контрольные вопросы',
        '### 1. Какой текст выбрали и почему?',
        'Я использовал «Капитанскую дочку» А. С. Пушкина, поскольку это русскоязычный художественный текст с разнообразной лексикой, диалогами и связным повествованием. Он подходит для обучения посимвольной рекуррентной модели. Для межъязыкового сравнения также использовано произведение Льюиса Кэрролла «Алиса в Стране чудес», предоставленное товарищем.',
        '### 2. Какова архитектура вашей сети?',
        'Моя исходная архитектура — Embedding(64) → двухслойная GRU(128) → линейный слой по числу символов. Использованы dropout 0.2 между рекуррентными слоями, Adam, Cross-Entropy Loss, clipping градиента, seq_len 100 и batch_size 32. Архитектура товарища — один слой GRU(128) с Embedding 64. Также испытывался промежуточный вариант GRU(192) с dropout 0.15 на выходе рекуррентного слоя.',
        '### 3. На скольких эпохах обучали и каких результатов добились?',
        f'Первоначально моя GRU 2×128 прошла **{dict(original)["ru_gru"]["total_epochs"]} эпох**, test loss **{dict(original)["ru_gru"]["test_loss"]:.4f}**, perplexity **{dict(original)["ru_gru"]["test_perplexity"]:.2f}**. После обмена все три конфигурации были заново проверены на обоих текстах при одинаковом максимуме 20 эпох и с ранней остановкой. Компромисс — {LABELS[chosen]}: русский — **{grid[("ru",chosen)]["total_epochs"]} эпох**, test PPL **{grid[("ru",chosen)]["test_perplexity"]:.2f}**; английский — **{grid[("en",chosen)]["total_epochs"]} эпох**, test PPL **{grid[("en",chosen)]["test_perplexity"]:.2f}**. Примеры из samples.txt показывают степень связности на практике.',
        '', '## 11. Вывод',
        'Рекуррентные сети можно применять для генерации символов художественного текста. В работе были построены и обучены русскоязычные модели, проведён перенос архитектуры товарища на русский корпус и обратная проверка нашей архитектуры на английском. На основании валидационных ошибок и числа параметров выбрана единая конфигурация, проверенная на обоих языках. Качество оценено по Cross-Entropy, Perplexity и примерам генерации. Несмотря на положительные результаты, модель не обеспечивает устойчивую литературную связность длинных текстов.',
        '', '## 12. Демонстрация',
        '1. Выполнить `python compare_matrix.py` и открыть `comparison/compare_validation.png`.',
        '2. Запустить `python main.py generate --checkpoint runs/ru_'+chosen+'/best_model.pt --prompt "Я " --length 500 --temperature 0.75`.',
        '3. Запустить `python main.py generate --checkpoint runs/en_'+chosen+'/best_model.pt --prompt "Alice " --length 500 --temperature 0.75`.',
        '4. Показать `history.csv`, `training_curve.png`, `summary.json`, `samples.txt` для выбранных RU и EN моделей.',
        '5. Открыть `original_friend/lab7_rnn.py` и `configs/` — показать, как перенесена архитектура.',
        '', '**Источники текстов:** Пушкин, «Капитанская дочка» — https://tolkomedia.ru/biblioteka/kapitanskaya-dochka/skachat/txt; Carroll, Alice’s Adventures in Wonderland — Project Gutenberg ebook 11 (предоставлено товарищем).')
    (ROOT/'ОТЧЁТ_ЛР7.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return lines,grid,chosen

def create_docx(lines,grid,chosen):
    from docx import Document
    from docx.shared import Cm,Pt,RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    d=Document();sec=d.sections[0]
    sec.top_margin=Cm(1.9);sec.bottom_margin=Cm(1.7);sec.left_margin=Cm(2.4);sec.right_margin=Cm(1.7)
    style=d.styles['Normal'];style.font.name='Times New Roman';style.font.size=Pt(11)
    style.paragraph_format.space_after=Pt(5)
    for heading,size in [('Title',16),('Heading 1',14),('Heading 2',12),('Heading 3',11)]:
        s=d.styles[heading];s.font.name='Times New Roman';s.font.size=Pt(size);s.font.bold=True;s.font.color.rgb=RGBColor(25,46,66)
    i=0
    while i < len(lines):
        line=lines[i].strip().replace('`','').replace("*Alice's Adventures in Wonderland*", "Alice's Adventures in Wonderland")
        if not line: i+=1;continue
        if line.startswith('|') and i+1<len(lines) and lines[i+1].startswith('|---'):
            rows=[]
            while i<len(lines) and lines[i].startswith('|'):
                rr=[c.strip() for c in lines[i].strip('|').split('|')]
                if not all(set(c)<=set(':- ') for c in rr): rows.append(rr)
                i+=1
            t=d.add_table(rows=len(rows),cols=len(rows[0]));t.style='Table Grid';t.alignment=WD_TABLE_ALIGNMENT.CENTER
            for r in range(len(rows)):
                for c in range(len(rows[r])):
                    t.cell(r,c).text=rows[r][c].replace('**','')
                    for run in t.cell(r,c).paragraphs[0].runs:run.font.size=Pt(9)
            continue
        if line.startswith('> '):
            p=d.add_paragraph(line[2:]);p.style='Quote';i+=1;continue
        if line.startswith('# '): d.add_paragraph(line[2:],style='Title')
        elif line.startswith('## '): d.add_paragraph(line[3:],style='Heading 1')
        elif line.startswith('### '): d.add_paragraph(line[4:],style='Heading 2')
        else:
            p=d.add_paragraph()
            if line.startswith('1. ') or line.startswith('2. ') or line.startswith('3. ') or line.startswith('4. ') or line.startswith('5. '):
                p.style='List Number';line=line[3:]
            # lightweight **bold** markup
            for j,part in enumerate(line.split('**')):
                run=p.add_run(part);run.bold=(j%2==1)
        i+=1
    for caption,image in [
        ('Рисунок 1 — Сравнение validation loss трёх архитектур на обоих языках',ROOT/'comparison'/'compare_validation.png'),
        ('Рисунок 2 — Динамика обучения русской компромиссной модели',ROOT/'runs'/f'ru_{chosen}'/'training_curve.png'),
        ('Рисунок 3 — Динамика обучения английской компромиссной модели',ROOT/'runs'/f'en_{chosen}'/'training_curve.png')]:
        if image.exists():
            d.add_picture(str(image),width=Cm(15.6))
            d.add_paragraph(caption).alignment=WD_ALIGN_PARAGRAPH.CENTER
    footer=sec.footer.paragraphs[0];footer.text='Лабораторная работа №7 — Рекуррентные нейронные сети';footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    d.save(ROOT/'ОТЧЁТ_ЛР7.docx')

if __name__=='__main__':
    lines,grid,chosen=construct()
    create_docx(lines,grid,chosen)
    print(f'Готово: ОТЧЁТ_ЛР7.md, ОТЧЁТ_ЛР7.docx; выбранная архитектура: {chosen}')
