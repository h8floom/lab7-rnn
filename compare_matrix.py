"""Validate completed cross-language experiments and build comparative report.
Select only from validation scores. Never use held-out test results for selection.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODELS = ('ours_gru_2x128', 'friend_gru_1x128', 'compromise_gru_1x192')
LANGUAGES = ('ru', 'en')
LABELS={'ours_gru_2x128':'Моя GRU 2×128', 'friend_gru_1x128':'GRU товарища 1×128',
        'compromise_gru_1x192':'Кандидат компромисса 1×192'}
OUTPUT = ROOT/'comparison'

def main():
    OUTPUT.mkdir(exist_ok=True)
    records={}
    for lang in LANGUAGES:
        for m in MODELS:
            f=ROOT/'runs'/f'{lang}_{m}'/'summary.json'
            if not f.is_file():
                print('НЕ ОБУЧЕНО:',f.relative_to(ROOT))
                continue
            d=json.loads(f.read_text(encoding='utf-8'))
            if d.get('run_name') != f'{lang}_{m}': raise RuntimeError(f'Unexpected run name: {f}')
            records[(lang,m)]=d
    if len(records)!=6:
        print(f'Завершено {len(records)} из 6 опытов. Запусти python run_matrix.py для остальных.')
        return
    # same text and matched budgets within each language
    for lang in LANGUAGES:
        sha={records[(lang,m)]['text_sha256'] for m in MODELS}
        if len(sha)!=1: raise ValueError(f'Разные версии текстов для {lang}!')
        for field in ['seq_len','batch_size','epochs','steps_per_epoch','val_steps','test_steps']:
            val={records[(lang,m)]['architecture'][field] for m in MODELS}
            if len(val)!=1: raise ValueError(f'Неравный бюджет/последовательность: {lang} {field}={val}')
    rows=[]
    for m in MODELS:
        for lang in LANGUAGES:
            d=records[(lang,m)]
            rows.append({'language':lang,'model':m,'label':LABELS[m],
                         'params':d['num_parameters'],'best_epoch':d['best_epoch'],
                         'total_epochs':d['total_epochs'],
                         'val_loss':d['best_val_loss'],'val_ppl':d['best_val_perplexity'],
                         'test_loss':d['test_loss'],'test_ppl':d['test_perplexity'],
                         'seconds':d['elapsed_seconds']})
    with (OUTPUT/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    best_by_lang={l:min(records[(l,m)]['best_val_loss'] for m in MODELS) for l in LANGUAGES}
    params={m:max(records[(lang,m)]['num_parameters'] for lang in LANGUAGES) for m in MODELS}
    # Trade-off policy: tolerate at most 2% relative validation-loss regret
    # on EACH language, then choose the smallest architecture (max RU/EN parameters).
    # If no model meets that tolerance, choose smallest worst-language regret.
    tolerance=0.02
    ranking=[]
    for m in MODELS:
        relative={lang:records[(lang,m)]['best_val_loss']/best_by_lang[lang]-1 for lang in LANGUAGES}
        ranking.append((m,relative,max(relative.values()),params[m]))
    eligible=[r for r in ranking if r[2] <= tolerance]
    if eligible:
        ordered=sorted(eligible,key=lambda r:(r[3],r[2],r[0]))
        winner=ordered[0][0]
        rationale='<=2% validation-loss regret on each language, then minimum parameter count'
    else:
        ordered=sorted(ranking,key=lambda r:(r[2],r[3],r[0]))
        winner=ordered[0][0]
        rationale='No model within 2%; minimize worst-language validation-loss regret'
    (OUTPUT/'recommended_architecture.json').write_text(
        json.dumps({'selected_model':winner,
                    'relative_validation_tolerance':tolerance,
                    'model_max_parameters':params[winner],
                    'architecture_file':f'configs/{winner}.json',
                    'selection_policy':rationale,
                    'notes':'Uses validation metrics only; never test for model choice. Two separate sets of weights for the same architecture.'},ensure_ascii=False,indent=2),encoding='utf-8')
    # Chart: validation Loss within each language, three paired groups
    fig,ax=plt.subplots(figsize=(11,5))
    for j,lang in enumerate(LANGUAGES):
        xs=[i+0.32*j for i in range(len(MODELS))]
        ys=[records[(lang,m)]['best_val_loss'] for m in MODELS]
        ax.bar(xs,ys,width=0.30,label='Русский' if lang=='ru' else 'Английский')
    ax.set_xticks([i+.16 for i in range(len(MODELS))], [LABELS[m] for m in MODELS], rotation=15,ha='right')
    ax.set_ylabel('Validation loss (cross entropy per character; lower better)')
    ax.set_title('Сравнение архитектур на двух корпусах')
    ax.legend();ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(OUTPUT/'compare_validation.png',dpi=170);plt.close(fig)
    # Per-language training curves for the presentation
    for lang in LANGUAGES:
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        for model_key in MODELS:
            history_file=ROOT/'runs'/f'{lang}_{model_key}'/'history.csv'
            with history_file.open(encoding='utf-8-sig',newline='') as file:
                data=list(csv.DictReader(file))
            ax.plot([int(r['epoch']) for r in data],
                    [float(r['val_loss']) for r in data],
                    marker='o',markersize=2.5,label=LABELS[model_key])
        ax.set_xlabel('Эпоха')
        ax.set_ylabel('Validation loss')
        ax.set_title('Русский текст: обучение трёх архитектур' if lang=='ru' else 'Английский текст: обучение трёх архитектур')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT/f'learning_{lang}.png',dpi=160)
        plt.close(fig)
    md=['# Сводный отчёт сравнения архитектур', '', 'Данные получены повторным обучением всех трёх PyTorch-архитектур на каждом из двух корпусов.',
        'Исходник товарища на TensorFlow сохранён отдельно; переносилась архитектура, а не отсутствующие обученные веса.',
        'Деление текста 80/10/10 по непрерывным сегментам, словарь только по обучающему корпусу, одинаковые длина контекста, бюджет и генератор случайных чисел в рамках каждой языковой серии.',
        '', '| Архитектура | Язык | Параметров | Эпох | Val Loss | Val PPL | Test Loss | Test PPL |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        md.append(f'| {r["label"]} | {r["language"]} | {r["params"]:,} | {r["total_epochs"]} | {r["val_loss"]:.4f} | {r["val_ppl"]:.2f} | {r["test_loss"]:.4f} | {r["test_ppl"]:.2f} |')
    md+=['','## Выбор компромисса',
         'Для каждого языка сравниваем validation loss с лучшей validation loss на том же языке. Разрешаем не более 2% относительного ухудшения на КАЖДОМ языке и среди подходящих моделей выбираем наименьшее число параметров.',
         'Так получаем компромисс: качество остаётся близким к лучшему, а сеть становится компактнее. Тестовые данные для выбора не используются.','']
    for m,rel,worst,num in sorted(ranking,key=lambda r:(r[3],r[2])):
        md.append(f'- {LABELS[m]}: RU +{rel["ru"]:.2%}, EN +{rel["en"]:.2%}, параметров не более {num:,}; {"подходит" if worst<=tolerance else "вне допуска"}.')
    md+=['',f'**Выбранная общая архитектура: {LABELS[winner]} ({winner}).**',
         'Под общей архитектурой подразумевается одинаковая конфигурация сети, отдельно обученная на каждом языке со своим словарём и весами.',
         'Вывод ограничен двумя корпусами и данными бюджетами обучения; полнота и связность сгенерированных фраз требуют ручной оценки.',
         '', '## Что показать преподавателю',
         '1. Запуск генерации сохранённых моделей на обоих языках.',
         '2. comparison.csv и compare_validation.png.',
         '3. Пары history.csv и training_curve.png для каждого языка.',
         '4. Примеры сгенерированных текстов при равных temperatures.',
         '5. Файл recommended_architecture.json, подтверждающий компромисс.','']
    (OUTPUT/'СРАВНЕНИЕ_И_ВЫВОД.md').write_text('\n'.join(md),encoding='utf-8')
    print('\n'.join(md[:25]));print('\nФайлы: comparison/*')

if __name__=='__main__': main()
