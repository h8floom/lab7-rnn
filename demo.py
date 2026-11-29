"""One-command demonstration of the finished laboratory."""
import json
from pathlib import Path
import torch
from main import load_model, make_sample, set_seed

ROOT=Path(__file__).resolve().parent

def main():
    choice_file=ROOT/'comparison'/'recommended_architecture.json'
    if not choice_file.exists():
        raise SystemExit('Сначала запустите: python compare_matrix.py')
    selected=json.loads(choice_file.read_text(encoding='utf-8'))['selected_model']
    print('ЛР №7: Генерация русского и английского текста')
    print('Выбранная компромиссная архитектура:',selected)
    print('Используются ОТДЕЛЬНО обученные веса для каждого языка.\n')
    for lang,prompt in [('ru','Я '),('en','Alice ')]:
        ck=ROOT/'runs'/f'{lang}_{selected}'/'best_model.pt'
        summary=json.loads((ck.parent/'summary.json').read_text(encoding='utf-8'))
        model,vocab,_=load_model(ck,torch.device('cpu'))
        print('═'*58)
        print('Язык:', 'русский' if lang=='ru' else 'английский')
        print('Архитектура:', summary['architecture']['cell'].upper(),
              'слоёв:',summary['architecture']['num_layers'],
              'hidden size:',summary['architecture']['hidden_dim'])
        print('Лучшая эпоха:',summary['best_epoch'],'Всего эпох:',summary['total_epochs'])
        print('Validation loss:',summary['best_val_loss'],
              'Test loss:',summary['test_loss'],'Test PPL:',summary['test_perplexity'])
        print('\nПример продолжения:\n')
        set_seed(42)
        print(make_sample(model,vocab,prompt,350,temperature=0.75,top_k=30,device=torch.device('cpu')))
        print()
    print('Сводная таблица: comparison/comparison.csv')
    print('График: comparison/compare_validation.png')
    print('Отчёт: ОТЧЁТ_ЛР7.docx')

if __name__=='__main__':main()
