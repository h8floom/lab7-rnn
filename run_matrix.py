import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ('ours_gru_2x128', 'friend_gru_1x128', 'compromise_gru_1x192')
LANGUAGES = ('ru', 'en')

def main():
    parser = argparse.ArgumentParser(description='Формализованный эксперимент: 3 архитектуры × 2 языка')
    parser.add_argument('--quick', action='store_true', help='Smoke test, not for report')
    parser.add_argument('--force', action='store_true', help='Recreate completed experiments')
    parser.add_argument('--device', default='auto', choices=['auto','cpu','cuda'])
    parser.add_argument('--model', choices=MODELS, help='Only this architecture')
    parser.add_argument('--lang', choices=LANGUAGES, help='Only this language')
    args=parser.parse_args()
    configs = (args.model,) if args.model else MODELS
    langs = (args.lang,) if args.lang else LANGUAGES
    for m in configs:
        for lang in langs:
            name = f'{lang}_{m}'
            if args.quick: name='smoke_'+name
            target=ROOT/'runs'/name/'summary.json'
            if target.exists() and not args.force:
                print('Пропущен готовый эксперимент:',name,flush=True)
                continue
            cmd=[sys.executable,'main.py','train', '--text',f'data/{lang}.txt',
                 '--architecture',f'configs/{m}.json','--name',name,'--device',args.device]
            if args.quick: cmd.extend(['--epochs','2','--steps','6','--batch-size','8'])
            if args.force or (ROOT/'runs'/name).exists(): cmd.append('--overwrite')
            print('\n'+'='*66+'\nEXPERIMENT:', name, '\n'+' '.join(cmd)+'\n'+'='*66,flush=True)
            subprocess.run(cmd,cwd=ROOT,check=True)
    print('\nГотово. Сводка: python compare_matrix.py',flush=True)

if __name__=='__main__': main()
