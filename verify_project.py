import json
import math
from pathlib import Path
import torch
from main import prepare_corpus, load_model, make_sample, set_seed

ROOT=Path(__file__).resolve().parent
MODELS=('ours_gru_2x128','friend_gru_1x128','compromise_gru_1x192')

def main():
    results=[]
    for lang,prompt in (('ru','Я '),('en','Alice ')):
        text,fingerprint=prepare_corpus(ROOT/'data'/f'{lang}.txt')
        for model_name in MODELS:
            folder=ROOT/'runs'/f'{lang}_{model_name}'
            ckpt=folder/'best_model.pt'
            result=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
            assert result['text_sha256']==fingerprint, f'Text mismatch: {folder}'
            assert math.isfinite(result['test_loss']) and result['test_perplexity']>1
            model,vocab,ck=load_model(ckpt,torch.device('cpu'))
            assert ck['text_sha256']==fingerprint
            set_seed(123)
            sample=make_sample(model,vocab,prompt,35,.8,30,torch.device('cpu'))
            assert sample.startswith(prompt) and len(sample)==len(prompt)+35
            results.append(f'OK {lang}/{model_name}: params={result["num_parameters"]:,}, test_PPL={result["test_perplexity"]:.2f}, demo={sample[:25]!r}')
    root_report=ROOT/'comparison'/'recommended_architecture.json'
    assert root_report.exists()
    result='\n'.join(results)+'\nAll six checkpoints verified.\n'
    (ROOT/'comparison'/'verification.txt').write_text(result,encoding='utf-8')
    print(result)

if __name__=='__main__': main()
