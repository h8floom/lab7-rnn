"""Печатает результаты нескольких запусков. Запуск: python compare.py runs/ru_gru runs/ru_rnn runs/ru_gru_large"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_folders", nargs="+", help="Папки runs/<название> с summary.json")
    args = parser.parse_args()
    summaries = []
    for folder in args.run_folders:
        f = Path(folder) / "summary.json"
        if not f.exists():
            print(f"Пропуск: нет {f}")
            continue
        result = json.loads(f.read_text(encoding="utf-8"))
        summaries.append(result)
    if not summaries:
        raise SystemExit("Нет пригодных summary.json")
    corpus_hashes = {r["text_sha256"] for r in summaries}
    if len(corpus_hashes) > 1:
        print("ВНИМАНИЕ: запуски сделаны на РАЗНЫХ текстах. Сравнивайте loss/perplexity в пределах одного корпуса.")
    print(f"{'Run':22s} {'Cell':6s} {'Params':>9s} {'Val loss':>10s} {'Val ppl':>9s} {'Test ppl':>9s} {'Epochs':>7s}")
    print("-" * 80)
    for r in sorted(summaries, key=lambda s: (s["text_sha256"], s["best_val_loss"])):
        cfg = r["architecture"]
        print(f"{r['run_name'][:22]:22s} {cfg['cell']:6s} {r['num_parameters']:9d} "
              f"{r['best_val_loss']:10.4f} {r['best_val_perplexity']:9.2f} "
              f"{r['test_perplexity']:9.2f} {r['total_epochs']:7d}")
    print("\nДля ПОДБОРА архитектуры ориентируйтесь на validation loss и качество текста, не на тест. Test ppl показываем только в финальном отчёте.")


if __name__ == "__main__":
    main()
