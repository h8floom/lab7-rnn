

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
import unicodedata
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

DEFAULT_URL = "https://tolkomedia.ru/biblioteka/kapitanskaya-dochka/skachat/txt"
SEED = 42
UNK = "<UNK>"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested):
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна. Используйте --device cpu или установите PyTorch с CUDA.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def download(args):
    print(f"Скачиваем открытый художественный текст: {args.url}")
    req = urllib.request.Request(args.url, headers={"User-Agent": "Mozilla/5.0 (education text RNN)"})
    try:
        with urllib.request.urlopen(req, timeout=35) as response:
            raw = response.read()
    except Exception as e:
        raise RuntimeError(
            "Не удалось скачать текст. Откройте ссылку в браузере, скачайте TXT "
            f"и сохраните его вручную как {args.output}. Причина: {e}"
        ) from e
    text = raw.decode("utf-8-sig")
    # Убираем служебную шапку с названием сайта и метаданными (если она есть).
    marker = "Береги честь смолоду."
    if marker in text:
        text = text[text.index(marker):]
    text = normalize_text(text)
    if len(text) < 15000:
        raise RuntimeError("Текст слишком короткий — проверьте, что скачалась именно повесть, а не веб-страница.")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"Готово: {out} | {len(text):,} символов | кодировка UTF-8")


class CharRNN(nn.Module):
    """Символьная языковая модель: Embedding -> (RNN/GRU/LSTM) -> Linear."""

    def __init__(self, vocab_size, config):
        super().__init__()
        embed_dim = int(config["embedding_dim"])
        hidden_dim = int(config["hidden_dim"])
        num_layers = int(config["num_layers"])
        dropout = float(config["dropout"]) if num_layers > 1 else 0.0
        cell = str(config["cell"]).lower()
        cell_classes = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}
        if cell not in cell_classes:
            raise ValueError("cell должен быть одним из: rnn, gru, lstm")
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.recurrent = cell_classes[cell](
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout
        )
        self.output_dropout = nn.Dropout(float(config.get("output_dropout", 0.0)))
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, state=None):
        embedded = self.embedding(x)
        features, state = self.recurrent(embedded, state)
        return self.output(self.output_dropout(features)), state


def prepare_corpus(file_path):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Нет файла: {path}. Сначала запустите команду download или сохраните TXT вручную.")
    text = normalize_text(path.read_text(encoding="utf-8-sig"))
    if len(text) < 2000:
        raise ValueError("В тексте слишком мало символов для обучения и проверки.")
    fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return text, fingerprint


def build_vocabulary(train_text):
    vocab = [UNK] + sorted(set(train_text))
    char_to_id = {ch: i for i, ch in enumerate(vocab)}
    return vocab, char_to_id


def encode(text, char_to_id):
    unknown = sum(ch not in char_to_id for ch in text)
    return np.fromiter((char_to_id.get(ch, 0) for ch in text), dtype=np.int64), unknown


def splits(text):
    """80% train, 10% val, 10% test, без перемешивания границ текста."""
    train_end = int(len(text) * 0.8)
    val_end = int(len(text) * 0.9)
    return text[:train_end], text[train_end:val_end], text[val_end:]


def random_batch(encoded, seq_len, batch_size, rng, device):
    last_start = len(encoded) - seq_len - 1
    if last_start < 0:
        raise ValueError(f"Длина участка {len(encoded)} меньше нужной последовательности {seq_len + 1}")
    starts = rng.integers(0, last_start + 1, size=batch_size)
    x = np.stack([encoded[s:s + seq_len] for s in starts])
    y = np.stack([encoded[s + 1:s + seq_len + 1] for s in starts])
    return torch.as_tensor(x, dtype=torch.long, device=device), torch.as_tensor(y, dtype=torch.long, device=device)


def average_loss(model, tokens, seq_len, batch_size, steps, seed, device):
    """Одинаковые случайные позиции для честного сравнения эпох."""
    model.eval()
    rng = np.random.default_rng(seed)
    total_loss = 0.0
    with torch.inference_mode():
        for _ in range(steps):
            x, y = random_batch(tokens, seq_len, batch_size, rng, device)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            total_loss += loss.item()
    return total_loss / steps


def make_sample(model, vocab, prompt, length, temperature, top_k, device):
    """Генерация следующего символа с temperature и top-k."""
    if temperature <= 0:
        raise ValueError("temperature должна быть положительной")
    ids = {ch: i for i, ch in enumerate(vocab)}
    if not prompt:
        prompt = " " if " " in ids else next((ch for ch in vocab if len(ch) == 1), "")
    unknown_chars = sorted(set(ch for ch in prompt if ch not in ids))
    if unknown_chars:
        raise ValueError(f"В затравке есть символы не из словаря модели: {unknown_chars}. Измените --prompt.")
    model.eval()
    result = list(prompt)
    state = None
    with torch.inference_mode():
        for ch in prompt:
            input_id = torch.tensor([[ids[ch]]], dtype=torch.long, device=device)
            logits, state = model(input_id, state)
        for _ in range(length):
            last_logits = logits[0, -1].clone() / temperature
            last_logits[0] = -float("inf")  # запрещаем генерировать служебный <UNK>
            if top_k > 0:
                k = min(top_k, len(vocab) - 1)
                values, _ = torch.topk(last_logits, k)
                last_logits[last_logits < values[-1]] = -float("inf")
            probabilities = torch.softmax(last_logits, dim=-1)
            next_id = int(torch.multinomial(probabilities, 1).item())
            result.append(vocab[next_id])
            token = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, state = model(token, state)
    return "".join(result)


def read_architecture(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ["cell", "embedding_dim", "hidden_dim", "num_layers", "dropout", "seq_len", "batch_size", "learning_rate", "epochs", "steps_per_epoch", "val_steps", "test_steps", "patience", "min_delta", "weight_decay", "clip_grad"]
    missing = [name for name in required if name not in cfg]
    if missing:
        raise ValueError(f"В конфигурации отсутствуют поля: {missing}")
    return cfg


def save_graph(history, run_dir):
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, [r["train_loss"] for r in history], label="Train loss")
    plt.plot(epochs, [r["val_loss"] for r in history], label="Validation loss")
    plt.xlabel("Эпоха")
    plt.ylabel("Cross-entropy / символ")
    plt.title("Обучение рекуррентной нейросети")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(run_dir / "training_curve.png", dpi=160)
    plt.close()


def write_history(history, dest):
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_perplexity"])
        writer.writeheader()
        writer.writerows(history)


def train(args):
    set_seed()
    start = time.monotonic()
    device = select_device(args.device)
    cfg = read_architecture(args.architecture)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.steps is not None:
        cfg["steps_per_epoch"] = args.steps
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.seq_len is not None:
        cfg["seq_len"] = args.seq_len

    text, fingerprint = prepare_corpus(args.text)
    train_text, val_text, test_text = splits(text)
    vocab, ids = build_vocabulary(train_text)
    train_ids, u1 = encode(train_text, ids)
    val_ids, u2 = encode(val_text, ids)
    test_ids, u3 = encode(test_text, ids)
    seq_len = int(cfg["seq_len"])
    batch_size = int(cfg["batch_size"])
    for name, part in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        if len(part) <= seq_len + 1:
            raise ValueError(f"Раздел {name} слишком короткий: {len(part)} символов")

    run_dir = Path("runs") / args.name
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Папка {run_dir} не пуста. Измените --name или добавьте --overwrite.")
    run_dir.mkdir(parents=True, exist_ok=True)
    model = CharRNN(len(vocab), cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    rng = np.random.default_rng(SEED)
    best_loss = float("inf")
    stale_epochs = 0
    best_epoch = 0
    history = []
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Устройство: {device} | Корпус: {len(text):,} символов | Словарь: {len(vocab)} токенов")
    print(f"Train/val/test: {len(train_ids):,}/{len(val_ids):,}/{len(test_ids):,} символов")
    print(f"Неизвестные символы val/test: {u2}/{u3} | Параметры сети: {num_params:,}")
    print(f"Архитектура: {cfg['cell'].upper()}, слоёв: {cfg['num_layers']}, нейронов: {cfg['hidden_dim']}")
    # Разбиваем обучение на непересекающиеся окна: полная эпоха
    # проходит почти весь обучающий корпус один раз (последний хвост отбрасываем).
    starts_all = np.arange(0, len(train_ids) - seq_len, seq_len, dtype=np.int64)
    full_batches = math.ceil(len(starts_all) / batch_size)
    steps_limit = int(cfg["steps_per_epoch"])
    steps_used = min(full_batches, steps_limit) if steps_limit > 0 else full_batches
    print(f"Один шаг = мини-батч (до {batch_size} фрагментов по {seq_len} символов)")
    print(f"Окон на полную эпоху: {len(starts_all)}, батчей: {full_batches}; используем {steps_used}")
    if steps_used < full_batches:
        print("ВНИМАНИЕ: задан ограниченный бюджет шагов: каждая эпоха охватывает лишь часть обучающего корпуса.")
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        losses = []
        starts = starts_all.copy()
        rng.shuffle(starts)
        for step in range(steps_used):
            chosen = starts[step * batch_size:(step + 1) * batch_size]
            xb = np.stack([train_ids[s:s + seq_len] for s in chosen])
            yb = np.stack([train_ids[s + 1:s + seq_len + 1] for s in chosen])
            x = torch.as_tensor(xb, dtype=torch.long, device=device)
            y = torch.as_tensor(yb, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["clip_grad"]))
            optimizer.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses))
        val_loss = average_loss(model, val_ids, seq_len, batch_size, int(cfg["val_steps"]), seed=777, device=device)
        val_ppl = math.exp(min(val_loss, 50))
        history.append({"epoch":epoch, "train_loss":round(train_loss,6), "val_loss":round(val_loss,6), "val_perplexity":round(val_ppl,5)})
        print(f"Эпоха {epoch:2d}/{cfg['epochs']}: train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_ppl={val_ppl:.2f}", flush=True)
        if val_loss < best_loss - float(cfg["min_delta"]):
            best_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                "format_version":1, "state_dict":model.state_dict(), "architecture":cfg,
                "vocabulary":vocab, "text_sha256":fingerprint, "best_epoch":epoch,
                "best_val_loss":best_loss, "source_text":str(args.text)
            }, run_dir / "best_model.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= int(cfg["patience"]):
                print(f"Ранняя остановка: {stale_epochs} эпох без улучшения validation loss.")
                break

    # Восстанавливаем лучшую модель; тест используем только теперь.
    checkpoint = safe_load(run_dir / "best_model.pt", device)
    model.load_state_dict(checkpoint["state_dict"])
    test_loss = average_loss(model, test_ids, seq_len, batch_size, int(cfg["test_steps"]), seed=12345, device=device)
    test_ppl = math.exp(min(test_loss, 50))
    write_history(history, run_dir / "history.csv")
    save_graph(history, run_dir)
    examples = []
    prompts = ["Я ", "Он ", "— "] if "Я" in ids else ["The ", "He ", "I "]
    for temp in [0.65, 0.85, 1.05]:
        prompt = next((p for p in prompts if all(ch in ids for ch in p)), " ")
        generated = make_sample(model, vocab, prompt, 450, temp, 30, device)
        examples.append(f"=== temperature={temp}, prompt={prompt!r} ===\n{generated}\n")
    (run_dir / "samples.txt").write_text("\n".join(examples), encoding="utf-8")
    result = {
        "run_name":args.name, "text_path":str(args.text), "text_sha256":fingerprint,
        "architecture":cfg, "device":str(device), "characters":len(text),
        "vocab_size":len(vocab), "num_parameters":num_params,
        "best_epoch":best_epoch, "total_epochs":len(history),
        "best_val_loss":round(best_loss,6), "best_val_perplexity":round(math.exp(min(best_loss,50)),5),
        "test_loss":round(test_loss,6), "test_perplexity":round(test_ppl,5),
        "elapsed_seconds":round(time.monotonic()-start,2), "unseen_chars_validation":u2,
        "unseen_chars_test":u3
    }
    (run_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЛучшая эпоха: {best_epoch} | test loss: {test_loss:.4f} | test perplexity: {test_ppl:.2f}")
    print(f"Файлы сохранены в: {run_dir.resolve()}")
    print("Посмотрите samples.txt, training_curve.png и summary.json")


def safe_load(path, device):
    # Веса модели безопаснее загружать только из доверенного источника.
    return torch.load(Path(path), map_location=device, weights_only=True)


def load_model(path, device):
    ckpt = safe_load(path, device)
    cfg = ckpt["architecture"]
    vocab = ckpt["vocabulary"]
    model = CharRNN(len(vocab), cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab, ckpt


def generate(args):
    set_seed(args.seed)
    device = select_device(args.device)
    model, vocab, ckpt = load_model(args.checkpoint, device)
    output = make_sample(model, vocab, args.prompt, args.length, args.temperature, args.top_k, device)
    print(f"Модель: {ckpt['architecture']['cell'].upper()} | эпоха: {ckpt['best_epoch']} | температура: {args.temperature}")
    print("\n" + output)
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(output, encoding="utf-8")
        print(f"\nСохранено в: {target}")


def evaluate(args):
    device = select_device(args.device)
    text, fingerprint = prepare_corpus(args.text)
    model, vocab, ckpt = load_model(args.checkpoint, device)
    if fingerprint != ckpt["text_sha256"]:
        raise ValueError(
            "Текст не совпадает с корпусом обучения! Для другой литературы/языка "
            "сначала нужно обучить ту же архитектуру заново на соответствующем тексте."
        )
    _, _, test_text = splits(text)
    ids = {ch:i for i,ch in enumerate(vocab)}
    test_tokens, unknown_count = encode(test_text, ids)
    cfg = ckpt["architecture"]
    loss = average_loss(model, test_tokens, int(cfg["seq_len"]), int(cfg["batch_size"]), int(cfg["test_steps"]), seed=12345, device=device)
    print(f"Test loss: {loss:.4f} | Test perplexity: {math.exp(min(loss,50)):.3f} | неизвестных символов: {unknown_count}")
    print("Меньше лучше; сравнивайте модели на одном и том же тексте и одинаковом тестовом фрагменте.")


def build_parser():
    parser = argparse.ArgumentParser(description="ЛР7: символьная RNN/GRU/LSTM для генерации художественного текста")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="Скачать русскую повесть в TXT")
    d.add_argument("--url", default=DEFAULT_URL)
    d.add_argument("--output", default="data/ru.txt")
    d.set_defaults(func=download)
    t = sub.add_parser("train", help="Обучить модель на тексте")
    t.add_argument("--text", default="data/ru.txt")
    t.add_argument("--architecture", default="configs/ru_gru.json")
    t.add_argument("--name", default="ru_gru")
    t.add_argument("--epochs", type=int)
    t.add_argument("--steps", type=int, help="Число мини-батчей на эпоху")
    t.add_argument("--batch-size", type=int)
    t.add_argument("--seq-len", type=int)
    t.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    t.add_argument("--overwrite", action="store_true")
    t.set_defaults(func=train)
    g = sub.add_parser("generate", help="Сгенерировать текст обученной моделью")
    g.add_argument("--checkpoint", default="runs/ru_gru/best_model.pt")
    g.add_argument("--prompt", default="Я ")
    g.add_argument("--length", type=int, default=700)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=30)
    g.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--output")
    g.set_defaults(func=generate)
    e = sub.add_parser("evaluate", help="Повторно проверить perplexity на том же тестовом фрагменте")
    e.add_argument("--checkpoint", default="runs/ru_gru/best_model.pt")
    e.add_argument("--text", default="data/ru.txt")
    e.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    e.set_defaults(func=evaluate)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
