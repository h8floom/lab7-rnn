
import argparse
import json
import os
import random
import re
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

URL = 'https://www.gutenberg.org/ebooks/11.txt.utf-8'
SEED = 42


def load_text(lang, file_path):
    path = Path(file_path)
    if not path.exists() and lang == 'en':
        print('Скачиваю английский текст Alice in Wonderland с Project Gutenberg...')
        try:
            urllib.request.urlretrieve(URL, path)
        except Exception as exc:
            raise RuntimeError(
                'Не удалось скачать книгу. Скачай Plain Text с '
                'https://www.gutenberg.org/ebooks/11 и сохрани как alice.txt'
            ) from exc
    if not path.exists():
        raise FileNotFoundError(
            f'Не найден файл {path}. Для русского текста сохрани роман как russian.txt (UTF-8).'
        )
    text = path.read_text(encoding='utf-8-sig')
    if lang == 'en':
        # Удаляем служебные заголовки и лицензии Project Gutenberg.
        start = re.search(r'\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*', text, re.I)
        end = re.search(r'\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*', text, re.I)
        if start and end and end.start() > start.end():
            text = text[start.end():end.start()]
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    if len(text) < 5000:
        raise ValueError('Текст слишком короткий: нужно хотя бы 5000 символов.')
    return text


def datasets_for_text(text, seq_len, batch_size):
    # Валидация по последним 10% текста: она не пересекается с обучающими окнами.
    split = int(len(text) * 0.9)
    train_text, val_text = text[:split], text[split:]
    alphabet = sorted(set(text))
    to_id = {char: idx for idx, char in enumerate(alphabet)}

    def make_ds(part, shuffle):
        tokens = np.fromiter((to_id[ch] for ch in part), dtype=np.int32)
        ds = tf.data.Dataset.from_tensor_slices(tokens)
        ds = ds.batch(seq_len + 1, drop_remainder=True)
        ds = ds.map(lambda chunk: (chunk[:-1], chunk[1:]),
                    num_parallel_calls=tf.data.AUTOTUNE)
        if shuffle:
            ds = ds.shuffle(buffer_size=1000, seed=SEED)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    if len(val_text) < seq_len + 1:
        raise ValueError('Слишком короткая валидационная часть: уменьши --seq.')
    return make_ds(train_text, True), make_ds(val_text, False), alphabet, to_id


def build_model(vocab_size, seq_len, architecture):
    inputs = tf.keras.Input(shape=(seq_len,), dtype='int32')
    x = tf.keras.layers.Embedding(vocab_size, 64)(inputs)
    if architecture == 'gru':
        x = tf.keras.layers.GRU(128, return_sequences=True)(x)
    elif architecture == 'lstm':
        # Пример второй архитектуры; замените точными параметрами партнёра.
        x = tf.keras.layers.LSTM(128, return_sequences=True)(x)
    elif architecture == 'compromise':
        # Одна архитектура для сравнения на английском и русском корпусах.
        x = tf.keras.layers.GRU(192, return_sequences=True)(x)
        x = tf.keras.layers.Dropout(0.15)(x)
    else:
        raise ValueError(f'Неизвестная архитектура: {architecture}')
    outputs = tf.keras.layers.Dense(vocab_size)(x)  # logits для каждого символа
    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')]
    )
    return model


def generate(model, seed, to_id, alphabet, seq_len, temperature, length):
    if temperature <= 0:
        raise ValueError('Температура должна быть больше нуля.')
    unknown = [ch for ch in seed if ch not in to_id]
    if unknown:
        raise ValueError(f'В начальной фразе есть неизвестные символы: {unknown[:5]}')
    ids = [to_id[ch] for ch in seed]
    result = seed
    for _ in range(length):
        context = ids[-seq_len:]
        # Выравниваем контекст слева; для длинных seed это не требуется.
        if len(context) < seq_len:
            context = [to_id.get(' ', 0)] * (seq_len - len(context)) + context
        inp = tf.constant([context], dtype=tf.int32)
        logits = model(inp, training=False)[0, -1, :] / temperature
        next_id = int(tf.random.categorical(logits[None, :], 1)[0, 0])
        ids.append(next_id)
        result += alphabet[next_id]
    return result


def main():
    parser = argparse.ArgumentParser(description='Лабораторная 7: генерация текста GRU/LSTM')
    parser.add_argument('--lang', choices=['en', 'ru'], default='en')
    parser.add_argument('--file', default=None, help='Путь к UTF-8 .txt')
    parser.add_argument('--arch', choices=['gru', 'lstm', 'compromise'], default='gru')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seq', type=int, default=100)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--length', type=int, default=300)
    parser.add_argument('--output', default='lab7_results')
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    os.makedirs(args.output, exist_ok=True)
    file_path = args.file or ('alice.txt' if args.lang == 'en' else 'russian.txt')
    text = load_text(args.lang, file_path)
    train_ds, val_ds, alphabet, to_id = datasets_for_text(text, args.seq, args.batch)

    print(f'Текст: {file_path}, символов: {len(text):,}, различных символов: {len(alphabet)}')
    print(f'Архитектура: {args.arch}; макс. эпох: {args.epochs}; контекст: {args.seq}')
    model = build_model(len(alphabet), args.seq, args.arch)
    model.summary()

    stem = f'{args.lang}_{args.arch}'
    checkpoint = Path(args.output) / f'{stem}.keras'
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor='val_loss',
                                           save_best_only=True, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5,
                                         restore_best_weights=True)
    ]
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=args.epochs, callbacks=callbacks)
    model = tf.keras.models.load_model(str(checkpoint))
    loss, accuracy = model.evaluate(val_ds, verbose=0)
    print(f'\nИТОГ: эпох {len(history.history["loss"])}, '
          f'val_loss={loss:.4f}, val_accuracy={accuracy:.4f}, '
          f'perplexity={np.exp(min(loss, 50)):.2f}')

    with open(Path(args.output) / f'{stem}_history.json', 'w', encoding='utf-8') as f:
        json.dump(history.history, f, ensure_ascii=False, indent=2)
    with open(Path(args.output) / f'{stem}_alphabet.json', 'w', encoding='utf-8') as f:
        json.dump(alphabet, f, ensure_ascii=False)

    plt.figure(figsize=(9, 5))
    plt.plot(history.history['loss'], label='train loss')
    plt.plot(history.history['val_loss'], label='validation loss')
    plt.xlabel('Эпоха')
    plt.ylabel('Cross-entropy loss')
    plt.title(f'Обучение {stem}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    fig_path = Path(args.output) / f'{stem}_loss.png'
    plt.savefig(fig_path, dpi=160)
    plt.close()

    # Посевная строка взята непосредственно из корпуса: гарантирован знакомый алфавит.
    preferred = 'Alice ' if args.lang == 'en' else 'Она '
    seed = preferred if all(ch in to_id for ch in preferred) else text[:min(30, args.seq)]
    samples = []
    for temperature in (0.5, 0.8, 1.1):
        generated = generate(model, seed, to_id, alphabet, args.seq,
                             temperature, args.length)
        samples.append(f'=== Temperature = {temperature} ===\n{generated}\n')
        print('\n' + samples[-1])
    (Path(args.output) / f'{stem}_generated.txt').write_text(
        '\n'.join(samples), encoding='utf-8'
    )
    print(f'\nФайлы результатов в папке: {args.output}')


if __name__ == '__main__':
    main()
