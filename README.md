# Лабораторная №7 — RNN, генерация текста и сравнение RU/EN

Проект собран по **двум предоставленным архивам**. Русский источник — А. С. Пушкин, «Капитанская дочка»; английский — Lewis Carroll, *Alice's Adventures in Wonderland* (файл товарища, Gutenberg). Исходная программа товарища — `original_friend/lab7_rnn.py` (TensorFlow/Keras), его **обученных весов в архиве не было**. Чтобы честно сравнить архитектуры, в основном проекте архитектура товарища воссоздана на **PyTorch** и обучается заново на тех же данных и по тем же правилам, что и наша. Это не перенос Keras-весов.

## 1. Установка Windows + VS Code

Распакуйте ZIP целиком, откройте его корень через **File → Open Folder**. Откройте PowerShell в VS Code:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Если команда `py -3.11` не поддерживается, используйте `python -m venv .venv`, при условии совместимой версии Python. Если PowerShell запрещает активацию: `Set-ExecutionPolicy -Scope Process Bypass`, затем активируйте снова. Можно вместо этого запускать `\.venv\Scripts\python.exe`. CUDA не обязательна — всё работает на CPU.

## 2. Подготовленные тексты

В архив уже включены **оба корпуса**:

- `data/ru.txt` — русская «Капитанская дочка»;
- `data/en.txt` — «Алиса в Стране чудес», из английского файла удалены **служебный заголовок и лицензия Gutenberg**;
- `original_friend/alice.txt` — неизменённый исходный файл, присланный товарищем;
- `original_friend/lab7_rnn.py` — неизменённая программа товарища на TensorFlow/Keras.

Повторно скачать тексты **не нужно**. Если захотите воссоздать очистку английского файла:

```powershell
python prepare_data.py
```

## 3. Что исследуем

Символьное предсказание следующего символа: Embedding → RNN/GRU → Linear; Loss = cross-entropy. Для экспериментов используется разделение каждого корпуса: **80% обучение, 10% валидация, 10% тест** без перемешивания границ, словарь строится **только по train**. Для выбора параметров используем validation loss, а тест оставляем для окончательной проверки. Точки выборки валидации и теста выбираются с фиксированными seed; правила одинаковы в рамках каждого языка.

Для сравнительного эксперимента используются **три архитектуры**:

| Модель | Источник | Структура |
|---|---|---|
| `ours_gru_2x128` | моя | Embedding 64 → GRU 2×128, межслойный dropout .20 |
| `friend_gru_1x128` | товарища | Embedding 64 → GRU 1×128 |
| `compromise_gru_1x192` | кандидат, взятый из его режима `compromise` | Embedding 64 → GRU 1×192 → dropout .15 |

Для **сопоставимого** теста каждой сети задаются одинаковые seq_len=100, batch_size=32, learning_rate=.002, max_epochs=20, patience=5, Adam, gradient clipping и число шагов за эпоху (полный проход по разбиению). Это не полное дословное воспроизведение гиперпараметров товарища (`--batch=64`, LR=.001), а перенос его **архитектуры** в единый воспроизводимый протокол. Его исходник сохранён отдельно.

## 4. Что запустить, чтобы показать работу

### 4.1. Быстрая проверка всех 6 сочетаний (это не результаты для отчёта)

```powershell
python run_matrix.py --quick
```

### 4.2. Основной эксперимент на обоих языках

**Все шесть моделей уже обучены**, их веса и метрики включены в ZIP. Повторный запуск пропускает готовые серии:

```powershell
python run_matrix.py
```

Чтобы пересчитать все серии самостоятельно:

```powershell
python run_matrix.py --force
```

Если нужна только одна проверка, например модель товарища на русском:

```powershell
python run_matrix.py --model friend_gru_1x128 --lang ru --force
```

### 4.3. Сводное сравнение и выбор компромисса

```powershell
python compare_matrix.py
```

Результаты:

- `comparison/comparison.csv` — 6 комбинаций RU/EN;
- `comparison/compare_validation.png` — график валидационной ошибки;
- `comparison/recommended_architecture.json` — выбранная общая архитектура;
- `comparison/СРАВНЕНИЕ_И_ВЫВОД.md` — объяснение выбора.

**Критерий выбора:** допускаем не более **2% относительного отставания validation loss** от лучшего варианта на **каждом** языке, затем среди подходящих выбираем сеть с **наименьшим числом параметров**. Это компромисс по качеству и сложности. Не усредняем необработанную Perplexity RU и EN; не используем тестовые метрики для выбора модели. Никакой критерий сам по себе не гарантирует смысловую связность — нужно читать сгенерированный текст.

### 4.4. Показать генерацию на русском

```powershell
python main.py generate --checkpoint runs/ru_ours_gru_2x128/best_model.pt --prompt "Я " --length 500 --temperature 0.75
python main.py generate --checkpoint runs/ru_friend_gru_1x128/best_model.pt --prompt "Я " --length 500 --temperature 0.75
python main.py generate --checkpoint runs/ru_compromise_gru_1x192/best_model.pt --prompt "Я " --length 500 --temperature 0.75
```

### 4.5. Показать генерацию на английском

```powershell
python main.py generate --checkpoint runs/en_ours_gru_2x128/best_model.pt --prompt "Alice " --length 500 --temperature 0.75
python main.py generate --checkpoint runs/en_friend_gru_1x128/best_model.pt --prompt "Alice " --length 500 --temperature 0.75
python main.py generate --checkpoint runs/en_compromise_gru_1x192/best_model.pt --prompt "Alice " --length 500 --temperature 0.75
```

**Важно:** разные словари и **разные наборы весов** RU и EN при **одной и той же архитектуре**. Загрузка русского чекпойнта для английского текста не является корректным тестом архитектуры. Для буквального одного двуязычного набора весов потребовалось бы отдельное совместное обучение на смешанном корпусе — это другой эксперимент.

### 4.6. Повторно оценить любую модель на тестовом фрагменте

```powershell
python main.py evaluate --checkpoint runs/ru_friend_gru_1x128/best_model.pt --text data/ru.txt
python main.py evaluate --checkpoint runs/en_ours_gru_2x128/best_model.pt --text data/en.txt
```

### 4.7. Исходные русские результаты из `my.zip`

Ранее обученные модели **не удалены**:

```powershell
python compare.py runs/ru_rnn runs/ru_gru runs/ru_gru_large
python main.py generate --checkpoint runs/ru_gru_large/best_model.pt --prompt "Я " --length 500 --temperature 0.75
```

Эти исторические модели тренировались **с различными бюджетами/размерами**, поэтому результаты стоит представлять как предварительный подбор для русского текста, а не как строго сопоставимое сравнение двух языков.

## 5. Где смотреть результаты

В каждой папке `runs/<имя>/`:

- `best_model.pt` — готовые веса, параметры и словарь для повторного запуска;
- `summary.json` — лучшая эпоха, validation/test loss и perplexity, время, число параметров;
- `history.csv` — история эпох;
- `training_curve.png` — кривые train и validation;
- `samples.txt` — три примера генерации при температурах 0.65/0.85/1.05.

Сравнивайте **модели внутри одного языка**, а не абсолютные русские и английские perplexity: корпуса, словари и статистика символов разные. Даже хорошая символьная модель на одной повести может производить грамматически неправильные слова.

## 6. Как продемонстрировать исходный TensorFlow-код товарища (необязательно)

В отдельном виртуальном окружении с совместимой версией Python и TensorFlow:

```powershell
python -m pip install tensorflow matplotlib numpy
python original_friend/lab7_rnn.py --lang en --file original_friend/alice.txt --arch gru --epochs 20 --output native_friend_results
```

Это **отдельный эксперимент** по его собственным правилам (split 90/10 и другие параметры) и **не должен подменять** результаты унифицированного сравнения. Первоначально у товарища в ZIP отсутствовали `.keras` или другие обученные веса.

## 7. Документация и отчёт

- `ОТЧЁТ_ЛР7.md` — подробное объяснение постановки задачи, работы RNN/GRU, метрик, итогов, ответа на три контрольных вопроса.
- `comparison/СРАВНЕНИЕ_И_ВЫВОД.md` — автоматически сформированная таблица результатов и выбор компромисса.
- `original_friend/` — подлинный код товарища, который можно открыть на защите.
- `КОМАНДЫ_ДЛЯ_ЗАЩИТЫ.txt` — краткая шпаргалка по демонстрации.
- `demo.py` — главная команда, выводящая обе генерации; `verify_project.py` — проверка всех шести сохранённых моделей.

**На защите:** запусти по одной генерации на каждом языке, открой сравнение, покажи исходные архитектуры, объясни Cross-Entropy, Perplexity, GRU, обратное распространение по времени и компромиссный выбор.
