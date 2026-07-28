# Movie Recommendation Diplom Project

## Что входит
- `convert_movielens.py` — конвертация MovieLens 1M в CSV на реальных данных
- `transleyter.py` — перевод только названия фильма в CSV
- `data_processor.py` — очистка и нормализация данных
- `model_trainer.py` — обучение модели рекомендаций и оценка на отложенной выборке
- `train.py` — полный запуск пайплайна обучения
- `bot.py` — Telegram-бот с интерфейсом

## Как запускать
1. Распакуйте `ml-1m.zip` в папку `ml-1m/`
2. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```
3. Сконвертируйте датасет:
   ```bash
   python convert_movielens.py
   ```
4. Переведите названия фильмов:
   ```bash
   python transleyter.py
   ```
5. Обучите модель:
   ```bash
   python train.py
   ```
6. Запустите бота:
   ```bash
   python bot.py
   ```

## Что исправлено относительно исходной версии
- убраны синтетические данные
- модель работает только на реальных признаках MovieLens
- добавлена оценка качества на отложенной выборке
- исправлены импорты и пути
- исправлен запуск `DataProcessor`
- Контентная рекомендательная модель (Content-Based Recommender System),
- использующая нормализацию признаков и Cosine Similarity для определения сходства фильмов.
