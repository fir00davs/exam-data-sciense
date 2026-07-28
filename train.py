from __future__ import annotations

import os

import numpy as np

from sklearn.model_selection import train_test_split

from data_processor import MovieDataProcessor

from model_trainer import MovieRecommendationModel


  
# НАСТРОЙКИ
  

DATA_PATH = "data/movies_ru.csv"

PREPROCESSED_PATH = (
    "data/preprocessed_data.pkl"
)

MODEL_PATH = (
    "models/recommendation_model.pkl"
)


  


def main():

    print(
        "=" * 70
    )

    print(
        "🎬 СИСТЕМА РЕКОМЕНДАЦИИ ФИЛЬМОВ - ОБУЧЕНИЕ ML МОДЕЛИ"
    )

    print(
        "=" * 70
    )


  


    print(
        "\n[ШАГ 1/5] Обработка реальных данных..."
    )

    processor = MovieDataProcessor(

        DATA_PATH

    )

    processor.process(

        PREPROCESSED_PATH

    )

    stats = (

        processor.get_stats()

    )


    print(
        "\n📊 Статистика данных:"
    )

    print(

        f"  • Всего фильмов: "
        f"{stats['total_movies']}"

    )

    print(

        f"  • Средний рейтинг: "
        f"{stats['avg_rating']:.2f}"

    )

    print(

        f"  • Годы: "
        f"{stats['min_year']} - "
        f"{stats['max_year']}"

    )

    print(

        f"  • Среднее число оценок: "
        f"{stats['avg_num_ratings']:.1f}"

    )


  

    print(
        "\n[ШАГ 2/5] Разделение данных Train/Test..."
    )


    total_movies = len(

        processor.df

    )


    all_indices = np.arange(

        total_movies

    )


    train_indices, test_indices = (

        train_test_split(

            all_indices,

            test_size=0.2,

            random_state=42

        )

    )


    print(

        f"  • Train: "
        f"{len(train_indices)} фильмов"

    )

    print(

        f"  • Test: "
        f"{len(test_indices)} фильмов"

    )


  

    print(

        "\n[ШАГ 3/5] Обучение ML модели..."

    )


    model = MovieRecommendationModel()


    model.load_preprocessed_data(

        PREPROCESSED_PATH

    )


    model.train(

        train_indices=train_indices

    )


  

    print(

        "\n[ШАГ 4/5] Оценка качества "
        "на отложенной Test выборке..."

    )


    metrics = (

        model.evaluate_model(

            test_indices=test_indices,

            top_k=5

        )

    )


    print(

        "\n📈 РЕЗУЛЬТАТЫ ОЦЕНКИ ML МОДЕЛИ:"

    )

    print(

        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    )

    print(

        f"Precision@5: "
        f"{metrics['precision@5']:.4f}"

    )

    print(

        f"Recall@5: "
        f"{metrics['recall@5']:.4f}"

    )

    print(

        f"Hit Rate@5: "
        f"{metrics['hit_rate@5']:.4f}"

    )

    print(

        f"NDCG@5: "
        f"{metrics['ndcg@5']:.4f}"

    )

    print(

        f"Тестовых объектов: "
        f"{metrics['evaluated_samples']}"

    )


  

    print(

        "\n[ШАГ 5/5] Обучение финальной модели "
        "на всех данных..."

    )


    final_model = MovieRecommendationModel()


    final_model.load_preprocessed_data(

        PREPROCESSED_PATH

    )


    final_model.train()


    final_model.save_model(

        MODEL_PATH

    )


    print(

        "\n" + "=" * 70

    )

    print(

        "🎉 ОБУЧЕНИЕ УСПЕШНО ЗАВЕРШЕНО!"

    )

    print(

        "=" * 70

    )

    print(

        f"\n💾 Модель: "
        f"{MODEL_PATH}"

    )

    print(

        f"💾 Данные: "
        f"{PREPROCESSED_PATH}"

    )

    print(

        "\n🤖 Теперь можно запускать Telegram-бота:"

    )

    print(

        "python bot.py"

    )


  
# ЗАПУСК


if __name__ == "__main__":

    main()