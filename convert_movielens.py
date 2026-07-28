"""
Конвертация MovieLens 1M в CSV без синтетических данных.

Результат:
- movie_id
- title
- genres
- year
- rating
- num_ratings

Запуск:
    python convert_movielens.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd


def convert_movielens_to_csv(movies_path: str, ratings_path: str, output_path: str) -> pd.DataFrame:
    print("=" * 72)
    print("🎬 КОНВЕРТАЦИЯ MOVIELENS 1M В CSV")
    print("=" * 72)

    print("\n📽️ ШАГ 1: Загрузка movies.dat...")
    movies = pd.read_csv(
        movies_path,
        sep="::",
        header=None,
        names=["movie_id", "title", "genres"],
        engine="python",
        encoding="iso-8859-1",
    )
    print(f"✓ Загружено {len(movies)} фильмов")

    print("\n⭐ ШАГ 2: Загрузка ratings.dat...")
    ratings = pd.read_csv(
        ratings_path,
        sep="::",
        header=None,
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python",
        encoding="iso-8859-1",
    )
    print(f"✓ Загружено {len(ratings)} оценок")

    print("\n🔗 ШАГ 3: Усреднение рейтингов по фильмам...")
    avg_ratings = (
        ratings.groupby("movie_id")
        .agg(rating=("rating", "mean"), num_ratings=("rating", "count"))
        .reset_index()
    )

    movies = movies.merge(avg_ratings, on="movie_id", how="inner")
    print(f"✓ Фильмов с рейтингами: {len(movies)}")

    print("\n🎭 ШАГ 4: Очистка названий и извлечение года...")
    year_extracted = movies["title"].str.extract(r"\((\d{4})\)")
    movies["year"] = pd.to_numeric(year_extracted[0], errors="coerce")
    movies["title"] = movies["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
    movies["year"] = movies["year"].fillna(movies["year"].median()).astype(int)

    movies["genres"] = movies["genres"].fillna("").astype(str)

    result = movies[["movie_id", "title", "genres", "year", "rating", "num_ratings"]].copy()
    result["rating"] = result["rating"].round(2)
    result = result.sort_values(["rating", "num_ratings"], ascending=False).reset_index(drop=True)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\n💾 CSV сохранён: {output_path}")

    print("\n" + "=" * 72)
    print("✨ КОНВЕРТАЦИЯ ЗАВЕРШЕНА")
    print("=" * 72)
    print(f"• Всего фильмов: {len(result)}")
    print(f"• Жанровых наборов: {result['genres'].nunique()}")
    print(f"• Средний рейтинг: {result['rating'].mean():.2f}")
    print(f"• Год выпуска: {result['year'].min()} - {result['year'].max()}")
    print(f"• Среднее число оценок: {result['num_ratings'].mean():.1f}")

    return result


if __name__ == "__main__":
    movies_file = "ml-1m/movies.dat"
    ratings_file = "ml-1m/ratings.dat"
    output_file = "data/movies.csv"

    if not os.path.exists(movies_file):
        raise FileNotFoundError(
            f"Файл {movies_file} не найден. Распакуйте MovieLens 1M в корень проекта."
        )
    if not os.path.exists(ratings_file):
        raise FileNotFoundError(f"Файл {ratings_file} не найден.")

    convert_movielens_to_csv(movies_file, ratings_file, output_file)