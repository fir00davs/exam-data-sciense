from __future__ import annotations

import os
import pickle
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class MovieDataProcessor:

    def __init__(self, file_path: str):

        self.file_path = file_path

        self.df = None

        self.scaler = StandardScaler()

        self.feature_columns = []

    # ЗАГРУЗКА ДАННЫХ

    def load_data(self):

        print(
            f"📂 Загружаю данные из {self.file_path}..."
        )

        if not os.path.exists(
            self.file_path
        ):

            raise FileNotFoundError(
                f"Файл не найден: {self.file_path}"
            )

        self.df = pd.read_csv(
            self.file_path
        )

        print(
            f"✅ Загружено {len(self.df)} фильмов"
        )

        return self.df

    # ПОИСК СТОЛБЦА

    @staticmethod
    def find_column(
        df,
        names
    ):

        for name in names:

            if name in df.columns:

                return name

        return None

    # ОЧИСТКА ДАННЫХ

    def clean_data(self):

        if self.df is None:

            raise ValueError(
                "Сначала загрузите данные."
            )

        df = self.df.copy()

        # ID

        id_col = self.find_column(

            df,

            [
                "id_фильма",
                "movie_id",
                "id",
                "movieId"
            ]

        )

        if id_col is None:

            df["movie_id"] = np.arange(
                len(df)
            )

        else:

            if id_col != "movie_id":

                df["movie_id"] = df[
                    id_col
                ]

        # НАЗВАНИЕ

        title_col = self.find_column(

            df,

            [
                "название",
                "title",
                "name"
            ]

        )

        if title_col is None:

            raise ValueError(
                "В датасете нет столбца с названием фильма."
            )

        if title_col != "title":

            df["title"] = (
                df[title_col]
                .fillna("")
                .astype(str)
            )

        # ЖАНРЫ

        genre_col = self.find_column(

            df,

            [
                "жанр",
                "жанры",
                "genres",
                "genre"
            ]

        )

        if genre_col is None:

            df["genres"] = "Не указан"

        else:

            if genre_col != "genres":

                df["genres"] = (

                    df[genre_col]

                    .fillna("")

                    .astype(str)

                )

        # ГОД

        year_col = self.find_column(

            df,

            [
                "год",
                "year"
            ]

        )

        if year_col is None:

            df["year"] = 2000

        else:

            if year_col != "year":

                df["year"] = pd.to_numeric(

                    df[year_col],

                    errors="coerce"

                )

        # РЕЙТИНГ

        rating_col = self.find_column(

            df,

            [
                "рейтинг",
                "rating",
                "score"
            ]

        )

        if rating_col is None:

            df["rating"] = 0.0

        else:

            if rating_col != "rating":

                df["rating"] = pd.to_numeric(

                    df[rating_col],

                    errors="coerce"

                )

        # КОЛИЧЕСТВО ОЦЕНОК

        ratings_col = self.find_column(

            df,

            [
                "num_ratings",
                "число_оценок",
                "количество_оценок",
                "ratings_count"
            ]

        )

        if ratings_col is None:

            df["num_ratings"] = 0.0

        else:

            if ratings_col != "num_ratings":

                df["num_ratings"] = pd.to_numeric(

                    df[ratings_col],

                    errors="coerce"

                )

        # ЗАПОЛНЕНИЕ ПРОПУСКОВ

        df["year"] = pd.to_numeric(

            df["year"],

            errors="coerce"

        ).fillna(

            df["year"].median()

            if df["year"].notna().any()

            else 2000

        )

        df["rating"] = pd.to_numeric(

            df["rating"],

            errors="coerce"

        ).fillna(0)

        df["num_ratings"] = pd.to_numeric(

            df["num_ratings"],

            errors="coerce"

        ).fillna(0)

        df["title"] = (

            df["title"]

            .fillna("")

            .astype(str)

            .str.strip()

        )

        df["genres"] = (

            df["genres"]

            .fillna("Не указан")

            .astype(str)

            .str.strip()

        )

        # УДАЛЕНИЕ ДУБЛИКАТОВ

        df = df.drop_duplicates(

            subset=["title"]

        )

        # ОГРАНИЧЕНИЕ РЕЙТИНГА

        df["rating"] = df[
            "rating"
        ].clip(

            lower=0,

            upper=5

        )

        # ГОД

        df["year"] = df[
            "year"
        ].astype(int)

        self.df = df.reset_index(
            drop=True
        )

        print(
            f"✅ После очистки: {len(self.df)} фильмов"
        )

        return self.df

    # СОЗДАНИЕ ЧИСЛОВЫХ ПРИЗНАКОВ

    def create_features(self):

        if self.df is None:

            raise ValueError(
                "Сначала загрузите и очистите данные."
            )

        df = self.df.copy()

        # Год

        year_min = df[
            "year"
        ].min()

        year_max = df[
            "year"
        ].max()

        if year_max > year_min:

            df["year_norm"] = (

                (
                    df["year"]
                    - year_min
                )

                /

                (
                    year_max
                    - year_min
                )

            )

        else:

            df["year_norm"] = 0.0

        # Рейтинг

        df["rating_norm"] = (

            df["rating"]

            / 5.0

        )

        # Количество оценок

        df["num_ratings_log"] = np.log1p(

            df["num_ratings"]

        )

        max_ratings = (

            df[
                "num_ratings_log"
            ].max()

        )

        if max_ratings > 0:

            df["num_ratings_norm"] = (

                df[
                    "num_ratings_log"
                ]

                /

                max_ratings

            )

        else:

            df[
                "num_ratings_norm"
            ] = 0.0

        # Длина названия

        df["title_length"] = (

            df["title"]

            .str.len()

        )

        max_title_length = (

            df[
                "title_length"
            ].max()

        )

        if max_title_length > 0:

            df["title_length_norm"] = (

                df[
                    "title_length"
                ]

                /

                max_title_length

            )

        else:

            df[
                "title_length_norm"
            ] = 0.0

        self.df = df

        self.feature_columns = [

            "year_norm",

            "rating_norm",

            "num_ratings_norm",

            "title_length_norm"

        ]

        return self.df

    # НОРМАЛИЗАЦИЯ

    def normalize_data(
        self
    ):

        if self.df is None:

            raise ValueError(
                "Сначала обработайте данные."
            )

        self.df[
            self.feature_columns
        ] = self.scaler.fit_transform(

            self.df[
                self.feature_columns
            ]

        )

        print(
            "✅ Данные нормализованы"
        )

        return self.df

    # СОХРАНЕНИЕ

    def save_processed_data(
        self,
        output_path
    ):

        os.makedirs(

            os.path.dirname(
                output_path
            ),

            exist_ok=True

        )

        data = {

            "data": self.df,

            "feature_columns":
                self.feature_columns,

            "scaler":
                self.scaler

        }

        with open(

            output_path,

            "wb"

        ) as f:

            pickle.dump(

                data,

                f

            )

        print(

            f"💾 Данные сохранены: "
            f"{output_path}"

        )

    # СТАТИСТИКА

    def get_stats(
        self
    ):

        if self.df is None:

            return {}

        return {

            "total_movies":
                len(self.df),

            "avg_rating":
                float(

                    self.df[
                        "rating"
                    ].mean()

                ),

            "min_year":
                int(

                    self.df[
                        "year"
                    ].min()

                ),

            "max_year":
                int(

                    self.df[
                        "year"
                    ].max()

                ),

            "avg_num_ratings":
                float(

                    self.df[
                        "num_ratings"
                    ].mean()

                )

        }


    def process(
        self,
        output_path
    ):

        self.load_data()

        self.clean_data()

        self.create_features()

        self.normalize_data()

        self.save_processed_data(

            output_path

        )

        return self.df