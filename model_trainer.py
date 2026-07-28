from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


class MovieRecommendationModel:

    """
    ML-модель рекомендательной системы фильмов.

    Использует:
    - числовые признаки;
    - нормализацию;
    - cosine similarity;
    - Train/Test оценку;
    - Precision@K;
    - Recall@K;
    - Hit Rate@K;
    - NDCG@K.
    """

    def __init__(self):

        self.movies_data = None

        self.feature_columns = None

        self.feature_matrix = None

        self.similarity_matrix = None

        self.is_trained = False

 
    # ЗАГРУЗКА ПРЕДОБРАБОТАННЫХ ДАННЫХ
 

    def load_preprocessed_data(
        self,
        file_path
    ):

        if not os.path.exists(
            file_path
        ):

            raise FileNotFoundError(

                f"Файл не найден: "
                f"{file_path}"

            )

        with open(

            file_path,

            "rb"

        ) as f:

            data = pickle.load(
                f
            )

        if isinstance(
            data,
            dict
        ):

            self.movies_data = (

                data.get(
                    "data"
                )

            )

            self.feature_columns = (

                data.get(
                    "feature_columns"
                )

            )

        else:

            self.movies_data = data

        if self.movies_data is None:

            raise ValueError(

                "Не удалось загрузить "
                "таблицу фильмов."

            )

        if not self.feature_columns:

            self.feature_columns = [

                "year_norm",

                "rating_norm",

                "num_ratings_norm",

                "title_length_norm"

            ]

        print(

            f"✅ Загружено "
            f"{len(self.movies_data)} фильмов"

        )

 
    # ПРОВЕРКА
 

    def _require_loaded(self):

        if self.movies_data is None:

            raise ValueError(

                "Сначала загрузите "
                "предварительно обработанные данные."

            )

 
    # ОБУЧЕНИЕ
 

    def train(
        self,
        train_indices=None
    ):

        self._require_loaded()

        if train_indices is None:

            train_indices = np.arange(

                len(
                    self.movies_data
                )

            )

        train_data = (

            self.movies_data

            .iloc[
                train_indices
            ]

        )

        self.feature_matrix = (

            train_data[
                self.feature_columns
            ]

            .values

        )

        self.similarity_matrix = (

            cosine_similarity(

                self.feature_matrix

            )

        )

        self.train_indices = (

            np.array(
                train_indices
            )

        )

        self.is_trained = True

        print(

            "🧠 ML модель обучена"

        )

        print(

            f"📊 Train samples: "
            f"{len(train_indices)}"

        )

 
    # ПОИСК ФИЛЬМА
 

    def search_movie_by_title(
        self,
        title
    ):

        self._require_loaded()

        title = title.lower().strip()

        titles = (

            self.movies_data[
                "title"
            ]

            .fillna("")

            .astype(str)

        )

        # Полное совпадение

        exact = self.movies_data[

            titles.str.lower()
            == title

        ]

        if len(exact) > 0:

            return exact.iloc[
                0
            ].to_dict()

        # Частичное совпадение

        partial = self.movies_data[

            titles.str.lower()
            .str.contains(

                title,

                regex=False

            )

        ]

        if len(partial) > 0:

            return partial.iloc[
                0
            ].to_dict()

        return None

 
    # РЕКОМЕНДАЦИИ
 

    def recommend_by_movie(
        self,
        movie_id,
        top_n=5
    ):

        self._require_loaded()

        if not self.is_trained:

            self.train()

        matches = (

            self.movies_data.index[

                self.movies_data[
                    "movie_id"
                ]

                == movie_id

            ]

            .tolist()

        )

        if not matches:

            return []

        movie_index = matches[0]


        if len(
            self.train_indices
        ) == len(
            self.movies_data
        ):

            position = movie_index

        else:

            positions = np.where(

                self.train_indices
                == movie_index

            )[0]

            if len(
                positions
            ) == 0:

                return []

            position = positions[0]

        scores = (

            self.similarity_matrix[
                position
            ]

        )

        order = np.argsort(

            scores

        )[::-1]

        results = []

        for index in order:

            original_index = (

                self.train_indices[
                    index
                ]

            )

            if original_index == movie_index:

                continue

            movie = (

                self.movies_data

                .iloc[
                    original_index
                ]

                .to_dict()

            )

            movie[
                "similarity_score"
            ] = float(

                scores[
                    index
                ]

            )

            results.append(
                movie
            )

            if len(
                results
            ) >= top_n:

                break

        return results

 
    # НАБОР ЖАНРОВ
 

    @staticmethod
    def _genre_set(
        genres
    ):

        if pd.isna(
            genres
        ):

            return set()

        return {

            g.strip().lower()

            for g in str(
                genres
            ).split("|")

            if g.strip()

        }

 
    # ОЦЕНКА ML МОДЕЛИ
 

    def evaluate_model(
        self,
        test_indices,
        top_k=5
    ):

        self._require_loaded()

        if not self.is_trained:

            raise ValueError(

                "Сначала обучите модель."

            )

        precisions = []

        recalls = []

        hits = []

        ndcgs = []

        evaluated = 0

        for test_idx in test_indices:


            test_movie = (

                self.movies_data

                .iloc[
                    test_idx
                ]

            )

            test_genres = (

                self._genre_set(

                    test_movie[
                        "genres"
                    ]

                )

            )

            if not test_genres:

                continue


            test_features = (

                test_movie[
                    self.feature_columns
                ]

                .values

                .reshape(
                    1,
                    -1
                )

            )

            similarities = (

                cosine_similarity(

                    test_features,

                    self.feature_matrix

                )[0]

            )

            order = np.argsort(

                similarities

            )[::-1]

            recommendations = []

            for position in order:

                train_idx = (

                    self.train_indices[
                        position
                    ]

                )

                train_movie = (

                    self.movies_data

                    .iloc[
                        train_idx
                    ]

                )

                if train_idx == test_idx:

                    continue

                recommendations.append(

                    train_movie

                )

                if len(
                    recommendations
                ) >= top_k:

                    break

            if not recommendations:

                continue

            relevant = 0

            relevance_list = []

            for movie in recommendations:

                movie_genres = (

                    self._genre_set(

                        movie[
                            "genres"
                        ]

                    )

                )

                is_relevant = (

                    len(

                        test_genres
                        & movie_genres

                    ) > 0

                )

                if is_relevant:

                    relevant += 1

                    relevance_list.append(
                        1
                    )

                else:

                    relevance_list.append(
                        0
                    )

            precision = (

                relevant
                / top_k

            )


            total_relevant = max(

                len(

                    self.movies_data[

                        self.movies_data[
                            "genres"
                        ]

                        .apply(

                            lambda x:

                            len(

                                self._genre_set(
                                    x
                                )

                                & test_genres

                            ) > 0

                        )

                    ]

                ) - 1,

                1

            )

            recall = (

                relevant
                / total_relevant

            )

            hit = (

                1

                if relevant > 0

                else 0

            )


            dcg = 0.0

            for rank, relevance in enumerate(

                relevance_list,

                start=1

            ):

                if relevance:

                    dcg += (

                        1
                        /

                        np.log2(
                            rank + 1
                        )

                    )

            ideal_count = min(

                relevant,

                top_k

            )

            idcg = sum(

                1

                /

                np.log2(
                    rank + 1
                )

                for rank in range(

                    1,

                    ideal_count + 1

                )

            )

            ndcg = (

                dcg / idcg

                if idcg > 0

                else 0

            )

            precisions.append(
                precision
            )

            recalls.append(
                recall
            )

            hits.append(
                hit
            )

            ndcgs.append(
                ndcg
            )

            evaluated += 1

        if evaluated == 0:

            return {

                "precision@5": 0.0,

                "recall@5": 0.0,

                "hit_rate@5": 0.0,

                "ndcg@5": 0.0,

                "evaluated_samples": 0

            }

        return {

            "precision@5":

                float(
                    np.mean(
                        precisions
                    )
                ),

            "recall@5":

                float(
                    np.mean(
                        recalls
                    )
                ),

            "hit_rate@5":

                float(
                    np.mean(
                        hits
                    )
                ),

            "ndcg@5":

                float(
                    np.mean(
                        ndcgs
                    )
                ),

            "evaluated_samples":

                evaluated

        }

 
    # ИНФОРМАЦИЯ О ФИЛЬМЕ
 

    def get_movie_info(
        self,
        movie_id
    ):

        self._require_loaded()

        result = (

            self.movies_data[

                self.movies_data[
                    "movie_id"
                ]

                == movie_id

            ]

        )

        if len(
            result
        ) == 0:

            return None

        return result.iloc[
            0
        ].to_dict()

 
    # СОХРАНЕНИЕ МОДЕЛИ
 

    def save_model(
        self,
        file_path
    ):

        os.makedirs(

            os.path.dirname(
                file_path
            ),

            exist_ok=True

        )

        with open(

            file_path,

            "wb"

        ) as f:

            pickle.dump(

                self,

                f

            )

        print(

            f"💾 ML модель сохранена: "
            f"{file_path}"

        )

 
    # ЗАГРУЗКА МОДЕЛИ
 

    @staticmethod
    def load_model(
        file_path
    ):

        if not os.path.exists(
            file_path
        ):

            raise FileNotFoundError(

                f"Файл модели не найден: "
                f"{file_path}"

            )

        with open(

            file_path,

            "rb"

        ) as f:

            model = pickle.load(
                f
            )

        return model