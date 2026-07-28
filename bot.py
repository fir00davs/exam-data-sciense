from __future__ import annotations

import asyncio
import os

from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReplyKeyboardMarkup,
)
from dotenv import load_dotenv

from model_trainer import MovieRecommendationModel


# НАСТРОЙКИ

load_dotenv()

TOKEN = os.getenv("BOT_TOKEN")

MODEL_PATH = "models/recommendation_model.pkl"
PREPROCESSED_PATH = "data/preprocessed_data.pkl"


if not TOKEN:
    raise RuntimeError(
        "BOT_TOKEN не найден в .env файле."
    )


# ЗАГРУЗКА МОДЕЛИ

try:
    print(
        f"📂 Загружаю модель из {MODEL_PATH}..."
    )

    MODEL = MovieRecommendationModel.load_model(
        MODEL_PATH
    )

    print(
        "✅ Модель загружена"
    )

except Exception as e:

    print(
        f"❌ Ошибка загрузки модели: {e}"
    )

    raise SystemExit(1)


# ЗАГРУЗКА ПРЕДОБРАБОТАННЫХ ДАННЫХ

try:

    print(
        f"📂 Загружаю предварительно обработанные данные "
        f"из {PREPROCESSED_PATH}..."
    )

    if hasattr(
        MODEL,
        "load_preprocessed_data"
    ):

        MODEL.load_preprocessed_data(
            PREPROCESSED_PATH
        )

    elif hasattr(
        MODEL,
        "load_data"
    ):

        MODEL.load_data(
            PREPROCESSED_PATH
        )

    else:

        import pickle

        with open(
            PREPROCESSED_PATH,
            "rb"
        ) as f:

            loaded_data = pickle.load(f)

        if hasattr(
            loaded_data,
            "columns"
        ):

            MODEL.movies_data = loaded_data

        elif isinstance(
            loaded_data,
            dict
        ):

            if "movies_data" in loaded_data:

                MODEL.movies_data = (
                    loaded_data["movies_data"]
                )

            elif "df" in loaded_data:

                MODEL.movies_data = (
                    loaded_data["df"]
                )

            elif "data" in loaded_data:

                MODEL.movies_data = (
                    loaded_data["data"]
                )


    print(
        "✅ Предварительно обработанные данные загружены"
    )

except FileNotFoundError:

    print(
        f"❌ Файл не найден: {PREPROCESSED_PATH}"
    )

    print(
        "Сначала запусти:"
    )

    print(
        "python train.py"
    )

    raise SystemExit(1)

except Exception as e:

    print(
        f"❌ Ошибка загрузки предварительно обработанных данных: {e}"
    )

    raise SystemExit(1)


# ПРОВЕРКА ДАННЫХ

if not hasattr(
    MODEL,
    "movies_data"
) or MODEL.movies_data is None:

    print(
        "❌ Ошибка: movies_data не загружены."
    )

    print(
        "Проверь файл model_trainer.py"
    )

    raise SystemExit(1)


print(
    f"✅ Загружено фильмов: "
    f"{len(MODEL.movies_data)}"
)

print(
    "✅ ML модель готова к использованию"
)


# TELEGRAM

storage = MemoryStorage()

bot = Bot(
    token=TOKEN
)

dp = Dispatcher(
    storage=storage
)


# СОСТОЯНИЯ

class MovieStates(
    StatesGroup
):

    waiting_for_movie_title = State()


# КЛАВИАТУРА

def get_main_keyboard():

    return ReplyKeyboardMarkup(

        keyboard=[

            [

                KeyboardButton(
                    text="🎬 Новый поиск"
                ),

                KeyboardButton(
                    text="📊 Статистика"
                ),

            ],

            [

                KeyboardButton(
                    text="❌ Выход"
                ),

                KeyboardButton(
                    text="❓ Помощь"
                ),

            ],

        ],

        resize_keyboard=True,

    )


# СТАТИСТИКА

def get_stats_text():

    movies = MODEL.movies_data

    total_movies = len(
        movies
    )

    if "genres" in movies.columns:

        genre_column = "genres"

    elif "genre" in movies.columns:

        genre_column = "genre"

    else:

        genre_column = None


    if genre_column:

        genres = sorted(

            {

                genre.strip()

                for row in movies[
                    genre_column
                ].fillna("").astype(str)

                for genre in row.split("|")

                if genre.strip()

            }

        )

    else:

        genres = []


    if "rating" in movies.columns:

        avg_rating = movies[
            "rating"
        ].mean()

    else:

        avg_rating = 0


    if "year" in movies.columns:

        min_year = int(
            movies["year"].min()
        )

        max_year = int(
            movies["year"].max()
        )

    else:

        min_year = 0

        max_year = 0


    if "num_ratings" in movies.columns:

        avg_num_ratings = movies[
            "num_ratings"
        ].mean()

    else:

        avg_num_ratings = 0


    genres_list = "\n".join(

        [

            f"  • {genre}"

            for genre in genres[:25]

        ]

    )


    return (
        f"📊 <b>СТАТИСТИКА БАЗЫ ФИЛЬМОВ</b>\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"📹 <b>Всего фильмов:</b> {total_movies}\n"
        f"🎭 <b>Жанров:</b> {len(genres)}\n"
        f"⭐ <b>Средний рейтинг:</b> {avg_rating:.2f}/5.0\n"
        f"📅 <b>Годы:</b> {min_year} - {max_year}\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"<b>Доступные жанры:</b>\n{genres_list}\n"


    )


# START

def start_text():

    return (

        "👋 <b>Добро пожаловать!</b>\n\n"

        "🎬 <b>Movie Recommendation Bot</b>\n"

        "<i>Находит похожие фильмы по реальным данным MovieLens</i>\n\n"

        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

        "✨ <b>Как это работает:</b>\n"

        "1️⃣ Введи название любимого фильма\n"

        "2️⃣ Бот найдёт его в базе\n"

        "3️⃣ Получишь список похожих фильмов\n"

        "4️⃣ Кликни для подробной информации\n\n"

        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

        "📝 <b>Напиши название фильма:</b>\n"

        "(например: Матрица, Титаник)"

    )


# /START

@dp.message(
    Command("start")
)
async def start_handler(
    message: types.Message,
    state: FSMContext
):

    await message.answer(

        start_text(),

        reply_markup=get_main_keyboard(),

        parse_mode="HTML"

    )

    await state.set_state(

        MovieStates.waiting_for_movie_title

    )


# /HELP

@dp.message(
    Command("help")
)
async def help_handler(
    message: types.Message
):

    await message.answer(

        "📚 <b>Справка по боту</b>\n\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "<b>🔧 Команды:</b>\n"
        "🎬 Новый поиск - Начать поиск фильмов\n"
        "📊 Статистика - Показать статистику\n"
        "❓ Помощь - Эта справка\n\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "<b>📖 Как пользоваться:</b>\n"
        "1️⃣ Нажми 🎬 Новый поиск\n"
        "2️⃣ Напиши название фильма\n"
        "3️⃣ Выбери похожий фильм\n"
        "4️⃣ Кликни для деталей\n\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "<b>🎬 Примеры:</b>\n"
        "✓ Матрица\n"
        "✓ Титаник\n"
        "💡 <i>Совет: Ищи по русским названиям</i>\n",

        parse_mode="HTML",

        reply_markup=get_main_keyboard()

    )


# /STATS

@dp.message(
    Command("stats")
)
async def stats_handler(
    message: types.Message
):

    await message.answer(

        get_stats_text(),

        parse_mode="HTML",

        reply_markup=get_main_keyboard()

    )


# НОВЫЙ ПОИСК

@dp.message(
    F.text == "🎬 Новый поиск"
)
async def new_search_btn(
    message: types.Message,
    state: FSMContext
):

    await state.set_state(

        MovieStates.waiting_for_movie_title

    )

    await message.answer(

        start_text(),

        reply_markup=get_main_keyboard(),

        parse_mode="HTML"

    )


# СТАТИСТИКА

@dp.message(
    F.text == "📊 Статистика"
)
async def stats_btn(
    message: types.Message,
    state: FSMContext
):

    await state.clear()

    await message.answer(

        get_stats_text(),

        parse_mode="HTML",

        reply_markup=get_main_keyboard()

    )


# ПОМОЩЬ

@dp.message(
    F.text == "❓ Помощь"
)
async def help_btn(
    message: types.Message,
    state: FSMContext
):

    await state.clear()

    await help_handler(
        message
    )


# ВЫХОД

@dp.message(
    F.text == "❌ Выход"
)
async def exit_btn(
    message: types.Message,
    state: FSMContext
):

    await state.clear()

    await message.answer(

        "👋 <b>До свидания!</b>\n\n"

        "Спасибо, что используешь "
        "Movie Recommendation Bot 🎬\n\n"

        "Нажми 🎬 Новый поиск, "
        "чтобы начать заново ▶️",

        parse_mode="HTML",

        reply_markup=get_main_keyboard()

    )


# ПОИСК ФИЛЬМА

@dp.message(
    StateFilter(
        MovieStates.waiting_for_movie_title
    )
)
async def movie_title_handler(
    message: types.Message,
    state: FSMContext
):

    if not message.text:

        await message.answer(

            "⚠️ Пожалуйста, "
            "введи название фильма.",

            parse_mode="HTML"

        )

        return


    if message.text in {

        "❌ Выход",

        "🎬 Новый поиск",

        "📊 Статистика",

        "❓ Помощь",

    }:

        return


    movie_title = message.text.strip()


    if not movie_title:

        await message.answer(

            "⚠️ Пожалуйста, "
            "введи название фильма.",

            parse_mode="HTML"

        )

        return


    try:

        found_movie = (
            MODEL.search_movie_by_title(
                movie_title
            )
        )

    except Exception as e:

        print(
            f"❌ Ошибка поиска: {e}"
        )

        await message.answer(

            "❌ Произошла ошибка "
            "при поиске фильма.\n\n"

            "Попробуйте ещё раз."

        )

        return


    if not found_movie:

        await message.answer(

            f"❌ <b>Фильм не найден</b>\n\n"

            f"📽️ '{movie_title}' нет в базе.\n"

            f"Попробуй другое название.",

            parse_mode="HTML",

            reply_markup=get_main_keyboard()

        )

        return


    try:

        recommendations = (

            MODEL.recommend_by_movie(

                found_movie[
                    "movie_id"
                ],

                top_n=5

            )

        )

    except Exception as e:

        print(
            f"❌ Ошибка рекомендации: {e}"
        )

        await message.answer(

            "❌ Не удалось получить "
            "рекомендации."

        )

        return


    genre = found_movie.get(

        "genre",

        found_movie.get(

            "genres",

            "Не указан"

        )

    )


    response = (
        f"✅ <b>НАЙДЕН ФИЛЬМ:</b>\n\n"

        f"🎬 <b>{found_movie['title']}</b> "
        f"({found_movie['year']})\n"

        f"🎭 Жанр: {genre}\n"

        f"⭐ Рейтинг: "
        f"{found_movie['rating']:.2f}/5.0\n"
        f"👤 Режиссёр: {found_movie.get('director', 'Неизвестно')}\n\n"

        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"

        f"<b>🎯 ПОХОЖИЕ ФИЛЬМЫ:</b>\n\n"

    )


    if not recommendations:

        response += (
            "Похожих фильмов не найдено."
        )

        await message.answer(

            response,

            parse_mode="HTML",

            reply_markup=get_main_keyboard()

        )

        return


    for i, rec in enumerate(

        recommendations,

        1

    ):

        response += (

            f"{i}️⃣ "

            f"{rec['title']} "

            f"({rec['year']}) "

            f"⭐ {rec['rating']:.2f}\n"

        )


    keyboard = InlineKeyboardMarkup(

        inline_keyboard=[

            [

                InlineKeyboardButton(

                    text=(

                        f"ℹ️ {i}. "

                        f"{rec['title'][:24]}"

                    ),

                    callback_data=(

                        f"movie_"

                        f"{rec['movie_id']}"

                    )

                )

            ]

            for i, rec in enumerate(

                recommendations,

                1

            )

        ]

    )


    await message.answer(

        response,

        parse_mode="HTML",

        reply_markup=keyboard

    )


    await message.answer(

        "🔍 Введи название другого фильма "
        "или нажми кнопку меню.",

        parse_mode="HTML",

        reply_markup=get_main_keyboard()

    )


# ПОДРОБНАЯ ИНФОРМАЦИЯ

@dp.callback_query(
    F.data.startswith("movie_")
)
async def movie_info_handler(
    callback: types.CallbackQuery
):

    try:

        movie_id = int(

            callback.data.split(
                "_"
            )[1]

        )

    except Exception:

        await callback.answer(

            "Ошибка",

            show_alert=True

        )

        return


    try:

        movie_info = (
            MODEL.get_movie_info(
                movie_id
            )
        )

    except Exception as e:

        print(
            f"❌ Ошибка получения информации: {e}"
        )

        await callback.answer(

            "Ошибка загрузки информации",

            show_alert=True

        )

        return


    if not movie_info:

        await callback.answer(

            "Фильм не найден",

            show_alert=True

        )

        return


    genre = movie_info.get(

        "genre",

        movie_info.get(

            "genres",

            "Не указан"

        )

    )


    info_text = (
        f"🎥 <b>ПОДРОБНАЯ ИНФОРМАЦИЯ</b>\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"<b>{movie_info['title']}</b>\n\n"
        f"📅 <b>Год:</b> {movie_info['year']}\n"
        f"🎭 <b>Жанр:</b> {movie_info['genre']}\n"
        f"⭐ <b>Рейтинг:</b> {movie_info['rating']:.2f}/5.0\n"
        f"👤 <b>Режиссёр:</b> {movie_info['director']}\n"
        f"⏱️ <b>Длительность:</b> {movie_info['duration']} минут\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"💰 <b>Бюджет:</b> ${movie_info['budget']:,}\n"
        f"🎬 <b>Доход:</b> ${movie_info['revenue']:,}\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"🎭 <b>Актёры:</b>\n{movie_info['cast']}"

    )


    await callback.message.answer(

        info_text,

        parse_mode="HTML",

        reply_markup=get_main_keyboard()

    )


    await callback.answer(

        "✅ Информация загружена"

    )


# ЗАПУСК

async def main():

    print(
        "=========================================="
    )

    print(
        "🤖 Movie Recommendation Bot запущен!"
    )

    print(
        "📊 ML модель активна и готова к использованию"
    )

    print(
        "=========================================="
    )

    await dp.start_polling(
        bot
    )


if __name__ == "__main__":

    asyncio.run(
        main()
    )