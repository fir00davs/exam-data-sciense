from __future__ import annotations

import csv
import re
import time
from pathlib import Path

import pandas as pd
from deep_translator import GoogleTranslator


# НАСТРОЙКИ

INPUT_FILE = Path("data/movies.csv")
OUTPUT_FILE = Path("data/movies_ru.csv")

TRANSLATION_DELAY = 0.3


# ПРОВЕРКА: ЕСТЬ ЛИ АНГЛИЙСКИЕ БУКВЫ

def contains_latin(text: str) -> bool:

    if text is None:
        return False

    return bool(
        re.search(
            r"[A-Za-z]",
            str(text)
        )
    )


# ПРОВЕРКА: ЕСТЬ ЛИ РУССКИЕ БУКВЫ

def contains_cyrillic(text: str) -> bool:
    if text is None:
        return False

    return bool(
        re.search(
            r"[А-Яа-яЁё]",
            str(text)
        )
    )


# ПРОВЕРКА: ЧИСЛОВОЕ ЗНАЧЕНИЕ

def is_numeric_value(value) -> bool:

    if pd.isna(value):
        return True

    text = str(value).strip()

    if not text:
        return True


    text = text.replace(
        ",",
        ""
    )

    try:

        float(text)

        return True

    except ValueError:

        return False


# ПЕРЕВОД ОДНОЙ ЯЧЕЙКИ

def translate_text(
    value,
    translator: GoogleTranslator
):

    if pd.isna(value):

        return value

    text = str(value).strip()

    if not text:

        return text


    if is_numeric_value(text):

        return value


    if not contains_latin(text):

        return value


    try:

        translated = translator.translate(
            text
        )

        if translated:

            translated = str(
                translated
            ).strip()

            print(
                f"Было : {text}"
            )

            print(
                f"Стало: {translated}"
            )

            print()

            time.sleep(
                TRANSLATION_DELAY
            )

            return translated

        return value

    except Exception as exc:

        print(
            f"⚠️ Ошибка перевода: "
            f"{text}"
        )

        print(
            f"Причина: {exc}"
        )

        print(
            "Оставляю исходное значение."
        )

        print()

        return value


# ОПРЕДЕЛЕНИЕ ТЕКСТОВЫХ СТОЛБЦОВ

def detect_text_columns(
    df: pd.DataFrame
):

    text_columns = []

    for column in df.columns:


        if df[column].isna().all():

            continue


        if (

            pd.api.types.is_object_dtype(
                df[column]
            )

            or

            pd.api.types.is_string_dtype(
                df[column]
            )

        ):


            has_latin = (

                df[column]

                .dropna()

                .astype(str)

                .apply(
                    contains_latin
                )

                .any()

            )

            if has_latin:

                text_columns.append(
                    column
                )

    return text_columns


# ОСНОВНАЯ ФУНКЦИЯ

def main():

    print(
        "=" * 70
    )

    print(
        "🎬 ПЕРЕВОД ДАННЫХ ФИЛЬМОВ НА РУССКИЙ ЯЗЫК"
    )

    print(
        "=" * 70
    )

    # ПРОВЕРКА ФАЙЛА

    if not INPUT_FILE.exists():

        raise FileNotFoundError(

            f"❌ Файл не найден: "
            f"{INPUT_FILE}"

        )

    # ЗАГРУЗКА CSV

    print()

    print(
        f"📂 Загружаю файл: "
        f"{INPUT_FILE}"
    )

    df = pd.read_csv(

        INPUT_FILE,

        encoding="utf-8-sig",

        sep=",",

        quotechar='"',

        engine="python",

        on_bad_lines="warn"

    )

    print()

    print(
        "✅ Файл успешно загружен!"
    )

    print(
        f"📊 Количество строк: "
        f"{len(df)}"
    )

    print(
        f"📊 Количество столбцов: "
        f"{len(df.columns)}"
    )

    print()

    print(
        "📋 Столбцы:"
    )

    for column in df.columns:

        print(
            f"  • {column}"
        )

    # ОПРЕДЕЛЕНИЕ ТЕКСТОВЫХ СТОЛБЦОВ

    text_columns = detect_text_columns(
        df
    )

    print()

    print(
        "🔤 Текстовые столбцы для перевода:"
    )

    if text_columns:

        for column in text_columns:

            print(
                f"  • {column}"
            )

    else:

        print(
            "  ⚠️ Английский текст не найден."
        )

    # СОЗДАНИЕ ПЕРЕВОДЧИКА

    translator = GoogleTranslator(

        source="auto",

        target="ru"

    )

    # ПЕРЕВОД ВСЕХ ТЕКСТОВЫХ СТОЛБЦОВ

    total_translated = 0

    for column in text_columns:

        print()

        print(
            "=" * 70
        )

        print(
            f"🔄 Перевожу столбец: "
            f"{column}"
        )

        print(
            "=" * 70
        )

        translated_count = 0

        new_values = []

        for value in df[column]:

            original_value = value

            translated_value = translate_text(

                value,

                translator

            )

            new_values.append(
                translated_value
            )


            if (

                not pd.isna(
                    original_value
                )

                and

                str(
                    original_value
                ).strip()

                !=

                str(
                    translated_value
                ).strip()

            ):

                translated_count += 1

        df[column] = new_values

        total_translated += (
            translated_count
        )

        print()

        print(
            f"✅ Столбец {column} обработан."
        )

        print(
            f"   Переведено значений: "
            f"{translated_count}"
        )

    # СОЗДАНИЕ ПАПКИ

    OUTPUT_FILE.parent.mkdir(

        parents=True,

        exist_ok=True

    )

    # СОХРАНЕНИЕ

    print()

    print(
        "=" * 70
    )

    print(
        "💾 СОХРАНЕНИЕ РЕЗУЛЬТАТА"
    )

    print(
        "=" * 70
    )

    df.to_csv(

        OUTPUT_FILE,

        index=False,

        encoding="utf-8-sig",

        quoting=csv.QUOTE_MINIMAL

    )

    # РЕЗУЛЬТАТ

    print()

    print(
        "=" * 70
    )

    print(
        "🎉 ГОТОВО!"
    )

    print(
        "=" * 70
    )

    print()

    print(
        f"📂 Исходный файл: "
        f"{INPUT_FILE}"
    )

    print(
        f"📂 Новый файл: "
        f"{OUTPUT_FILE}"
    )

    print(
        f"🎬 Всего строк: "
        f"{len(df)}"
    )

    print(
        f"🔤 Обработано текстовых столбцов: "
        f"{len(text_columns)}"
    )

    print(
        f"🌐 Всего переведено значений: "
        f"{total_translated}"
    )

    print()

    print(
        "✅ Числовые данные сохранены без изменений."
    )

    print(
        "✅ Текстовые данные с английскими буквами переведены на русский."
    )

    print(
        "✅ Результат сохранён в data/movies_ru.csv"
    )


# ЗАПУСК

if __name__ == "__main__":

    main()
