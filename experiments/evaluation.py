"""Предсказания и отчёт по сохранённым весам ДермаСкрина."""

import csv
import hashlib
import os
import tempfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np


RELEASE = "https://github.com/dermascreen-app/dermascreen-app.github.io/releases/download/model-evaluation-v1"
PHONE_CLASSES = ("MEL", "BCC", "SCC", "ACK", "NEV", "SEK")
RISK_CLASSES = ("Ниже порога", "Высокий риск")
MODES = {
    "dermoscopy": {
        "dataset": "HAM10000",
        "count": 2005,
        "current": "dermoscopy-mel4.keras",
        "previous": "dermoscopy-base.keras",
        "risk_threshold": 0.6230511665344238,
        "previous_threshold": 0.5216524600982666,
    },
    "phone": {
        "dataset": "PAD-UFES-20, фолд 0",
        "count": 451,
        "current": "phone-multiclass.keras",
        "previous": "phone-mel-base.keras",
        "risk_threshold": 0.5725840330123901,
        "carcinoma_threshold": 0.7002955973148346,
        "previous_threshold": 0.5275178551673889,
    },
}
SHA256 = {
    "dermoscopy-mel4.keras": "ba616bdf4b19ca4c90c91b2420abf54909f485e3f8ba637d4d4adc8b82eeafdb",
    "dermoscopy-base.keras": "a759eea6435c480a2466b6cb88bb4a03e84620ce95f54af72b34621e38c5108e",
    "phone-multiclass.keras": "76f035acad325225a8fc9b6f09272dc038f69f22384d8636ddd19154ab324ca5",
    "phone-mel-base.keras": "252d7f43968d0b9e9fedd9a397c5b44abe390a2f302cb21a52c849877b25ab25",
    "evaluation-data.zip": "565868e14ee80ba16e4d227f7ed7f9198abeb0c1d166325c48b046ee887e9517",
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def asset(name):
    """Использует локальный комплект, если он задан, или загружает файл релиза."""
    offline = os.environ.get("DERMASCREEN_EVALUATION_ASSETS")
    folder = Path(offline) if offline else Path(tempfile.gettempdir()) / "dermascreen-evaluation-cache-v1"
    path = folder / name
    expected = SHA256[name]
    if path.is_file() and sha256(path) == expected:
        return path
    if offline:
        raise ValueError(f"Проверьте наличие и SHA-256 файла {path}")
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temporary:
        download = Path(temporary) / name
        request = Request(f"{RELEASE}/{name}", headers={"User-Agent": "DermaScreen-Evaluation"})
        with urlopen(request, timeout=90) as response, download.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        if sha256(download) != expected:
            raise ValueError(f"Не совпала контрольная сумма {name}")
        download.replace(path)
    return path


def read_table(bundle, name):
    return list(csv.DictReader(bundle.read(name).decode("utf-8").splitlines()))


def load_rows(mode):
    with ZipFile(asset("evaluation-data.zip")) as bundle:
        rows = read_table(bundle, f"{mode}.csv")
    if len(rows) != MODES[mode]["count"] or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Число уникальных тестовых снимков изменилось.")
    return rows


def photo_name(mode, image_id):
    return f"{image_id}.jpg" if mode == "dermoscopy" else image_id


def decision(mode, score, cancer_score=None):
    config = MODES[mode]
    melanoma_warning = score >= config["risk_threshold"]
    return melanoma_warning if cancer_score is None else (
        melanoma_warning | (cancer_score >= config["carcinoma_threshold"])
    )


def to_input(mode, photo):
    import tensorflow as tf

    decode = tf.image.decode_jpeg if mode == "dermoscopy" else tf.image.decode_png
    return tf.image.resize(decode(photo, channels=3), (224, 224), method="bilinear")


def load_model(mode, name):
    import tensorflow as tf

    return tf.keras.models.load_model(asset(MODES[mode][name]), compile=False)


def run_demo(mode):
    """Загружает сохранённую модель и предсказывает один размеченный тестовый снимок."""
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from io import BytesIO

    with ZipFile(asset("evaluation-data.zip")) as bundle:
        sample = next(row for row in read_table(bundle, "examples.csv")
                      if row["mode"] == mode and row["kind"] == "demo")
        photo = bundle.read(f"examples/{photo_name(mode, sample['image_id'])}")
    model = load_model(mode, "current")
    scores = model(tf.expand_dims(to_input(mode, photo), 0), training=False).numpy()[0]
    image_id = sample["image_id"]
    print(f"Тестовый снимок: {image_id} ({MODES[mode]['dataset']})")
    print(f"Метка датасета: {sample['diagnosis']}")
    if mode == "dermoscopy":
        score = float(scores[0])
        print(f"Предсказанный класс: {RISK_CLASSES[decision(mode, score)]}")
        print(f"Балл: {score:.4f}, порог: {MODES[mode]['risk_threshold']:.4f}")
    else:
        label = PHONE_CLASSES[int(scores.argmax())]
        print(f"Предсказанный класс: {label}")
        print(f"Балл класса {label}: {scores.max():.4f}")
        print(f"Предупреждение на сайте: {'да' if decision(mode, scores[0], scores[1] + scores[2]) else 'нет'}")

    plt.figure(figsize=(4, 4))
    plt.imshow(plt.imread(BytesIO(photo), format="jpeg" if mode == "dermoscopy" else "png"))
    plt.axis("off")
    plt.show()
    return scores


def predictions(mode, rows):
    """Отделяет класс с максимальным баллом от правила предупреждения сайта."""
    old_scores = np.array([float(row["old_score"]) for row in rows])
    old_signal = old_scores >= MODES[mode]["previous_threshold"]
    if mode == "dermoscopy":
        truth = np.array([int(row["label"]) for row in rows])
        current = decision(mode, np.array([float(row["current_score"]) for row in rows]))
        return truth, current, current, old_signal, RISK_CLASSES

    scores = np.array([[float(row[key]) for key in PHONE_CLASSES] for row in rows])
    truth = np.array([PHONE_CLASSES.index(row["diagnosis"]) for row in rows])
    classes = scores.argmax(axis=1)
    current = decision(mode, scores[:, 0], scores[:, 1] + scores[:, 2])
    return truth, classes, current, old_signal, PHONE_CLASSES


def confusion(truth, predictions, count):
    counts = np.zeros((count, count), dtype=int)
    np.add.at(counts, (truth.astype(int), predictions.astype(int)), 1)
    return counts


def draw_matrix(ax, matrix, labels, title, truth_labels=None):
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_yticks(range(len(labels)), truth_labels or labels)
    ax.set(xlabel="Предсказание", ylabel="Метка датасета", title=title)
    for (row, col), value in np.ndenumerate(matrix):
        color = "white" if value > matrix.max() / 2 else "#142c4c"
        ax.text(col, row, str(value), ha="center", va="center", color=color)


def summarize(mode, rows, current, previous):
    diagnoses = np.array([row["diagnosis"].upper() for row in rows])
    melanoma = diagnoses == "MEL"
    if mode == "dermoscopy":
        negative = np.array([row["label"] == "0" for row in rows])
        group = "отрицательной группы HAM10000"
    else:
        negative = np.isin(diagnoses, ["NEV", "SEK"])
        group = "снимков NEV/SEK"

    for name, signal in (("Предыдущая версия", previous), ("Версия сайта", current)):
        print(f"{name}: пропущено меланом {sum(melanoma & ~signal)} из {sum(melanoma)}. "
              f"Ложных предупреждений {sum(negative & signal)} из {sum(negative)} {group}.")


def run_report(mode, output=None):
    """Строит матрицы по сохранённым предсказаниям на всём отложенном тесте."""
    import matplotlib.pyplot as plt

    rows = load_rows(mode)
    truth, classes, current, previous, labels = predictions(mode, rows)
    matrix = confusion(truth, classes, len(labels))
    if mode == "dermoscopy":
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
        truth_labels = ("Отрицательная группа", "Положительная группа")
        draw_matrix(axes[0], confusion(truth, previous, 2), labels, "Предыдущая модель", truth_labels)
        draw_matrix(axes[1], matrix, labels, "MEL 4", truth_labels)
    else:
        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        draw_matrix(ax, matrix, labels, "Телефонная модель, шесть классов")
        print("В матрице предсказанный класс — класс с максимальным баллом.")
        print("Предыдущая версия даёт один балл MEL. Ниже сравниваются предупреждения обеих версий.")
    sample_count = f"{len(rows):,}".replace(",", " ")
    fig.suptitle(f"{MODES[mode]['dataset']} · {sample_count} тестовых снимков")
    summarize(mode, rows, current, previous)
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
    return matrix


def show_errors(mode):
    """Показывает две ошибки по размеченным снимкам из тех же тестовых строк."""
    from io import BytesIO
    import matplotlib.pyplot as plt

    rows = {row["image_id"]: row for row in load_rows(mode)}
    with ZipFile(asset("evaluation-data.zip")) as bundle:
        cases = [row for row in read_table(bundle, "examples.csv")
                 if row["mode"] == mode and row["kind"] != "demo"]
        fig, axes = plt.subplots(1, len(cases), squeeze=False, figsize=(9, 5), layout="constrained")
        for axis, case in zip(axes[0], cases):
            image_id = case["image_id"]
            row = rows[image_id]
            photo = bundle.read(f"examples/{photo_name(mode, image_id)}")
            axis.imshow(plt.imread(BytesIO(photo), format="jpeg" if mode == "dermoscopy" else "png"))
            axis.set_title(f"{image_id}\nМетка: {row['diagnosis']}")
            axis.axis("off")
            print(f"{image_id}: {case['comment']}")
    plt.show()


def replay(mode, image_directory):
    """Повторяет инференс по обоим чекпойнтам на всех локальных тестовых снимках."""
    import tensorflow as tf

    folder = Path(image_directory)
    rows = load_rows(mode)
    paths = [folder / photo_name(mode, row["image_id"]) for row in rows]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Отсутствуют {len(missing)} снимков. Первый: {missing[0]}")
    current_model = load_model(mode, "current")
    previous_model = load_model(mode, "previous")
    previous_batches, current_batches = [], []

    for start in range(0, len(paths), 32):
        batch = tf.stack([to_input(mode, path.read_bytes()) for path in paths[start:start + 32]])
        previous_batches.append(previous_model(batch, training=False).numpy())
        current_batches.append(current_model(batch, training=False).numpy())

    old, current = np.concatenate(previous_batches), np.concatenate(current_batches)
    expected_old = np.array([float(row["old_score"]) for row in rows])
    expected_current = np.array([[float(row[key]) for key in PHONE_CLASSES] for row in rows]
                                if mode == "phone"
                                else [[float(row["current_score"])] for row in rows])
    print(f"Обработано {len(current)} снимков двумя моделями.")
    print(f"Максимальное расхождение баллов с сохранённой проверкой: "
          f"{max(np.max(np.abs(old[:, 0] - expected_old)), np.max(np.abs(current - expected_current))):.3g}")
    return old, current


def notebook_cells(mode):
    """Первый блок обоих ноутбуков использует тот же код, что лежит в релизе."""
    title = "Дерматоскопия · MEL 4" if mode == "dermoscopy" else "Обычное фото · MobileNetV2"
    digest = sha256(Path(__file__))
    remote = RELEASE + "/evaluation.py"

    def markdown(text):
        return {"cell_type": "markdown", "metadata": {"tags": ["saved-model"]}, "source": text}

    def code(text):
        return {
            "cell_type": "code", "metadata": {"tags": ["saved-model"]}, "source": text,
            "execution_count": None, "outputs": [],
        }

    return [
        markdown(
            f"# {title}\n\n"
            "Для проверки после перезапуска среды запустите первую ячейку кода. "
            "Она загрузит сохранённые веса и выведет класс одного размеченного снимка. "
            "Следующая ячейка покажет результаты на всём отложенном тесте и два примера ошибок. "
            "Исходный эксперимент находится ниже."
        ),
        code(
            "import hashlib\nimport os\nimport runpy\nimport tempfile\n"
            "from pathlib import Path\nfrom urllib.request import urlopen\n\n"
            f"MODE = {mode!r}\n"
            f"HELPER_URL = {remote!r}\n"
            f"HELPER_SHA256 = {digest!r}\n"
            "cache = Path(tempfile.gettempdir()) / 'dermascreen-evaluation-cache-v1'\n"
            "cache.mkdir(exist_ok=True)\n"
            "local_helper = os.environ.get('DERMASCREEN_EVALUATION_HELPER')\n"
            "helper = Path(local_helper) if local_helper else cache / 'evaluation.py'\n"
            "if not local_helper and (not helper.is_file() or\n"
            "                         hashlib.sha256(helper.read_bytes()).hexdigest() != HELPER_SHA256):\n"
            "    with urlopen(HELPER_URL, timeout=60) as response:\n"
            "        payload = response.read()\n"
            "    if hashlib.sha256(payload).hexdigest() != HELPER_SHA256:\n"
            "        raise ValueError('Не совпала контрольная сумма кода проверки')\n"
            "    helper.write_bytes(payload)\n"
            "if hashlib.sha256(helper.read_bytes()).hexdigest() != HELPER_SHA256:\n"
            "    raise ValueError('Не совпала контрольная сумма кода проверки')\n"
            "evaluation = runpy.run_path(str(helper))\n"
            "_ = evaluation['run_demo'](MODE)\n"
        ),
        markdown(
            "## Результаты на всей тестовой выборке\n\n"
            "Матрица строится по сохранённым баллам повторного инференса. "
            "Строки — метки датасета, столбцы — предсказания. "
            "Пороги взяты из валидации соответствующего прогона."
        ),
        code("matrix = evaluation['run_report'](MODE)\nevaluation['show_errors'](MODE)\n"),
        markdown(
            "## Повторить инференс на всей выборке\n\n"
            "Подготовьте исходные JPEG HAM10000 или PNG PAD-UFES-20 по инструкции "
            "[о проверке моделей](https://github.com/dermascreen-app/dermascreen-app.github.io/blob/main/docs/09_Проверка_моделей.md). Впишите путь к папке снимков. "
            "Этот шаг загружает обе сохранённые версии и выполняет только инференс."
        ),
        code(
            "IMAGE_DIR = None  # Например: '/content/test_images'\n"
            "if IMAGE_DIR is None:\n"
            "    print('Укажите папку с оригинальными тестовыми снимками для повторного прогона.')\n"
            "else:\n"
            "    previous_scores, current_scores = evaluation['replay'](MODE, IMAGE_DIR)\n"
        ),
        markdown("## Исходный эксперимент\n\nНиже сохранены ячейки подготовки данных, обучения и исходной оценки."),
    ]
