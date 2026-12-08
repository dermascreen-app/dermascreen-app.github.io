# -*- coding: utf-8 -*-
"""
Генератор ноутбука Colab для эксперимента «MEL + BCC/SCC на обычных фото».

Создаёт DermaScreen_Phone_Carcinoma_Colab.ipynb:
  - две ветки (multiclass, dualhead) из phone_branches.py;
  - каталоги чекпойнтов по варианту/фолду/этапу, возобновление;
  - единый CSV с двумя баллами и идентификаторами;
  - подбор двух порогов вызовом select_two_thresholds;
  - короткая техническая проверка на одном фолде.

Запуск:  venv\\Scripts\\python.exe experiments/phone/build_carcinoma_notebook.py
"""

import base64
import gzip
import hashlib
import json
from pathlib import Path
from runpy import run_path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'data' / 'pad_ufes_20'
PHONE = ROOT / 'model' / 'experiments' / 'phone_melanoma'
BRANCHES = HERE / 'phone_branches.py'
NOTEBOOK = HERE / 'DermaScreen_Phone_Carcinoma_Colab.ipynb'


def build_baselines():
    """Сводная таблица баллов базовых моделей на тех же 2 271 снимке."""
    import pandas as pd
    m4 = pd.read_csv(PHONE / 'mel4_pad_ufes_reference' / 'predictions.csv')
    net = pd.read_csv(PHONE / 'phone_cv_v3_colab' / 'all_fold_predictions.csv')
    tbl = m4[['img_id', 'score']].rename(columns={'score': 'mel4_score'})
    tbl['mel4_flag'] = tbl['mel4_score'] >= 0.6230511665344238
    n = net[['img_id', 'score', 'pred']].rename(columns={'score': 'prev_net_score',
                                                          'pred': 'prev_net_flag'})
    tbl = tbl.merge(n, on='img_id', how='inner', validate='one_to_one')
    if len(tbl) != 2271:
        raise RuntimeError(f'Ожидалось 2271 строк базовых моделей, получено {len(tbl)}')
    tbl.to_csv(DATA / 'baselines.csv', index=False)
    return tbl


def build_notebook():
    baselines = build_baselines()
    cells = []

    def markdown(s):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': dedent(s).strip()})

    def code(s):
        s = dedent(s).strip() + '\n'
        compile(s, '<colab cell>', 'exec')
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': s,
                      'execution_count': None, 'outputs': []})

    markdown("""
        # ДермаСкрин — MEL и другие раки кожи на обычных фото (T4)

        Цель: реже пропускать меланому, чаще отмечать BCC и SCC, ложные сигналы на NEV/SEK
        под контролем. Сравнение на тех же 2 271 снимках PAD-UFES-20 и прежних 5 фолдах.

        Две ветки одной MobileNetV2 (RGB 224×224, ImageNet, два этапа):
        - **multiclass** — 6 классов (MEL, BCC, SCC, ACK, NEV, SEK); балл MEL = p(MEL),
          балл BCC+SCC = p(BCC)+p(SCC).
        - **dualhead** — два выхода: mel_score (MEL) и cancer_score (BCC/SCC).

        Чекпойнт (веса + оптимизатор) после каждой эпохи в каталоге варианта/фолда/этапа
        на Google Диске; повторный запуск продолжает с последней эпохи. Пороги подбирает
        функция `select_two_thresholds`.
    """)

    code("""
        import base64, gzip, hashlib, io, json, os, shutil, subprocess, tempfile, zipfile
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import tensorflow as tf
        from tensorflow import keras
        from sklearn.model_selection import train_test_split

        SEED = 42
        HEAD_EPOCHS, FINE_EPOCHS = 10, 5
        HEAD_LR, FINE_LR = 1e-3, 1e-5
        VARIANTS = ['multiclass', 'dualhead']
        FOLDS = [0, 1, 2, 3, 4]
        FP_LIMIT_FRAC = 27 / 477          # основная рабочая точка (файл 26): <= 5.66% ложных на NEV/SEK
        FP_LIMIT_FRAC_ALT = 0.10          # вторая рабочая точка (зафиксирована заранее) — компромисс
        MEL4_THRESHOLD = 0.6230511665344238

        from google.colab import drive
        drive.mount('/content/drive')
        ROOT = Path('/content/drive/MyDrive/dermascreen_phone/phone_carcinoma_v1')
        CKPT = ROOT / 'checkpoints'
        OUT = ROOT / 'run_output'
        for d in (CKPT, OUT):
            d.mkdir(parents=True, exist_ok=True)

        tf.keras.utils.set_random_seed(SEED)
        gpus = tf.config.list_physical_devices('GPU')
        print('TF', tf.__version__, '| Keras', keras.__version__, '| GPU:', len(gpus))
        if not gpus:
            raise RuntimeError('Выберите GPU (Tesla T4) и повторно запустите ячейки.')

        def atomic_save(model, path):
            path = Path(path)
            tmp = path.with_name('pending-' + path.name)
            model.save(tmp)
            tmp.replace(path)
    """)

    manifest_bytes = (DATA / 'manifest.csv').read_bytes()
    folds_bytes = (DATA / 'patient_folds.csv').read_bytes()
    base_bytes = (DATA / 'baselines.csv').read_bytes()
    embedded = {
        'manifest.csv': base64.b64encode(gzip.compress(manifest_bytes, mtime=0)).decode(),
        'patient_folds.csv': base64.b64encode(gzip.compress(folds_bytes, mtime=0)).decode(),
        'baselines.csv': base64.b64encode(gzip.compress(base_bytes, mtime=0)).decode(),
    }
    hashes = {
        'manifest.csv': hashlib.sha256(manifest_bytes).hexdigest(),
        'patient_folds.csv': hashlib.sha256(folds_bytes).hexdigest(),
        'baselines.csv': hashlib.sha256(base_bytes).hexdigest(),
    }

    code(
        'COMPRESSED = ' + repr(embedded) + '\n' +
        'EXPECTED_SHA = ' + repr(hashes) + '\n' +
        dedent("""
            def load_csv(name):
                raw = gzip.decompress(base64.b64decode(COMPRESSED[name]))
                if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA[name]:
                    raise ValueError('Контрольная сумма встроенных данных не совпала: ' + name)
                return pd.read_csv(io.BytesIO(raw))

            manifest = load_csv('manifest.csv')
            pf = load_csv('patient_folds.csv')
            base = load_csv('baselines.csv')
            manifest = manifest.merge(pf[['patient_id', 'group', 'fold']], on='patient_id',
                                      how='left', validate='many_to_one')
            manifest = manifest.merge(base, on='img_id', how='left', validate='one_to_one')

            if len(manifest) != 2271 or manifest['img_id'].duplicated().any():
                raise ValueError('Манифест не 2 271 уникальный снимок.')
            if manifest[['group', 'fold', 'mel4_score', 'prev_net_score']].isna().any().any():
                raise ValueError('Не хватает фолдов или баллов базовых моделей.')
            if manifest.groupby('group')['fold'].nunique().max() != 1:
                raise ValueError('Группа пациентов пересекает фолды.')
            if manifest.groupby('lesion_key')['fold'].nunique().max() != 1:
                raise ValueError('Образование пересекает фолды.')

            manifest['is_mel'] = (manifest['diagnostic'] == 'MEL').astype(int)
            manifest['is_benign'] = manifest['diagnostic'].isin(['NEV', 'SEK'])
            manifest['is_skin_cancer'] = manifest['diagnostic'].isin(['BCC', 'SCC'])

            # сверка базовых метрик прямо в ноутбуке
            is_mel = manifest['is_mel'] == 1
            is_benign = manifest['is_benign']
            m4 = manifest['mel4_flag'].astype(bool)
            pn = manifest['prev_net_flag'].astype(bool)
            checks = {
                'mel_total': int(is_mel.sum()),
                'benign_total': int(is_benign.sum()),
                'mel4_missed': int((is_mel & ~m4).sum()),
                'mel4_fp': int((is_benign & m4).sum()),
                'prev_missed': int((is_mel & ~pn).sum()),
                'prev_fp': int((is_benign & pn).sum()),
                'prev_bcc': int(((manifest['diagnostic'] == 'BCC') & pn).sum()),
                'prev_scc': int(((manifest['diagnostic'] == 'SCC') & pn).sum()),
            }
            expected = {'mel_total': 52, 'benign_total': 477, 'mel4_missed': 39, 'mel4_fp': 20,
                        'prev_missed': 31, 'prev_fp': 27, 'prev_bcc': 5, 'prev_scc': 1}
            if checks != expected:
                raise ValueError('Базовые метрики не совпали: ' + str(checks))
            print('Манифест:', len(manifest), '| MEL', checks['mel_total'],
                  '| NEV+SEK', checks['benign_total'])
            print('Базовые модели сверены:', checks)
        """)
    )

    code("""
        IMAGES = ROOT / 'images'
        if not IMAGES.exists():
            IMAGES = Path('/content/pad_ufes_20')
            IMAGES.mkdir(exist_ok=True)
            needed = set(manifest['img_id']) - {p.name for p in IMAGES.glob('*.png')}
            if needed:
                archive = Path('/content/pad_ufes_20_v1.zip')
                url = 'https://data.mendeley.com/public-api/zip/zr7vgbcyr2/download/1'
                if not archive.exists():
                    part = archive.with_suffix('.partial')
                    subprocess.run(['curl', '--fail', '--location', '--retry', '3',
                                    '--continue-at', '-', '--output', str(part), url], check=True)
                    part.replace(archive)
                with archive.open('rb') as f:
                    sha = hashlib.file_digest(f, 'sha256').hexdigest()
                if sha != 'e8c7e17bac1698c97e44d4096ec20ac1b91c135285c1446b7b2e7ebbc9be933c':
                    raise RuntimeError('Контрольная сумма PAD-UFES-20 не совпала.')
                with zipfile.ZipFile(archive) as outer, tempfile.TemporaryDirectory(dir='/content') as tmp:
                    subarchive = Path(tmp) / 'part.zip'
                    for index in (1, 2, 3):
                        with outer.open(f'images/imgs_part_{index}.zip') as src, subarchive.open('wb') as dst:
                            shutil.copyfileobj(src, dst)
                        with zipfile.ZipFile(subarchive) as inner:
                            for name in inner.namelist():
                                basename = Path(name).name
                                if basename in needed:
                                    partial = IMAGES / f'{basename}.partial'
                                    with inner.open(name) as src, partial.open('wb') as dst:
                                        shutil.copyfileobj(src, dst)
                                    partial.replace(IMAGES / basename)
                                    needed.remove(basename)
        manifest['path'] = manifest['img_id'].apply(lambda i: str(IMAGES / i))
        missing = manifest[~manifest['path'].apply(os.path.exists)]
        print('Отсутствует файлов:', len(missing))
        if len(missing):
            raise RuntimeError('Отсутствуют файлы из манифеста: ' + str(len(missing)))
        print('Доступно снимков:', len(manifest))
    """)

    branches_src = BRANCHES.read_text(encoding='utf-8')
    code(branches_src)

    code("""
        # --- подготовка сплитов фолда (тот же протокол, что в phone_cv_v3) ---
        manifest = prepare_labels(manifest)
        if not {'class_index', 'y_mel', 'y_cancer'} <= set(manifest.columns):
            raise ValueError('prepare_labels не добавил метки классов.')

        def fold_splits(fold):
            test = manifest[manifest['fold'] == fold].reset_index(drop=True)
            train = manifest[manifest['fold'] != fold].reset_index(drop=True)
            groups = train.groupby('group').agg(has_mel=('is_mel', 'max')).reset_index()
            tr_groups, val_groups = train_test_split(
                groups, test_size=0.2, stratify=groups['has_mel'], random_state=SEED)
            inner_train = train[train['group'].isin(tr_groups['group'])].reset_index(drop=True)
            inner_val = train[train['group'].isin(val_groups['group'])].reset_index(drop=True)
            return inner_train, inner_val, test

        # --- чекпойнты: каталог на вариант/фолд/этап + возобновление ---
        def ckpt_dir(ckpt_root, variant, fold, stage):
            return Path(ckpt_root) / variant / f'fold_{fold}' / stage

        def latest_checkpoint(ckpt_root, variant, fold, stage):
            d = ckpt_dir(ckpt_root, variant, fold, stage)
            if not d.exists():
                return None
            files = sorted(d.glob('epoch-*.keras'), key=lambda p: int(p.stem.split('-')[-1]))
            return files[-1] if files else None

        def train_stage(ckpt_root, variant, fold, stage, epochs, lr, train_ds, fine_tune=False):
            d = ckpt_dir(ckpt_root, variant, fold, stage)
            d.mkdir(parents=True, exist_ok=True)
            ck = latest_checkpoint(ckpt_root, variant, fold, stage)
            if ck:
                model = keras.models.load_model(ck)          # веса + оптимизатор
                start = int(ck.stem.split('-')[-1])
                print('Возобновление', variant, 'fold', fold, stage, 'с эпохи', start)
            else:
                start = 0
                model, base = build_model(variant)
                if fine_tune:
                    head_ck = latest_checkpoint(ckpt_root, variant, fold, 'head')
                    if head_ck is None:
                        raise RuntimeError('Нет чекпойнта головы для fine-tune: ' + variant)
                    model.load_weights(head_ck)               # старт из головы своего фолда
                    set_finetune_trainable(base)
                    print('fine-tune из головы', variant, 'fold', fold, head_ck.name)
                compile_model(model, variant, lr)
            for epoch in range(start, epochs):
                model.fit(train_ds, epochs=1, verbose=2)
                atomic_save(model, d / f'epoch-{epoch + 1}.keras')
            return model
    """)

    code("""
        # --- прогон: вариант × фолд, оба этапа, предсказания в едином формате ---
        def run_experiment(variants, folds, ckpt_root, out_dir, head_epochs=HEAD_EPOCHS,
                           fine_epochs=FINE_EPOCHS, limit=None, tag=''):
            ckpt_root, out_dir = Path(ckpt_root), Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            written = []
            for fold in folds:
                inner_train, inner_val, test = fold_splits(fold)
                if limit:
                    inner_train = inner_train.sample(n=min(limit, len(inner_train)), random_state=SEED)
                    inner_val = inner_val.sample(n=min(limit, len(inner_val)), random_state=SEED)
                    test = test.sample(n=min(limit, len(test)), random_state=SEED)
                for variant in variants:
                    ds = make_dataset(inner_train, variant, training=True, with_weights=True)
                    model = train_stage(ckpt_root, variant, fold, 'head', head_epochs,
                                        HEAD_LR, ds, fine_tune=False)
                    model = train_stage(ckpt_root, variant, fold, 'fine', fine_epochs,
                                        FINE_LR, ds, fine_tune=True)
                    for split, part in (('inner_val', inner_val), ('test', test)):
                        mel, cancer = scores_for(model, part, variant)
                        res = format_results(part, mel, cancer, variant, split)
                        path = out_dir / f'{variant}{tag}_fold_{fold}_{split}.csv'
                        res.to_csv(path, index=False)
                        written.append(path)
                        print(variant, 'fold', fold, split, '->', len(res), 'строк')
            return written
    """)

    code("""
        # Для полного обучения раскомментируйте обе строки.
        # written = run_experiment(VARIANTS, FOLDS, CKPT, OUT)
        # print('Записано файлов:', len(written))
        print('Полный прогон закомментирован. Для проверки выполните ячейку технической проверки.')
    """)

    code("""
        # Совместный подбор двух порогов на валидации.
        # Сигнал = (mel>=t1)|(cancer>=t2); FP на NEV/SEK один раз; лимит доли FP на NEV/SEK.
        # Критерий: max MEL → max среднего (BCC,SCC) → min FP → tie-break (меньшие пороги).
        # Пороги только по внутренней валидации; отложенный фолд не трогаем.
        thresholds = {}
        for variant in VARIANTS:
            for fold in FOLDS:
                path = OUT / f'{variant}_fold_{fold}_inner_val.csv'
                if not path.exists():
                    continue
                val = pd.read_csv(path)
                key = f'{variant}_fold_{fold}'
                thresholds[key] = {
                    'main': select_two_thresholds(
                        val['mel_score'].to_numpy(), val['cancer_score'].to_numpy(),
                        val['diagnostic'].to_numpy(),
                        val['diagnostic'].isin(['NEV', 'SEK']).to_numpy(),
                        fp_limit_frac=FP_LIMIT_FRAC),
                    'alt_10pct': select_two_thresholds(
                        val['mel_score'].to_numpy(), val['cancer_score'].to_numpy(),
                        val['diagnostic'].to_numpy(),
                        val['diagnostic'].isin(['NEV', 'SEK']).to_numpy(),
                        fp_limit_frac=FP_LIMIT_FRAC_ALT),
                }
        (OUT / 'thresholds.json').write_text(json.dumps(thresholds, ensure_ascii=False, indent=2),
                                             encoding='utf-8')
        print('Порогов выбрано:', sum(1 for v in thresholds.values() if v['main']['valid']),
              'из', len(thresholds), '(основная точка)')
    """)

    code("""
        # --- короткая техническая проверка на одном фолде (1 эпоха, маленькая выборка) ---
        TECH_CKPT, TECH_OUT = ROOT / 'tech_check' / 'checkpoints', ROOT / 'tech_check' / 'run_output'
        written = run_experiment(['multiclass', 'dualhead'], [0], TECH_CKPT, TECH_OUT,
                                 head_epochs=1, fine_epochs=1, limit=20, tag='_tech')
        print('Технические файлы:', [p.name for p in written])

        # проверка возобновления: повторный запуск должен найти чекпойнты и не обучать заново
        before = {p.name for p in (TECH_CKPT / 'multiclass' / 'fold_0' / 'head').glob('*.keras')}
        run_experiment(['multiclass'], [0], TECH_CKPT, TECH_OUT, head_epochs=1, fine_epochs=1,
                       limit=20, tag='_tech')
        after = {p.name for p in (TECH_CKPT / 'multiclass' / 'fold_0' / 'head').glob('*.keras')}
        print('Возобновление без новых эпох:', before == after, sorted(before))
    """)

    code("""
        # --- конфигурация и упаковка результатов ---
        config = {
            'experiment': 'phone_carcinoma_v1',
            'variants': VARIANTS, 'folds': FOLDS,
            'head_epochs': HEAD_EPOCHS, 'head_lr': HEAD_LR,
            'fine_epochs': FINE_EPOCHS, 'fine_lr': FINE_LR,
            'batch': BATCH, 'img': list(IMG), 'seed': SEED,
            'weight_cap': WEIGHT_CAP, 'fp_limit_frac': FP_LIMIT_FRAC,
            'fp_limit_frac_alt': FP_LIMIT_FRAC_ALT,
            'mel4_threshold': MEL4_THRESHOLD,
            'input_sha256': EXPECTED_SHA,
            'tensorflow': tf.__version__, 'keras': keras.__version__,
        }
        (OUT / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
        bundle = shutil.make_archive(str(OUT), 'zip', root_dir=OUT)
        print('Архив результатов:', bundle)
    """)

    code("""
        from google.colab import files
        files.download(bundle)
    """)

    metadata = {
        'colab': {'provenance': [], 'gpuType': 'T4'},
        'accelerator': 'GPU',
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
        'language_info': {'name': 'python'},
    }
    NOTEBOOK.write_text(json.dumps(
        dict(cells=run_path(str(HERE.parent / 'evaluation.py'))['notebook_cells']('phone') + cells, metadata=metadata, nbformat=4, nbformat_minor=0),
        ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('Notebook:', NOTEBOOK.name, NOTEBOOK.stat().st_size, 'bytes',
          '| ячеек:', len(cells))


if __name__ == '__main__':
    build_notebook()
