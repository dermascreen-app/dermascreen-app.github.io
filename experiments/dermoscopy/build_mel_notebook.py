"""Generate the controlled melanoma-weight Colab experiment."""

import base64
import gzip
import hashlib
import json
from pathlib import Path
from runpy import run_path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPLIT = ROOT / 'model/experiments/ham10000_grouped_v2'
REFERENCE = SPLIT / '20261126T144100Z'
OUTPUT = HERE / 'DermaScreen_MEL_Colab.ipynb'


def build_notebook():
    summary = json.loads((SPLIT / 'summary.json').read_text(encoding='utf-8'))
    reference = json.loads((REFERENCE / 'audit.json').read_text(encoding='utf-8'))
    baseline = (REFERENCE / 'skin_model.keras').read_bytes()
    if hashlib.sha256(baseline).hexdigest() != reference['model_sha256']:
        raise ValueError('Базовый чекпойнт отличается от проверенной модели')
    payload = {}
    for name in ('train', 'val', 'test'):
        data = (SPLIT / f'{name}.csv').read_bytes()
        if hashlib.sha256(data).hexdigest() != summary['sha256'][name]:
            raise ValueError(f'Контрольная сумма {name}.csv')
        payload[name] = base64.b64encode(gzip.compress(data, mtime=0)).decode()

    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': (
        '# ДермаСкрин — контролируемый эксперимент с весом меланомы\n\n'
        'Три эпохи на HAM10000 без BCN. Обе ветки начинают с одной HAM-модели. '
        'Единственное изменение в опытной ветке — вес MEL 4 вместо 2. '
        'Порог каждой ветки фиксируется на валидации при бюджете 81 ложный сигнал '
        'до расчёта тестовых метрик. В архиве будут оба чекпойнта.'
    )}]

    def code(source):
        source = dedent(source).strip() + '\n'
        compile(source, '<colab cell>', 'exec')
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': source,
                      'execution_count': None, 'outputs': []})

    code("""
        import base64, gzip, hashlib, io, json, shutil
        from datetime import datetime, timezone
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import tensorflow as tf
        from tensorflow import keras
        from sklearn.metrics import roc_auc_score, average_precision_score

        SEED = 42
        EPOCHS = 3
        LIMIT = 81
        BATCH = 32
        IMG = (224, 224)
        LR = 1e-5
        DATA_DIR = Path('/content/dermascreen_mel_data')
        RUN_ID = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        OUT = Path('/content') / f'dermascreen-mel-{RUN_ID}'
        POS = {'mel', 'bcc', 'akiec'}
        DX = POS | {'nv', 'bkl', 'df', 'vasc'}
        WEIGHTS = {'control': {dx: 2.0 if dx in POS else 1.0 for dx in sorted(DX)}}
        WEIGHTS['experiment'] = dict(WEIGHTS['control'], mel=4.0)

        def require(condition, message):
            if not condition:
                raise ValueError(message)

        gpus = tf.config.list_physical_devices('GPU')
        gpu_info = [tf.config.experimental.get_device_details(d) for d in gpus]
        require(any('T4' in d.get('device_name', '') for d in gpu_info),
                'Выберите Tesla T4 в настройках среды Colab')
        print('GPU:', gpu_info, '| TensorFlow:', tf.__version__, '| Keras:', keras.__version__)
        OUT.mkdir(parents=True, exist_ok=True)
    """)
    config = json.loads((REFERENCE / 'config.json').read_text(encoding='utf-8'))
    code(
        'SPLIT = ' + repr(summary) + '\n'
        'MANIFESTS = ' + repr(payload) + '\n'
        'MODEL_SHA = ' + repr(reference['model_sha256']) + '\n'
        'ORIGINAL_THRESHOLD = ' + repr(config['threshold']) + '\n' +
        dedent("""
        parts = {}
        for name, encoded in MANIFESTS.items():
            data = gzip.decompress(base64.b64decode(encoded))
            require(hashlib.sha256(data).hexdigest() == SPLIT['sha256'][name],
                    f'Контрольная сумма {name}')
            parts[name] = pd.read_csv(io.BytesIO(data))
            (OUT / f'{name}.csv').write_bytes(data)
        combined = pd.concat([d.assign(split=n) for n,d in parts.items()],ignore_index=True)
        require(len(combined) == 10015, 'Ожидалось 10 015 снимков')
        for key in ('image_id', 'group_id', 'lesion_id'):
            require(combined.groupby(key).split.nunique().max() == 1, f'Пересечение {key}')
        require(combined.image_id.is_unique, 'Повторяющийся image_id')
        require((combined.label == combined.dx.isin(POS).astype(int)).all(), 'Неверная метка')
        for name, frame in parts.items():
            require(set(frame.dx) == DX, f'Состав классов {name}')
            print(name, len(frame), 'MEL', int(frame.dx.eq('mel').sum()))
        (OUT / 'split_summary.json').write_text(json.dumps(SPLIT,indent=2),encoding='utf-8')
        """)
    )

    code("""
        from google.colab import files

        MODEL_PATH = Path('/content/skin_model.keras')
        if not MODEL_PATH.is_file():
            print('Выберите официальный базовый чекпойнт skin_model.keras из папки запуска HAM.')
            uploaded = files.upload()
            matches = [name for name in uploaded if name.endswith('.keras')]
            require(len(matches) == 1, 'Ожидался один файл .keras')
            MODEL_PATH = Path(matches[0]).resolve()
        require(hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == MODEL_SHA,
                'Выбран другой чекпойнт. Сверьте SHA-256.')
        print('Базовая MobileNetV2 проверена по SHA-256.')
    """)
    # Reuse the publicly sourced HTTP Range downloader from the previous Colab run.
    bcn = json.loads((HERE/'DermaScreen_HAM_BCN_Colab.ipynb').read_text(encoding='utf-8'))
    source = bcn['cells'][3]['source']
    loader = source.split("files = {source:source_paths",1)[0]
    code(loader+dedent("""
        combined['source'] = 'HAM'
        paths = source_paths('HAM')
        for frame in parts.values():
            frame['path'] = frame.image_id.map(paths)
            require(frame.path.notna().all(),'Ошибка привязки пути JPEG')
        print('Зафиксированные списки HAM и снимки готовы.')
    """))

    code("""
        def decode(path, label, weight):
            rgb = tf.image.decode_jpeg(tf.io.read_file(path),channels=3)
            return tf.image.resize(rgb, IMG, method='bilinear'), label, weight

        def make_augment():
            return keras.Sequential([
                keras.layers.RandomFlip('horizontal_and_vertical',seed=SEED),
                keras.layers.RandomRotation(0.08,seed=SEED+1),
                keras.layers.RandomZoom((-0.12,0.12),seed=SEED+2),
                keras.layers.RandomTranslation(0.05,0.05,seed=SEED+3),
                keras.layers.RandomContrast(0.10,seed=SEED+4),
            ])

        def dataset(part, weights=None, training=False):
            labels = part.label.to_numpy(dtype=np.float32)[:,None]
            w = part.dx.map(weights).to_numpy(dtype=np.float32) if weights else np.ones(len(part),np.float32)
            require(np.isfinite(w).all(), 'Обнаружен неопределённый вес')
            ds = tf.data.Dataset.from_tensor_slices((part.path.to_numpy(dtype=str),labels,w))
            if training:
                ds = ds.shuffle(len(part),seed=SEED,reshuffle_each_iteration=True)
            ds = ds.map(decode,num_parallel_calls=tf.data.AUTOTUNE,deterministic=True).batch(BATCH)
            if training:
                augment = make_augment()
                # One iterator owns its own seeded augmentation layers.
                ds = ds.map(lambda x,y,w: (augment(x,training=True),y,w))
            return ds.prefetch(tf.data.AUTOTUNE)

        val_ds = dataset(parts['val'])
        def fresh_model():
            keras.backend.clear_session()
            tf.keras.utils.set_random_seed(SEED)
            model = keras.models.load_model(MODEL_PATH,compile=False)
            require(model.input_shape == (None,224,224,3) and model.output_shape == (None,1),
                    'Неожиданная архитектура')
            return model

        def model_scores(model, ds):
            scores = model.predict(ds,verbose=0).ravel().astype(np.float64)
            require(np.isfinite(scores).all(),'Некорректные значения предсказаний')
            return scores

        base_val = model_scores(fresh_model(),val_ds)
        tf.keras.utils.set_random_seed(SEED)
        first = {}
        for name in WEIGHTS:
            batch = next(iter(dataset(parts['train'],WEIGHTS[name],training=True).take(1)))
            first[name] = batch
        xc,yc,wc = first['control']
        xe,ye,we = first['experiment']
        require(np.array_equal(xc.numpy(),xe.numpy()) and np.array_equal(yc.numpy(),ye.numpy()),
                'Порядок или аугментации веток отличаются')
        require(np.isin(wc.numpy(),[1.,2.]).all() and np.isin(we.numpy(),[1.,2.,4.]).all(),
                'Недопустимый вес')
        require(all(WEIGHTS['control'][dx]==WEIGHTS['experiment'][dx] for dx in DX-{'mel'}),
                'Поменялись другие классы')
        print('Первые батчи совпадают по изображениям и меткам. Веса передаются через sample_weight.')
    """)
    code("""
        def train_branch(name):
            model = fresh_model()
            base = model.get_layer('mobilenetv2_1.00_224')
            base.trainable = True
            for layer in base.layers[:-35]:
                layer.trainable = False
            for layer in base.layers:
                if isinstance(layer,keras.layers.BatchNormalization):
                    layer.trainable = False
            model.compile(optimizer=keras.optimizers.Adam(LR),loss='binary_crossentropy',
                          metrics=[keras.metrics.AUC(name='auc')])
            train = dataset(parts['train'],WEIGHTS[name],training=True)
            print(f'Старт {name} | MEL={WEIGHTS[name]["mel"]} | {EPOCHS} эпохи',flush=True)
            history = model.fit(train,validation_data=val_ds,epochs=EPOCHS,shuffle=False,verbose=2)
            scores = model_scores(model,val_ds)
            file = OUT / f'skin_model_{name}.keras'
            model.save(file)
            pd.DataFrame(history.history).to_csv(OUT / f'{name}_history.csv',index=False)
            return scores

        control_val = train_branch('control')
    """)
    code("""
        experiment_val = train_branch('experiment')
    """)

    code("""
        def summarize(frame,scores,t):
            scores = np.asarray(scores,dtype=np.float64)
            selected = scores >= t
            d = frame.dx.to_numpy()
            neg = frame.label.to_numpy() == 0
            return {
                'threshold':float(t),'n':len(frame),'fp':int((selected&neg).sum()),
                'negatives':int(neg.sum()),'mel_found':int((selected&(d=='mel')).sum()),
                'mel_missed':int((~selected&(d=='mel')).sum()),
                'mel_total':int((d=='mel').sum()),'bcc_found':int((selected&(d=='bcc')).sum()),
                'akiec_found':int((selected&(d=='akiec')).sum()),
                'bcc_akiec_total':int(np.isin(d,['bcc','akiec']).sum()),
            }

        def select_threshold(frame,scores,limit=LIMIT):
            scores = np.asarray(scores,dtype=np.float64)
            # Include the operating point where no snapshot gets flagged.
            vals = np.append(np.unique(scores),np.nextafter(scores.max(),np.inf))
            neg = frame.label.to_numpy() == 0
            mel = frame.dx.to_numpy() == 'mel'
            best = max(
                (int(((scores>=t)&mel).sum()),-fp,float(t))
                for t in vals if (fp:=int(((scores>=t)&neg).sum()))<=limit
            )
            return summarize(frame,scores,best[2])

        data = parts['val']
        scores_val = {'base':base_val,'control':control_val,'experiment':experiment_val}
        val_rows = {n:select_threshold(data,s) for n,s in scores_val.items()}
        original_val = summarize(data,base_val,ORIGINAL_THRESHOLD)
        def bcc_akiec(row):
            return row['bcc_found']+row['akiec_found']
        delta_pp = 100*(bcc_akiec(val_rows['experiment'])-bcc_akiec(val_rows['base']))/val_rows['base']['bcc_akiec_total']
        met_goal = (val_rows['experiment']['mel_found'] >
                    max(val_rows['base']['mel_found'],val_rows['control']['mel_found']) and delta_pp>=-5)
        models = {'base': MODEL_PATH, **{n:OUT/f'skin_model_{n}.keras' for n in WEIGHTS}}
        locked = {
            'run_id':RUN_ID,'budget':LIMIT,'epochs':EPOCHS,'seed':SEED,'weights':WEIGHTS,
            'checkpoint_sha256':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in models.items()},
            'val':val_rows,'base_original_val':original_val,'bcc_akiec_delta_pp':delta_pp,
            'experiment_met_validation_goal':bool(met_goal),'original_threshold':ORIGINAL_THRESHOLD,
        }
        (OUT/'locked_operating_points.json').write_text(json.dumps(locked,indent=2),encoding='utf-8')
        pd.concat([data[['image_id','dx','label']],pd.DataFrame(scores_val)],axis=1).to_csv(
            OUT/'val_scores.csv',index=False)
        print('Пороги зафиксированы до теста.')
        print(json.dumps(locked,indent=2))
    """)
    code("""
        require((OUT/'locked_operating_points.json').is_file(),'Пороги должны быть зафиксированы')
        frozen = json.loads((OUT/'locked_operating_points.json').read_text(encoding='utf-8'))
        test = parts['test']
        scores_test = {}
        test_ds = dataset(test)
        for name, path in models.items():
            require(hashlib.sha256(path.read_bytes()).hexdigest()==frozen['checkpoint_sha256'][name],
                    f'Изменён сохранённый чекпойнт {name}')
            scores_test[name] = model_scores(keras.models.load_model(path,compile=False),test_ds)

        rows = {}
        for name, scores in scores_test.items():
            row = summarize(test,scores,frozen['val'][name]['threshold'])
            row['roc_auc_positive_group'] = float(roc_auc_score(test.label,scores))
            row['ap_positive_group'] = float(average_precision_score(test.label,scores))
            rows[name] = row
        rows['base_original'] = summarize(test,scores_test['base'],ORIGINAL_THRESHOLD)
        result = {'run_id':RUN_ID,'test':rows,'validation':frozen}
        (OUT/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        pd.concat([test[['image_id','dx','label']],pd.DataFrame(scores_test)],axis=1).to_csv(
            OUT/'test_scores.csv',index=False)
        bundle = shutil.make_archive(str(OUT),'zip',root_dir=OUT)
        print(json.dumps(result,indent=2))
        print('Архив результата:',bundle)
    """)
    code("""
        from google.colab import files
        files.download(bundle)
    """)
    OUTPUT.write_text(json.dumps({
        'cells': run_path(str(HERE.parent / 'evaluation.py'))['notebook_cells']('dermoscopy') + cells,'metadata':bcn['metadata'],'nbformat':4,'nbformat_minor':0
    },ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(OUTPUT.name,OUTPUT.stat().st_size)


if __name__ == '__main__':
    build_notebook()

