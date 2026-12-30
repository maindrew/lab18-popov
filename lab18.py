"""ЛР 18. Леонид Попов. Прогноз места команды через один месяц."""
from pathlib import Path
import time
import json
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
SEED = 42
FEATURES = ['hltv_rank', 'hltv_points']
MISS_COST = 2
LIMIT = 10


def prepare():
    data = pd.read_csv(ROOT / 'data.csv')
    assert not data.isna().any().any()
    assert not data.duplicated(['team_name', 'year_month']).any()
    data['date'] = pd.PeriodIndex(data.year_month, freq='M')
    assert ((data.date.dt.year == data.year) & (data.date.dt.month == data.month)).all()
    data['target_month'] = data.date + 1
    future = data[['team_name', 'date', 'hltv_rank']].rename(
        columns={'date': 'target_month', 'hltv_rank': 'next_rank'})
    pairs = data.merge(future, on=['team_name', 'target_month'], validate='one_to_one')
    pairs['y'] = (pairs.next_rank <= LIMIT).astype(int)
    return pairs.sort_values('target_month').reset_index(drop=True)


def metrics(y, prob, threshold=0.5):
    pred = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred),
                f1=f1_score(y, pred), auc=roc_auc_score(y, prob), ap=average_precision_score(y, prob),
                accuracy=accuracy_score(y, pred), cost=int(MISS_COST*fn + fp),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def forecast(bundle, rank, points):
    """Проверка полей, прогноз и точные вклады Шепли для двух признаков."""
    try:
        values = [float(rank), float(points)]
    except (ValueError, TypeError):
        raise ValueError('Заполните оба поля числами.') from None
    if not all(np.isfinite(v) and v.is_integer() for v in values):
        raise ValueError('Нужны целые конечные числа.')
    if not (1 <= values[0] <= 27 and 50 <= values[1] <= 1079):
        raise ValueError('Введите место от 1 до 27 и очки от 50 до 1079.')
    reference = bundle['reference']
    inputs = pd.DataFrame([values], columns=FEATURES)
    frames = [inputs, reference, reference.assign(hltv_rank=values[0]),
              reference.assign(hltv_points=values[1])]
    scores = bundle['model'].predict_proba(pd.concat(frames))[:, 1]
    p = float(scores[0])
    base, a, b = [float(part.mean()) for part in np.split(scores[1:], 3)]
    rank_effect = (a - base + p - b) / 2
    return dict(probability=p, prediction=int(p >= bundle['threshold']), base=base,
                rank_effect=rank_effect, points_effect=p-base-rank_effect)


def checks(bundle):
    cases = [(3, 780), (7, 400), (10, 300), (12, 210), (20, 85),
             (1, 1079), (27, 50), (11, 51), ('', 120), (5, 'abc'),
             (-1, 100), (4, 'NaN'), (8.5, 120)]
    rows = []
    for i, (rank, points) in enumerate(cases):
        expected = i < 8
        try:
            result = forecast(bundle, rank, points)
            p = result['probability']
            assert 0 <= p <= 1 and result['prediction'] == int(p >= bundle['threshold'])
            assert np.isclose(result['base'] + result['rank_effect'] + result['points_effect'], p)
            message = f'{p:.4f}'
            accepted = True
        except ValueError as exc:
            message, accepted = str(exc), False
        assert accepted == expected, (rank, points, message)
        rows.append([rank, points, 'прогноз' if expected else 'отказ', message, 'OK'])
    return pd.DataFrame(rows, columns=['Место', 'Очки', 'Ожидание', 'Ответ', 'Статус'])


def train():
    OUT.mkdir(exist_ok=True)
    data = prepare()
    tr = data[data.target_month < '2023-01']
    val = data[(data.target_month >= '2023-01') & (data.target_month < '2025-01')]
    test = data[data.target_month >= '2025-01']
    assert tr.target_month.max() < val.target_month.min() <= val.target_month.max() < test.target_month.min()
    assert len(set(tr.index) | set(val.index) | set(test.index)) == len(data)
    for name, part in zip(['train', 'validation', 'test'], [tr, val, test]):
        part.to_csv(OUT / f'{name}.csv', index=False)
        print(name, len(part), part.y.sum(), part.target_month.min(), part.target_month.max())

    # H1: ограничение глубины уменьшит переобучение. H2: больше деревьев улучшит F1.
    # H3: исключение очков снизит F1. Во всех трёх опытах меняется один фактор.
    forest = RandomForestClassifier(n_estimators=100, random_state=SEED)
    models = {
        'Логистическая регрессия': make_pipeline(StandardScaler(), LogisticRegression(random_state=SEED)),
        'Случайный лес': forest,
        'Глубина 4': clone(forest).set_params(max_depth=4),
        '300 деревьев': clone(forest).set_params(n_estimators=300),
        'Без очков': clone(forest)
    }
    scores = {'Текущее место': metrics(val.y, (val.hltv_rank <= LIMIT).astype(float))}
    for name, model in models.items():
        cols = FEATURES[:1] if name == 'Без очков' else FEATURES
        model.fit(tr[cols], tr.y)
        scores[name] = metrics(val.y, model.predict_proba(val[cols])[:, 1])
    table = pd.DataFrame(scores).T
    table.to_csv(OUT / 'models.csv')
    print(table.round(4).to_string())
    # Интерфейс рассчитан на два признака. Одномерный контроль исключён из выбора.
    best = max(list(models)[:-1], key=lambda name: scores[name]['f1'])
    model = models[best]
    proba = model.predict_proba(val[FEATURES])[:, 1]
    thresholds = pd.DataFrame([dict(t=t, **metrics(val.y, proba, t))
                               for t in np.arange(10, 91, 5)/100])
    thresholds.to_csv(OUT / 'thresholds.csv', index=False)
    threshold = float(thresholds.sort_values(['cost', 'f1'], ascending=[True, False]).iloc[0].t)
    importance = permutation_importance(model, val[FEATURES], val.y, scoring='f1',
                                        n_repeats=20, random_state=SEED)
    # Исследование: медиана трёх измерений при двух случайных искажениях очков.
    rng = np.random.default_rng(SEED)
    noise = []
    for sigma in [0, 50, 100, 200]:
        readings = np.clip(val.hltv_points.to_numpy()[:, None] + rng.normal(0, sigma, (len(val), 2)), 50, 1079)
        median = np.median(np.column_stack([readings, val.hltv_points]), axis=1)
        def quality(points):
            return f1_score(val.y, model.predict(val[FEATURES].assign(hltv_points=points)))
        noise.append([sigma, quality(readings[:, 0]), quality(median)])
    pd.DataFrame(noise, columns=['sigma', 'single', 'median']).to_csv(OUT / 'noise.csv', index=False)

    dev = pd.concat([tr, val])
    final = clone(model).fit(dev[FEATURES], dev.y)
    bundle = dict(model=final, threshold=threshold, reference=dev[FEATURES].sample(100, random_state=SEED))
    joblib.dump(bundle, ROOT / 'model.joblib')
    restored = joblib.load(ROOT / 'model.joblib')
    assert forecast(bundle, 10, 300) == forecast(restored, 10, 300)
    # Единственный расчёт вероятностей на отложенном периоде.
    start = time.perf_counter()
    prob = final.predict_proba(test[FEATURES])[:, 1]
    elapsed = time.perf_counter() - start
    pred = (prob >= threshold).astype(int)
    result = test.assign(prob=prob, pred=pred)
    result.to_csv(OUT / 'predictions.csv', index=False)
    result[result.pred != result.y].to_csv(OUT / 'errors.csv', index=False)
    checks(restored).to_csv(OUT / 'checks.csv', index=False)
    info = dict(model=best, threshold=threshold, importance=importance.importances_mean.tolist(),
                test=metrics(test.y, prob, threshold), default=metrics(test.y, prob),
                report=classification_report(test.y, pred, output_dict=True), seconds=elapsed,
                seed=SEED, python=platform.python_version(), sklearn=sklearn.__version__)
    (OUT / 'metrics.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    print(best, threshold, info['test'], info['importance'])
    print(checks(restored).to_string(index=False))


if __name__ == '__main__':
    train()
