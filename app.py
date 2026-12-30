"""Экспорт автономной формы для браузера. Каждый узел хранит правило или долю класса 1."""
import json
import webbrowser
import joblib
from lab18 import ROOT, forecast


def tree_data(tree, i=0):
    if tree.children_left[i] == -1:
        counts = tree.value[i, 0]
        return float(counts[1] / counts.sum())
    return [int(tree.feature[i]), float(tree.threshold[i]),
            tree_data(tree, tree.children_left[i]), tree_data(tree, tree.children_right[i])]


def export():
    bundle = joblib.load(ROOT / 'model.joblib')
    model = bundle['model']
    assert hasattr(model, 'estimators_'), 'Для другой модели используйте форму в блокноте.'
    config = dict(trees=[tree_data(est.tree_) for est in model.estimators_],
                  ref=bundle['reference'].values.tolist(), threshold=bundle['threshold'])
    page = (ROOT / 'template.html').read_text(encoding='utf-8')
    path = ROOT / 'Прогноз.html'
    path.write_text(page.replace('/*MODEL*/', json.dumps(config)), encoding='utf-8')
    print(forecast(bundle, 10, 300))
    return path


if __name__ == '__main__':
    webbrowser.open(export().as_uri())
