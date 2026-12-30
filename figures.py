"""Графики для отчёта. Все числа восстанавливаются из файлов результатов."""
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from lab18 import OUT, FEATURES, ROOT

BLUE, GREEN = '#1856ae', '#087867'


def save(name, title, xlabel, ylabel):
    plt.title(title, pad=13, fontweight='bold')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(OUT / (name+'.png'), dpi=165, bbox_inches='tight')
    plt.close()


def bars(labels, values, title, unit, file):
    fig, axis = plt.subplots(figsize=(8, 3.5))
    marks = axis.bar(labels, values, color=[BLUE, GREEN], width=.56)
    axis.bar_label(marks, padding=4, fmt='%g')
    axis.set_ylim(0, max(values)*1.23)
    save(file, title, 'Класс следующего месяца', unit)


def plots():
    tr = pd.read_csv(OUT/'train.csv')
    bars(['Вне десятки', 'В десятке'], tr.y.value_counts().sort_index(),
         'Целевые классы на обучении', 'Число пар', 'classes')
    plt.figure(figsize=(8, 3.6))
    for label, color in zip([0, 1], [BLUE, GREEN]):
        plt.hist(tr.loc[tr.y == label, FEATURES[0]], bins=range(1,29),
                 alpha=.77, color=color, label=['Вне десятки', 'В десятке'][label])
    plt.legend()
    save('rank', 'Текущая позиция по будущему классу', 'Место сейчас', 'Число пар')
    corr = tr[FEATURES+['y']].corr()
    labels = ['Место', 'Очки', 'Топ-10']
    plt.figure(figsize=(6, 4))
    plt.imshow(corr, vmin=-1, vmax=1, cmap='RdBu')
    plt.xticks(range(3), labels)
    plt.yticks(range(3), labels)
    for i in range(3):
        for j in range(3):
            plt.text(j, i, f'{corr.iloc[i,j]:.2f}', ha='center', color='white', fontsize=13)
    plt.colorbar(label='Коэффициент Пирсона')
    save('corr','Связь признаков и цели', 'Переменная', 'Переменная')
    scores = pd.read_csv(OUT/'models.csv', index_col=0)
    ax = scores.f1.sort_values().plot.barh(color=BLUE, figsize=(8, 3.6))
    ax.set_xlim(0,1.03)
    ax.bar_label(ax.containers[0], fmt='%.4f', padding=4)
    save('models', 'Сравнение при пороге 0,50', 'F1 на валидации', 'Модель')
    grid = pd.read_csv(OUT/'thresholds.csv')
    plt.figure(figsize=(8,3.8))
    plt.plot(grid.t, grid.cost, color=BLUE, marker='o')
    plt.scatter([.55], [66], color='#bd4117', s=100, label='Выбранный порог 0,55')
    plt.legend()
    save('threshold','Потери на валидации', 'Порог вероятности', 'Стоимость в баллах')
    test = pd.read_csv(OUT/'predictions.csv')
    ConfusionMatrixDisplay.from_predictions(test.y, test.pred, display_labels=['Вне топ-10','Топ-10'],
                                            cmap='Blues', colorbar=False)
    save('matrix','Ошибки на тесте', 'Прогноз', 'Факт')
    meta = json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    plt.figure(figsize=(8,3.2))
    plt.barh(['Место', 'Очки'],meta['importance'], color=[BLUE, GREEN],height=.5)
    save('importance','Важность по 20 перестановкам', 'Среднее снижение F1 на валидации', 'Признак')
    noise = pd.read_csv(OUT/'noise.csv')
    plt.figure(figsize=(8,3.6))
    plt.plot(noise.sigma, noise.single, 'o-', label='Одно измерение')
    plt.plot(noise.sigma, noise['median'], 's-', label='Медиана трёх')
    plt.ylim(.89,.912)
    plt.legend()
    save('noise','Ошибки измерения очков','Стандартное отклонение шума, очки','F1 на валидации')
    tests = pd.read_csv(OUT/'checks.csv', keep_default_na=False)
    print(tests.to_string(index=False))


if __name__ == '__main__':
    plots()
