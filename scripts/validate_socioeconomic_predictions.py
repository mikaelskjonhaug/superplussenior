import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import shapely
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from analyze_tract_ols import INCOME, OUTCOMES, POVERTY, ROOT, geographic_folds, load_inputs, rmse


def regression_predict(x, y, test, model, settings):
    if model == 'training_mean':
        return np.full(len(test), y.mean())
    scale = x.std(axis=0)
    test = (test - x.mean(axis=0)) / scale
    x = (x - x.mean(axis=0)) / scale
    if model == 'radial_kernel':
        gamma, penalty = settings
        kernel = np.exp(-gamma * cdist(x, x, 'sqeuclidean'))
        kernel.flat[::len(x) + 1] += penalty
        weights = solve(kernel, y - y.mean(), assume_a='pos')
        return y.mean() + np.exp(-gamma * cdist(test, x, 'sqeuclidean')) @ weights
    formulas = {'ols': '1 + income + poverty',
                'quadratic': '1 + income + poverty + I(income ** 2) + I(poverty ** 2)'}
    if model == 'additive_splines':
        df, = settings
        formulas[model] = f'1 + cr(income, df={df}, constraints="center") + cr(poverty, df={df}, constraints="center")'
    design = patsy.dmatrix(formulas[model], {'income': x[:, 0], 'poverty': x[:, 1]})
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    test_design, = patsy.build_design_matrices([design.design_info], {'income': test[:, 0], 'poverty': test[:, 1]})
    return test_design @ coefficients


def select_settings(x, y, area, model, grid):
    if len(grid) == 1:
        return grid[0]
    folds = [area == candidate for candidate in np.unique(area)]
    def score(settings):
        return sum(np.square(y[fold] - regression_predict(x[~fold], y[~fold], x[fold], model, settings)).sum()
                   for fold in folds)
    return min(grid, key=score)


def validation_partitions(tracts, polygons):
    points = shapely.get_coordinates(shapely.point_on_surface(polygons.to_numpy()))
    if np.abs(points[:, 1]).max() <= 90:
        points[:, 0] *= np.cos(np.radians(points[:, 1].mean()))
    points -= points.mean(axis=0)
    rotated = points @ (np.array([[1, -1], [1, 1]]) / np.sqrt(2))
    alternate = np.empty(len(points), dtype=int)
    for number, block in enumerate(geographic_folds(rotated, np.arange(len(points)), 5), start=1):
        alternate[block] = number
    return pd.DataFrame({'original_areas': tracts['spatial_fold'], 'rotated_areas': alternate}, index=tracts.index)


def evaluate(y, x, area, keys):
    families = {
        'training_mean': [()], 'ols': [()], 'quadratic': [()],
        'additive_splines': [(df,) for df in (3, 4, 5)],
        'radial_kernel': list(product([0.1, 0.3, 1.0, 3.0], [0.1, 1.0, 10.0, 100.0])),
    }
    folds = [(number, area == number) for number in np.unique(area)]
    rows = []
    for model, grid in families.items():
        errors = np.empty(len(y))
        for number, test in folds:
            train = ~test
            settings = select_settings(x[train], y[train], area[train], model, grid)
            prediction = regression_predict(x[train], y[train], x[test], model, settings)
            errors[test] = y[test] - prediction
            rows.append({**keys, 'model': model, 'area': number, 'n': int(test.sum()),
                         'rmse': rmse(errors[test]), 'mae': np.abs(errors[test]).mean(),
                         'training_only_settings': str(settings) if settings else ''})
        rows.append({**keys, 'model': model, 'area': 'all', 'n': len(y),
                     'rmse': rmse(errors), 'mae': np.abs(errors).mean()})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/tract_ols')
    output = parser.parse_args().output_dir
    tracts, _, polygons = load_inputs()
    area_partitions = validation_partitions(tracts, polygons)
    results = []
    for outcome in OUTCOMES:
        sample = tracts.dropna(subset=[INCOME, POVERTY, outcome])
        y = sample[outcome].to_numpy()
        x = sample[[INCOME, POVERTY]].to_numpy()
        for partition in area_partitions:
            area = area_partitions.loc[sample.index, partition].to_numpy()
            if np.unique(area).size != 5:
                raise ValueError('Expected five populated geographic holdouts')
            results.extend(evaluate(y, x, area, {'outcome': outcome, 'partition': partition}))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / 'tract-prediction-validation.csv', index=False)


if __name__ == '__main__':
    main()
