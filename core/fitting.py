"""Аппроксимации y = c*L^2 и y = c0*a^L"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def fit_power2(L, t) -> tuple[float, float]:
    """Возвращает (c, R^2) для модели t = c*L^2"""
    x, y = np.asarray(L, float), np.asarray(t, float)
    popt, _ = curve_fit(lambda xx, c: c * xx ** 2, x, y,
                        p0=[y[-1] / x[-1] ** 2], maxfev=20_000)
    c = float(popt[0])
    return c, _r2(y, c * x ** 2)


def fit_exp(L, t) -> tuple[float, float, float]:
    """Возвращает (c0, a, R^2) для модели t = c0*a^L

    Стартовое приближение из линейной регрессии в лог-пространстве, а то curve_fit на экспоненте улетит в места не столь отдалённые
    """
    x, y = np.asarray(L, float), np.asarray(t, float)
    slope, intercept = np.polyfit(x, np.log(np.maximum(y, 1e-9)), 1)
    a0, c00 = float(np.exp(slope)), float(np.exp(intercept))
    popt, _ = curve_fit(lambda xx, c0, a: c0 * np.power(a, xx), x, y,
                        p0=[c00, a0], bounds=([0.0, 1.01], [np.inf, 20.0]),
                        maxfev=40_000)
    c0, a = float(popt[0]), float(popt[1])
    return c0, a, _r2(y, c0 * np.power(a, x))


def loglog_slope(x, y) -> float:
    """Наклон прямой в log-log - эмпирический показатель степени 2 или 1"""
    lx = np.log10(np.asarray(x, float))
    ly = np.log10(np.asarray(y, float))
    return float(np.polyfit(lx, ly, 1)[0])