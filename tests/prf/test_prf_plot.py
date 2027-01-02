import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_allclose
import pytest

from lightkurve.prf import KeplerPRF, SimpleKeplerPRF


def make_prf(monkeypatch, cls=KeplerPRF):
    def prepare(self):
        col = np.arange(self.column + 0.5, self.column + self.shape[1] + 0.5)
        row = np.arange(self.row + 0.5, self.row + self.shape[0] + 0.5)

        def interpolate(r, c, grid=False):
            return np.exp(-(np.asarray(r) ** 2 + 2 * np.asarray(c) ** 2))

        return col, row, interpolate, None

    monkeypatch.setattr(cls, "_prepare_prf", prepare)
    return cls(channel=4, shape=(20, 40), column=860, row=244)


@pytest.mark.parametrize(
    "params, expected",
    [
        ((880.0, 254.0), (860, 900, 244, 264)),
        ((880.0, 254.0, 2.0, 1.0, 1.0, 0.0), (860, 900, 244, 264)),
        ((880.0, 254.0, 2.0, 0.1), (878, 882, 244, 264)),
        ((880.0, 254.0, 2.0, 0.1, 0.2, 0.0), (878, 882, 252, 256)),
        ((880.0, 254.0, 2.0, 2.0, 0.5), (840, 920, 249, 259)),
    ],
)
def test_kepler_prf_plot_extent(monkeypatch, params, expected):
    prf = make_prf(monkeypatch)
    try:
        fig, ax = plt.subplots()
        prf.plot(*params, ax=ax, scale="linear", show_colorbar=False)
        image = ax.images[0]
        assert_allclose(image.get_extent(), expected)

        # The plotted coordinates of each pixel center match the coordinates
        # at which the unscaled PRF has the same value.
        left, right, bottom, top = image.get_extent()
        scale_col = params[3] if len(params) > 3 else 1.0
        scale_row = params[4] if len(params) > 4 else 1.0
        cols = left + (np.arange(40) + 0.5) * (right - left) / 40
        rows = bottom + (np.arange(20) + 0.5) * (top - bottom) / 20
        assert_allclose(cols, params[0] + (prf.col_coord - params[0]) * scale_col)
        assert_allclose(rows, params[1] + (prf.row_coord - params[1]) * scale_row)
        flux = params[2] if len(params) > 2 else 1.0
        cc, rr = np.meshgrid(cols, rows)
        assert_allclose(
            image.get_array(),
            flux * np.exp(-((rr - params[1]) ** 2 + 2 * (cc - params[0]) ** 2)),
            atol=1e-12,
        )
    finally:
        plt.close("all")


def test_simple_kepler_prf_plot_extent(monkeypatch):
    prf = make_prf(monkeypatch, SimpleKeplerPRF)

    def interpolate(r, c):
        return np.exp(-(np.asarray(r)[:, None] ** 2 + np.asarray(c)[None, :] ** 2))

    prf.interpolate = interpolate
    try:
        fig, ax = plt.subplots()
        prf.plot(880.0, 254.0, ax=ax, show_colorbar=False)
        assert_allclose(ax.images[0].get_extent(), (860, 900, 244, 264))
    finally:
        plt.close("all")
