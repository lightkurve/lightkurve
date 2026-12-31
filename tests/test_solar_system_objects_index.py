import pytest

from lightkurve import utils


def _response(tmp_path, name, rows):
    path = tmp_path / name
    lines = ["# Flag: 1", "# comment", "# Num | Name | Class | Mv | extra"]
    lines += [f"{n} | {obj} | MB | {mag} | 0" for n, obj, mag in rows]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_solar_system_objects_have_unique_index(tmp_path, monkeypatch):
    files = iter(
        [
            _response(tmp_path, "one.txt", [(1, "Ceres", 7.0), (2, "Pallas", 8.0)]),
            _response(tmp_path, "two.txt", [(1, "Ceres", 7.1)]),
            _response(tmp_path, "three.txt", [(3, "Juno", 9.0)]),
        ]
    )
    monkeypatch.setattr(utils, "download_file", lambda *args, **kwargs: next(files))

    result = utils._query_solar_system_objects(
        10.0, 20.0, [2459000.5, 2459001.5, 2459002.5], show_progress=False
    )

    assert list(result.index) == [0, 1, 2, 3]
    assert list(result["Num"]) == [1, 2, 1, 3]
    assert list(result["epoch"]) == [2459000.5, 2459000.5, 2459001.5, 2459002.5]


@pytest.mark.parametrize("empty", [False, True])
def test_solar_system_objects_single_epoch(tmp_path, monkeypatch, empty):
    rows = [] if empty else [(1, "Ceres", 7.0)]
    path = _response(tmp_path, "single.txt", rows)
    monkeypatch.setattr(utils, "download_file", lambda *args, **kwargs: path)

    result = utils._query_solar_system_objects(
        10.0, 20.0, [2459000.5], show_progress=False
    )

    if empty:
        assert result is None
    else:
        assert list(result.index) == [0]
        assert list(result["Num"]) == [1]
