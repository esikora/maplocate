import math

import pytest

from maplocate.results import CsvResultWriter, ResultRecord, rank_ground_truth, read_csv_results


def test_rank_by_window_without_match_positions():
    """Records without lon/lat (no match position) are ranked by the window that contains the truth."""
    recs = [
        ResultRecord(17435, 11369, 3, 3, 15, 7.0),  # the window over the truth (tile 17437/11371)
        ResultRecord(17000, 11000, 3, 3, 15, 12.0),
        ResultRecord(17100, 11000, 3, 3, 15, 1.0),
    ]
    g = rank_ground_truth(recs, lon=11.57549, lat=48.13743)
    assert g.rank == 2 and g.score == 7 and g.n_windows == 3


def test_csv_roundtrip(tmp_path):
    p = tmp_path / "r.csv"
    rec = ResultRecord(1, 2, 8, 8, 15, 0.5, 0.1, 9.9, 49.6, 180.0, 1.3, 1.6, 0.02)
    without_ecc = ResultRecord(1, 2, 8, 8, 15, 0.5)
    with CsvResultWriter(p) as w:
        w.write(rec)
    with CsvResultWriter(p) as w:  # append, no second header
        w.write(without_ecc)
    a, b = read_csv_results(p)
    assert a == rec and math.isnan(b.shear) and b.score == 0.5


def test_csv_resume_refuses_other_columns(tmp_path):
    p = tmp_path / "old.csv"
    p.write_text("x0,y0,w,h,zoom,score,margin,lon,lat,angle,scale,level\n1,2,8,8,15,0.5,0,9.9,49.6,0,1,1\n")
    assert read_csv_results(p)[0].score == 0.5  # older CSVs stay readable
    with pytest.raises(ValueError, match="use a new --out"):
        CsvResultWriter(p)
