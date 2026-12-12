"""view.charts: the chart cards a model keeps (D1882). Editor-only: no run reads them."""
import pytest

from nagasim.core.document import ModelDocument
from nagasim.core.schema import validate_model
from nagasim.core.schema.shape import (CARD_DEFAULT, CARD_MIN, CHART_CORNERS, CHART_SOURCES,
                                       checked_chart_cards, view_setting_faults)

SD = {"source": "sd", "series": ["level/Stock"]}
FILLED = {"source": "sd", "series": ["level/Stock"], "corner": "top_right",
          "offset": [16, 16], "size": [320, 180]}


def test_the_constants():
    assert CHART_SOURCES == ("timeseries", "sd", "agents", "dashboard", "schedule", "material_flow")
    assert CHART_CORNERS == ("top_left", "top_right", "bottom_left", "bottom_right")
    assert CARD_MIN == (200, 120) and CARD_DEFAULT == (320, 180)


def test_a_card_is_filled_with_defaults():
    assert checked_chart_cards([SD]) == [FILLED]


def test_series_may_be_omitted_for_schedule_and_material_flow():
    out = checked_chart_cards([{"source": "schedule"}, {"source": "material_flow", "series": []}])
    assert [c["series"] for c in out] == [[], []]


@pytest.mark.parametrize("card", [
    {"source": "pie"},
    {"source": "sd", "series": []},
    {"source": "dashboard", "series": ["a", "b"]},
    {"source": "schedule", "series": ["x"]},
    {"source": "sd", "series": ["Stock"]},
    {"source": "sd", "series": ["level/S"], "size": [100, 100]},
    {"source": "sd", "series": ["level/S"], "corner": "middle"},
])
def test_bad_cards_are_refused(card):
    with pytest.raises(ValueError, match="chart card 2"):
        checked_chart_cards([SD, card])  # the second card


def test_set_chart_cards_is_one_undo_step():
    doc = ModelDocument()
    doc.set_chart_cards([SD])
    assert doc.view["charts"] == [FILLED] and doc.dirty
    assert doc.undo() == "Edit chart cards"
    assert "charts" not in (doc.view or {})


def test_an_equal_list_is_no_step():
    doc = ModelDocument()
    doc.set_chart_cards([SD])
    labels = list(doc.undo_labels())
    doc.set_chart_cards([FILLED])
    assert list(doc.undo_labels()) == labels


def test_empty_list_is_kept_and_differs_from_missing():
    doc = ModelDocument()
    assert "charts" not in (doc.view or {})
    doc.set_chart_cards([])
    assert doc.view["charts"] == []
    assert ModelDocument(doc.to_layout()).view["charts"] == []


def test_charts_survive_save_and_reload():
    doc = ModelDocument()
    doc.set_chart_cards([SD, {"source": "schedule", "corner": "bottom_left"}])
    again = ModelDocument(doc.to_layout())
    assert again.view["charts"] == doc.view["charts"]


def test_the_schema_accepts_charts():
    doc = ModelDocument()
    doc.set_chart_cards([SD, {"source": "dashboard", "series": ["w1"]}])
    assert validate_model(doc.to_layout()) == []


def test_the_schema_refuses_a_card_with_an_unknown_key():
    layout = ModelDocument().to_layout()
    layout["view"] = {"charts": [{**FILLED, "colour": "red"}]}
    assert validate_model(layout) != []


def test_view_setting_faults_reports_bad_charts():
    faults = view_setting_faults({"charts": [{"source": "pie"}]})
    assert [f[0] for f in faults] == ["/view/charts"]


def test_a_listed_cards_title_is_dropped():
    from nagasim.core.schema.shape import checked_chart_cards
    got = checked_chart_cards([{"source": "sd", "series": ["level/Stock"], "title": "Stock"}])
    assert "title" not in got[0] and got[0]["series"] == ["level/Stock"]
