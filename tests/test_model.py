import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from model import accuracy, chance_of_placement, load, train  # noqa: E402


def test_data():
    x, y = load()
    assert len(x) == 100
    assert not x.isna().any().any()
    assert y.value_counts().to_dict() == {0: 50, 1: 50}


def test_cgpa_is_useful_and_iq_is_not():
    assert accuracy(["cgpa"])[0] > 0.85
    assert accuracy(["iq"])[0] < 0.60


def test_higher_cgpa_means_a_higher_chance():
    model = train()
    chances = [chance_of_placement(model, cgpa, 120) for cgpa in (4, 5, 6, 7, 8)]
    assert chances == sorted(chances)
    assert chances[0] < 0.1 < 0.9 < chances[-1]
