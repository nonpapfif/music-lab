import json
from pathlib import Path

import numpy as np
import pytest

from acoustic.guitar_event_model import EVENT_METHOD, load_model, probabilities
from acoustic.guitar_events import FEATURES
from research.guitar_event_train import export, fit


@pytest.mark.parametrize("family", ["logistic", "boosted"])
def test_export_parity(family: str) -> None:
    rng = np.random.default_rng(9)
    x = (
        rng.randn(60, len(FEATURES))
        if hasattr(rng, "randn")
        else rng.normal(size=(60, len(FEATURES)))
    )
    y = (x[:, 0] > 0).astype(int)
    model, scaler = fit(x, y, family)
    expected = model.predict_proba(scaler.transform(x) if scaler else x)[:, 1]
    np.testing.assert_allclose(
        probabilities(export(model, scaler, family), x), expected, rtol=0, atol=1e-9
    )


def test_feature_order_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"method": EVENT_METHOD, "features": FEATURES[::-1]}))
    with pytest.raises(ValueError, match="schema"):
        load_model(path)
