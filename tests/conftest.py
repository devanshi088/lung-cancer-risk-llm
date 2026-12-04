"""Build an isolated DB + model in a temp dir once per test session."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_tmp = Path(tempfile.mkdtemp(prefix="lcr_test_"))
os.environ["LCR_DB_PATH"] = str(_tmp / "test.db")
os.environ["LCR_MODEL_DIR"] = str(_tmp / "models")
os.environ["LCR_REPORTS_DIR"] = str(_tmp / "reports")
os.environ["LLM_PROVIDER"] = "none"

import pytest  # noqa: E402

from lcr import config, ingest, train  # noqa: E402
from scripts import make_sample_data  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def built():
    if not config.SAMPLE_CSV.exists():
        make_sample_data.main()
    report = ingest.run(csv=config.SAMPLE_CSV)
    metrics = train.train()
    return {"report": report, "metrics": metrics}
