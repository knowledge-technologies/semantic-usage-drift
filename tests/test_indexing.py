import subprocess
import sys


def test_indexing_import_does_not_load_embedding_dependencies() -> None:
    subprocess.run(
        [sys.executable, "-c", """
import sys
from tracecc.indexing import run_occurrence_indexing_pipeline

for module in ('tracecc.occurrence_pipeline', 'tracecc.embeddings', 'torch', 'transformers'):
    assert module not in sys.modules, f'indexing imported {module}'
"""],
        check=True,
        capture_output=True,
        text=True,
    )
