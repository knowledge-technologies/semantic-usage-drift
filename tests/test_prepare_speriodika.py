import importlib.util
from pathlib import Path

import pyarrow.parquet as pq

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts/prepare_speriodika.py"
SPEC = importlib.util.spec_from_file_location("prepare_speriodika", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)

XML = """<TEI>
<text id="T1" source="https://dlib.si/T1/" publisher="Ljudska tiskarna" title="Slovenec" \
periodical="Slovenec (1873)" issue="187" volume="12" date="1884-08-14" year="1884">
<p id="T1.1.1" quality="good" image="T1-0.jpg">
<s id="T1.1.1.1">
Revni\trevni-p\tP
ljudje\tčlovek-s\tS
<name type="ORG">
Telji\tTelji-s\tS
</name>
<g/>
.\t.-u\tU\tPUNCT\t
</s>
<s id="T1.1.1.2">
A\ta-v\tV
&amp;\t&amp;-u\tU
B\tb-s\tS
<g/>
!\t!-u\tU\tPUNCT\t
</s>
</p>
<p id="T1.1.2" quality="low" image="T1-0.jpg">
<s id="T1.1.2.1">
šum\tšum-s\tS
</s>
</p>
<p id="T1.1.3" quality="good" image="T1-1.jpg">
</p>
</text>
<text id="T2" source="https://dlib.si/T2/" publisher="P2" title="Novice" \
periodical="Novice (1843)" issue="1" volume="1" date="1843-01-04" year="1843">
<p id="T2.1.1" quality="good" image="T2-0.jpg">
<s id="T2.1.1.1">
(\t(-u\tU
<g/>
beda\tbeda-s\tS
<g/>
)\t)-u\tU
</s>
</p>
</text>
</TEI>
"""


def test_good_paragraphs_become_documents_with_issue_metadata(tmp_path: Path) -> None:
    output = tmp_path / "speriodika.parquet"
    rows = prepare.write_parquet(prepare.iter_paragraphs(iter(XML.splitlines(True))), output)

    assert rows == 2
    table = pq.read_table(output).to_pylist()
    assert [row["id"] for row in table] == ["T1.1.1", "T2.1.1"]
    assert table[0]["text"] == "Revni ljudje Telji. A & B!"
    assert table[1]["text"] == "(beda)"
    assert table[0]["issue_id"] == "T1"
    assert table[0]["periodical"] == "Slovenec (1873)"
    assert table[0]["date"] == "1884-08-14"
    assert table[0]["year"] == "1884"
    assert table[0]["image"] == "T1-0.jpg"
    assert table[1]["source"] == "https://dlib.si/T2/"
