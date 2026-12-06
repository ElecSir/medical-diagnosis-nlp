from pathlib import Path

from src.data.xml_parser import parse_xml

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<ClinicalDocument xmlns="urn:hl7-org:v3"
 xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <effectiveTime value="20230102"/>
  <component><structuredBody><component><section>
    <title>ДИАГНОЗЫ ПАЦИЕНТА</title>
    <text><table><tbody><tr><td>J44.8</td><td>Основное заболевание</td></tr></tbody></table></text>
    <entry><act>
      <code code="3" displayName="Заключительный клинический диагноз"/>
      <entryRelationship><observation>
        <code code="1" displayName="Основное заболевание"/>
        <text>ХОБЛ, фаза обострения.</text>
        <value code="J44.8" displayName="Другая уточненная хроническая обструктивная легочная болезнь" xsi:type="CD"/>
      </observation></entryRelationship>
    </act></entry>
  </section></component>
  <component><section>
    <title>ПОКАЗАТЕЛИ ЖИЗНЕДЕЯТЕЛЬНОСТИ</title>
    <text>SpO2 93%.</text>
    <entry><observation>
      <code code="spo2" displayName="Насыщение крови кислородом"/>
      <effectiveTime value="20230316"/>
      <value value="93" unit="%"/>
    </observation></entry>
  </section></component>
  </structuredBody></component>
</ClinicalDocument>
"""


def test_extracts_primary_diagnosis_and_header_date(tmp_path: Path):
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(SAMPLE_XML, encoding="utf-8")

    result = parse_xml(xml_path, document_index=1)

    assert result["document_id"] == "doc_000001"
    assert result["document_date"] == "20230102"
    assert result["diagnosis"]["code"] == "J44.8"
    assert result["diagnosis"]["name"].startswith("Другая уточненная")
    assert result["diagnosis"]["table_code_conflict"] is False
    assert result["sections"][0]["is_target_only"] is True
    assert result["sections"][1]["is_target_only"] is False


def test_extracts_structured_measurement_with_date_and_unit(tmp_path: Path):
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(SAMPLE_XML, encoding="utf-8")

    result = parse_xml(xml_path)

    vitals = result["sections"][1]["observations"][0]
    assert vitals["name"] == "Насыщение крови кислородом"
    assert vitals["effective_time"]["value"] == "20230316"
    assert vitals["values"][0]["value"] == "93"
    assert vitals["values"][0]["unit"] == "%"


def test_does_not_extract_patient_identity_fields(tmp_path: Path):
    xml_path = tmp_path / "sample.xml"
    xml_path.write_text(SAMPLE_XML, encoding="utf-8")

    result = parse_xml(xml_path)

    serialized = str(result).lower()
    assert "patient" not in serialized
    assert "birthtime" not in serialized
    assert "email" not in serialized
