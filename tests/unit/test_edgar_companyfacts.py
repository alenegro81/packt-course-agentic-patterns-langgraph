"""Unit tests for XBRL company facts (edgar/companyfacts.py) on hand-built payloads.

Adapted from graphrag-benchmark `tests/test_advanced_sub_questions.py` and
`tests/test_advanced_synthesis.py`.
"""

from agentic_patterns.edgar.companyfacts import (
    annual_facts,
    annual_facts_with_equivalents,
    equivalent_concepts,
    fiscal_year_naming_offset,
    search_concepts,
)


def _entry(start, end, val, accn, filed, form="10-K", fy=None, fp="FY"):
    e = {"end": end, "val": val, "accn": accn, "filed": filed, "form": form, "fp": fp, "fy": fy}
    if start:
        e["start"] = start
    return e


FACTS = {
    "entityName": "TEST CO",
    "facts": {"us-gaap": {
        "PaymentsToAcquirePropertyPlantAndEquipment": {
            "label": "Payments to Acquire Property, Plant, and Equipment",
            "description": "The cash outflow associated with the acquisition of long-lived, "
                           "physical assets.",
            "units": {"USD": [
                _entry("2018-07-01", "2019-06-30", 100, "acc-2019", "2019-08-01"),
                _entry("2018-07-01", "2019-06-30", 100, "acc-2020", "2020-07-30"),  # comparative
                _entry("2018-07-01", "2019-06-30", 110, "acc-2021", "2021-07-29"),  # restated
                _entry("2019-07-01", "2020-06-30", 200, "acc-2020", "2020-07-30"),
                _entry("2020-07-01", "2021-06-30", 300, "acc-2021", "2021-07-29"),
                _entry("2020-07-01", "2020-09-30", 70, "acc-q1", "2020-10-25", form="10-Q",
                       fp="Q1"),
                _entry("2020-04-01", "2020-06-30", 60, "acc-2020", "2020-07-30"),  # a quarter
                _entry("2019-07-01", "2020-06-30", 999, "acc-2020a", "2020-09-01",
                       form="10-K/A"),
            ]},
        },
        "CashAndCashEquivalentsAtCarryingValue": {
            "label": "Cash and Cash Equivalents, at Carrying Value", "description": "",
            "units": {"USD": [
                _entry(None, "2020-06-30", 50, "acc-2020", "2020-07-30"),
                _entry(None, "2020-06-30", 50, "acc-q1", "2020-10-25", form="10-Q", fp="Q1"),
            ]},
        },
        "DeferredTaxAssetsCapitalLossCarryforwards": {
            "label": "Deferred Tax Assets, Capital Loss Carryforwards", "description": "",
            "units": {"USD": [_entry(None, "2020-06-30", 5, "acc-2020", "2020-07-30")]},
        },
    }},
}


class TestAnnualFacts:
    def test_values_as_originally_reported_with_restatements(self):
        facts = annual_facts(FACTS, "PaymentsToAcquirePropertyPlantAndEquipment")
        assert [(f.fiscal_year, f.value, f.accession_number) for f in facts] == [
            (2019, 100, "acc-2019"), (2020, 200, "acc-2020"), (2021, 300, "acc-2021")]
        assert facts[0].restated_value == 110 and facts[0].restated_accession == "acc-2021"

    def test_taxonomy_prefix_and_case_are_accepted(self):
        facts = annual_facts(FACTS, "us-gaap:paymentstoacquirepropertyplantandequipment")
        assert [f.fiscal_year for f in facts] == [2019, 2020, 2021]

    def test_instants_and_selected_years(self):
        facts = annual_facts(FACTS, "CashAndCashEquivalentsAtCarryingValue", [2020])
        assert [(f.fiscal_year, f.start, f.value) for f in facts] == [(2020, None, 50)]
        assert annual_facts(FACTS, "NoSuchConcept") == []

    def test_a_comparative_column_does_not_name_the_companys_fiscal_year(self):
        """Microsoft's FY2016 revenue under the ASC 606 concept was first filed in the FY2018
        10-K, and the figure was labelled "the company's fiscal 2018"."""
        concept = "RevenueFromContractWithCustomerExcludingAssessedTax"
        facts = {"facts": {"us-gaap": {concept: {"label": "Revenue", "units": {"USD": [
            _entry("2015-07-01", "2016-06-30", 91, "acc-2018", "2018-08-03", fy=2018),
            _entry("2017-07-01", "2018-06-30", 110, "acc-2018", "2018-08-03", fy=2018),
        ]}}}}}
        by_year = {f.fiscal_year: f for f in annual_facts(facts, concept)}
        assert by_year[2016].company_fiscal_year is None
        assert by_year[2018].company_fiscal_year == 2018


class TestEquivalents:
    def test_equivalent_concepts_fill_missing_years(self):
        concept = "RevenueFromContractWithCustomerExcludingAssessedTax"
        facts = {"facts": {"us-gaap": {
            concept: {"label": "Revenue", "units": {"USD": [
                _entry("2018-02-01", "2019-01-31", 500, "a19", "2019-03-20")]}},
            "SalesRevenueNet": {"label": "Net sales", "units": {"USD": [
                _entry("2017-01-30", "2018-01-28", 400, "a18", "2018-03-20"),
                _entry("2018-02-01", "2019-01-31", 499, "a19", "2019-03-20")]}},
        }}}
        found = annual_facts_with_equivalents(facts, concept)
        assert [(f.fiscal_year, f.concept) for f in found] == [
            (2018, "SalesRevenueNet"), (2019, concept)]

    def test_equivalent_concepts_lookup(self):
        others = equivalent_concepts("us-gaap:PaymentsToAcquirePropertyPlantAndEquipment")
        assert "PaymentsToAcquireProductiveAssets" in others
        assert equivalent_concepts("NoSuchConcept") == []

    def test_ifrs_concepts_are_equivalents(self):
        facts = {"facts": {"ifrs-full": {"Revenue": {"label": "Revenue", "units": {"USD": [
            _entry("2023-01-01", "2023-12-31", 7392, "g23", "2024-04-29", form="20-F")]}}}}}
        found = annual_facts_with_equivalents(
            facts, "RevenueFromContractWithCustomerExcludingAssessedTax"
        )
        assert [(f.fiscal_year, f.taxonomy, f.concept, f.form) for f in found] == [
            (2023, "ifrs-full", "Revenue", "20-F")]


def test_search_uses_synonyms():
    found = search_concepts(FACTS, "capex", 2)
    assert found[0].name == "PaymentsToAcquirePropertyPlantAndEquipment"
    assert found[0].annual_values == 3


def test_fiscal_year_naming_offset():
    def fact(end, fy, accn, start):
        return {"start": start, "end": end, "val": 1, "accn": accn, "fy": fy, "fp": "FY",
                "form": "10-K", "filed": end[:4] + "-03-20"}

    # Home Depot style: the year ending 2025-02-02 is its fiscal 2024
    facts = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
        fact("2024-01-28", 2023, "a1", "2023-01-30"),
        fact("2025-02-02", 2024, "a2", "2024-01-29"),
        fact("2024-01-28", 2024, "a2", "2023-01-30"),  # comparative in the later filing
    ]}}}}}
    assert fiscal_year_naming_offset(facts) == 1
    assert fiscal_year_naming_offset({"facts": {}}) is None


def test_annual_facts_named_as_the_company_does():
    def fact(end, start, val):
        return {"start": start, "end": end, "val": val, "accn": f"a-{end}", "fy": 0, "fp": "FY",
                "form": "10-K", "filed": end[:4] + "-03-20"}

    facts = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
        fact("2024-01-28", "2023-01-30", 15.1),
        fact("2025-02-02", "2024-01-29", 14.8),
    ]}}}}}
    assert [f.fiscal_year for f in annual_facts(facts, "NetIncomeLoss")] == [2024, 2025]
    named = annual_facts(facts, "NetIncomeLoss", fiscal_years=[2024], naming_offset=1)
    assert [(f.fiscal_year, f.value) for f in named] == [(2024, 14.8)]
