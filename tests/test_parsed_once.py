"""Parsing once for several calls changes nothing a call returns.

``cafa_eval`` parses the OBO file, the information accretion and every
prediction file on each call. A caller that scores one prediction set under
several settings (no knowledge, limited knowledge, partial knowledge) can now
parse the ontology once (``parse_ontology``, passed as ``ontology=``) and read
each prediction file once (``prediction_columns=``, a dict it owns). These tests
hold that path to the one that parses afresh: the curve, the best tables and
every per-protein array the sink records are identical, call after call on one
parse, and the parse is left as it was.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

import cafaeval.parser as parser
from bench.corpus import ALL_SPECS, build_corpus
from cafaeval.evaluation import PerProteinSink, cafa_eval
from cafaeval.parser import obo_parser, parse_ontology, update_toi

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "example"


@pytest.fixture(scope="module", params=[spec.name for spec in ALL_SPECS])
def corpus(request, tmp_path_factory):
    spec = next(s for s in ALL_SPECS if s.name == request.param)
    return build_corpus(spec, tmp_path_factory.mktemp("corpora"))


def _evaluate(obo, pred_dir, gt, **kwargs):
    sink = PerProteinSink()
    curve, best = cafa_eval(str(obo), str(pred_dir), str(gt), n_cpu=1, per_protein_sink=sink, **kwargs)
    return curve, best, sink


def _same_value(a, b, where):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray), where
        assert a.dtype == b.dtype and a.shape == b.shape, where
        assert a.tobytes() == b.tobytes(), where
    else:
        assert a == b, where


def _assert_identical(fresh, shared):
    """The curve, the best tables and the sink, to the byte."""
    curve_a, best_a, sink_a = fresh
    curve_b, best_b, sink_b = shared
    pd.testing.assert_frame_equal(curve_a, curve_b, check_exact=True)
    assert curve_a.to_csv() == curve_b.to_csv()
    assert list(best_a) == list(best_b)
    for metric in best_a:
        pd.testing.assert_frame_equal(best_a[metric], best_b[metric], check_exact=True)
        assert best_a[metric].to_csv() == best_b[metric].to_csv()
    assert len(sink_a.records) == len(sink_b.records)
    for i, (record_a, record_b) in enumerate(zip(sink_a.records, sink_b.records)):
        assert list(record_a) == list(record_b)
        for key in record_a:
            _same_value(record_a[key], record_b[key], f"sink record {i}, {key}")


def _snapshot(parsed):
    """What a call could change in the parse: each graph's attributes and its terms of interest."""
    return {
        ns: (sorted(vars(graph)), np.array(graph.toi, copy=True),
             None if graph.toi_ia is None else np.array(graph.toi_ia, copy=True))
        for ns, graph in parsed.graphs.items()
    }


def _assert_unchanged(before, parsed):
    after = _snapshot(parsed)
    assert list(before) == list(after)
    for ns in before:
        keys_a, toi_a, toi_ia_a = before[ns]
        keys_b, toi_b, toi_ia_b = after[ns]
        assert keys_a == keys_b, ns
        _same_value(toi_a, toi_b, f"{ns} toi")
        if toi_ia_a is None:
            assert toi_ia_b is None, ns
        else:
            _same_value(toi_ia_a, toi_ia_b, f"{ns} toi_ia")


class TestOneParseServesEveryCall:
    @pytest.mark.parametrize("prop", ["max", "fill"])
    def test_the_settings_of_a_frame_on_one_parse(self, corpus, prop):
        """Three settings in turn, as a caller scores them, on one parse and one read."""
        frame = {"ia": str(corpus.ia_path), "no_orphans": True}
        options = {**frame, "prop": prop, "norm": "cafa", "toi_file": str(corpus.toi_path)}
        parsed = parse_ontology(str(corpus.obo_path), **frame)
        before = _snapshot(parsed)
        reads: dict = {}
        settings = [
            (corpus.gt_path, None),
            (corpus.gt_path, str(corpus.exclude_path)),
            (corpus.exclude_path, None),
            (corpus.gt_path, None),
        ]
        for gt, exclude in settings:
            fresh = _evaluate(corpus.obo_path, corpus.pred_dir, gt, exclude=exclude, **options)
            shared = _evaluate(
                corpus.obo_path, corpus.pred_dir, gt, exclude=exclude,
                ontology=parsed, prediction_columns=reads, **options,
            )
            _assert_identical(fresh, shared)
        _assert_unchanged(before, parsed)
        assert len(reads) == 1

    def test_without_information_accretion_or_terms_of_interest(self, corpus):
        parsed = parse_ontology(str(corpus.obo_path), no_orphans=False)
        before = _snapshot(parsed)
        reads: dict = {}
        for exclude in (str(corpus.exclude_path), None):
            fresh = _evaluate(corpus.obo_path, corpus.pred_dir, corpus.gt_path, exclude=exclude)
            shared = _evaluate(
                corpus.obo_path, corpus.pred_dir, corpus.gt_path, exclude=exclude,
                ontology=parsed, prediction_columns=reads,
            )
            _assert_identical(fresh, shared)
        _assert_unchanged(before, parsed)

    def test_the_example_with_alternative_ids_and_two_prediction_files(self):
        """GO terms with alternative ids, two truths, known terms, two files in the folder."""
        obo, preds, toi = EXAMPLE / "go-sample.obo", EXAMPLE / "predictions", EXAMPLE / "toi.tsv"
        parsed = parse_ontology(str(obo), no_orphans=True)
        before = _snapshot(parsed)
        reads: dict = {}
        settings = [
            (EXAMPLE / "ground_truth_limited.tsv", None),
            (EXAMPLE / "ground_truth_partial.tsv", str(EXAMPLE / "known_t0.tsv")),
            (EXAMPLE / "ground_truth_limited.tsv", None),
        ]
        for gt, exclude in settings:
            options = {"no_orphans": True, "prop": "fill", "toi_file": str(toi), "exclude": exclude}
            fresh = _evaluate(obo, preds, gt, **options)
            shared = _evaluate(obo, preds, gt, ontology=parsed, prediction_columns=reads, **options)
            _assert_identical(fresh, shared)
        _assert_unchanged(before, parsed)
        assert len(reads) == 2


class TestEachPredictionFileIsReadOnce:
    def test_one_read_per_file_across_calls(self, corpus, monkeypatch):
        calls: list[str] = []
        read = parser.read_prediction_columns

        def counted(pred_file):
            calls.append(pred_file)
            return read(pred_file)

        monkeypatch.setattr(parser, "read_prediction_columns", counted)
        parsed = parse_ontology(str(corpus.obo_path), ia=str(corpus.ia_path), no_orphans=True)
        reads: dict = {}
        for exclude in (None, str(corpus.exclude_path), None):
            _evaluate(
                corpus.obo_path, corpus.pred_dir, corpus.gt_path, ia=str(corpus.ia_path),
                no_orphans=True, prop="fill", exclude=exclude, ontology=parsed,
                prediction_columns=reads,
            )
        assert len(calls) == 1
        assert list(reads) == calls

    def test_a_capped_parse_reads_the_file_line_by_line_as_before(self, corpus):
        reads: dict = {}
        options = {"no_orphans": True, "prop": "max", "max_terms": 5}
        fresh = _evaluate(corpus.obo_path, corpus.pred_dir, corpus.gt_path, **options)
        shared = _evaluate(
            corpus.obo_path, corpus.pred_dir, corpus.gt_path, prediction_columns=reads, **options
        )
        _assert_identical(fresh, shared)
        assert reads == {}


class TestTheParseIsTheOneTheCallWouldMake:
    def test_the_terms_of_interest_are_those_a_fresh_parse_gets(self, corpus):
        parsed = parse_ontology(str(corpus.obo_path), ia=str(corpus.ia_path), no_orphans=True)
        fresh = update_toi(
            obo_parser(str(corpus.obo_path), ("is_a", "part_of"), str(corpus.ia_path), False),
            str(corpus.toi_path),
        )
        for _ in range(2):
            copies = parsed.graphs_for_call(str(corpus.toi_path))
            for ns, graph in fresh.items():
                _same_value(graph.toi, copies[ns].toi, f"{ns} toi")
                _same_value(graph.toi_ia, copies[ns].toi_ia, f"{ns} toi_ia")

    @pytest.mark.parametrize(
        "call",
        [
            {"ia": None, "no_orphans": True},
            {"ia": "ia", "no_orphans": False},
            {"ia": "ia", "no_orphans": True, "obo": "other.obo"},
        ],
        ids=["another-ia", "another-orphan-rule", "another-obo"],
    )
    def test_a_parse_of_other_arguments_is_refused(self, corpus, call):
        parsed = parse_ontology(str(corpus.obo_path), ia=str(corpus.ia_path), no_orphans=True)
        obo = call.get("obo", str(corpus.obo_path))
        ia = str(corpus.ia_path) if call["ia"] == "ia" else call["ia"]
        with pytest.raises(ValueError, match="parsed from"):
            cafa_eval(obo, str(corpus.pred_dir), str(corpus.gt_path), ia=ia,
                      no_orphans=call["no_orphans"], ontology=parsed)
