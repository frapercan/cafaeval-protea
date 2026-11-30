# Contributing to cafaeval-protea

cafaeval-protea is a modified fork of CAFA-evaluator-PK, the evaluator with which PROTEA
(PROtein functional Embedding-based Annotation) scores every method. PROTEA is the open
science platform of a doctoral thesis on protein function prediction. Bug reports,
questions and pull requests are welcome.

## Before you start

- Ask questions and report bugs in [issues](https://github.com/frapercan/cafaeval-protea/issues).
- Report security problems privately, as [SECURITY.md](SECURITY.md) explains.
- Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).
- For a change larger than a fix, open an issue first, so that the design is agreed before
  the code is written.

## Branches

`develop` is the development branch and `main` holds released versions. Branch from
`develop`, name the branch by what it does (`feat/...`, `fix/...`, `docs/...`,
`chore/...`) and open the pull request against `develop`.

## Pull requests

- Open every pull request as a **draft**, and mark it ready for review only when it is
  complete and its checks pass. The maintainer merges pull requests.
- One purpose per pull request. Its description says why the change is made and how it
  was checked.
- Commit messages and descriptions are written in English and carry no attribution
  lines added by coding assistants (co-author trailers, session links, "generated with"
  footers); the `coauthor-guard` check fails a pull request that carries one.

## Local checks

Run what the continuous integration runs before you push:

```sh
python -m pip install -e '.[fast,dev,test,docs]'
ruff check .
mypy
pytest tests -q
CAFAEVAL_PARITY_PHASE=B pytest tests/diff -q
python -m sphinx -b html -W --keep-going docs docs/_build/html
```

## Writing

- English, with plain punctuation: no em-dashes, no typographic quotes.
- Descriptive names rather than acronyms. One concept keeps one name in code,
  documentation and data; the project's names are recorded in the
  [semantic model](https://github.com/frapercan/protein-function-prediction-semantic-model).

## Scoring semantics

A change that alters what the evaluator computes needs parity evidence against the
unmodified upstream (the harness under `tests/diff`). Credit for the scoring logic stays
with the upstream authors; see [NOTICE](NOTICE) and [CITATION.cff](CITATION.cff).

## Licence

This fork is distributed under the GNU General Public License, version 3 or later
([LICENCE.md](LICENCE.md)), as its upstream is; [NOTICE](NOTICE) records the attribution
chain. By contributing you agree that your contribution is distributed under the same
licence.
