# AI4BE project instructions

- AI4BE (AI for Built Environments) is the CSE443 / CE471 building energy assignment project.
- Set up Python 3.12 with `bash scripts/setup.sh`.
- Run regression checks with `.venv-ai4be/bin/python -m unittest discover -s tests -v`.
- Exercise a short workflow with `.venv-ai4be/bin/ai4be run --quick`.
- Ask before starting full training. Preserve earlier results and source data when reorganizing.
- Keep group identities in the ignored `config/submission-members.csv` file.
- Keep generated runs, submission files and local environments out of Git.
- Keep the English and Turkish READMEs and architecture docs in sync with behavioral changes.
- Record changes in `CHANGELOG.md` and use Conventional Commits.
- Run the affected checks before handing back changes. Call out blocked checks.
- Use local Git by default. Push, merge or publish only on explicit request.
