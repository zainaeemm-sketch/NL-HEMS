# Uploading the revision-2 code to GitHub (zainaeemm-sketch/NL-HEMS)

Replace these existing files (whole-file replacement):

* `app.py` - window read-back in the clarification gate (new text box "Confirmed comfort window").
* `src/optimizer.py` - end-of-day battery condition (`SoC_terminal_min_frac`, on by default),
  switching indicator from `y_init`, lower bound rounded up, energy cost in EUR in the output.
* `src/parsers.py` - medical fail-safe in `LLMParser.parse` (LLM or rules sets the flag).
* `README.md` - new "Reproducing the paper results" section and limitations.

Add this new folder as it is:

* `experiments/` - scripts E1-E6, `paper_statistics.py`, figure scripts, the archived parser
  predictions (`data/`), the run records (`results/`, including `logs/`), `README.md`,
  `RUN_LOG.md` and `MANIFEST.sha256`.

Nothing else changes. No API keys are in any of these files; the LLM key stays in the
Streamlit secrets. After uploading, the Streamlit app redeploys from `app.py`; check that the
Single Command page shows the read-back question for a request with an evening window.

To check that the uploaded files are identical to the ones used for the paper, run from the
repository root:

    sha256sum -c experiments/MANIFEST.sha256
