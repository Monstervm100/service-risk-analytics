# Service Risk Analytics - Organized Project Map

Everything that was built is sorted into the folders below by **what it does**
(not by phase number). Read top to bottom; the numbering is the natural order
the project runs in. If you are looking for something, this is the index.

| Folder | What lives here | Plain-English purpose |
|---|---|---|
| `01_shared_used_everywhere` | `config.py`, `pyproject.toml`, `gitignore.txt`, `launch.json` | Settings + paths + project config used by **every** other part. Start here to change file locations, the random seed, or how the app is launched. |
| `02_data_generation` | `entities.py`, `generator.py` | Invents the fake company (teams, services, releases, defects, incidents). No real data is ever used. |
| `03_knowledge_graph` | `builder.py`, `queries.py` | Turns that fake data into a network/graph and answers questions about it (fan-in, blast radius, defect density, etc.). |
| `04_machine_learning` | `features.py`, `train.py`, `evaluate.py` | The AI part. Builds features, trains Random Forest + XGBoost, and measures how well they predict incidents. |
| `05_backend_api` | `main.py`, `schemas.py`, `state.py` | The server (FastAPI). Loads the model + graph and serves risk scores over web addresses. |
| `06_website_dashboard` | `index.html`, `styles.css`, `app.js` | The website you see in the browser. Dark theme, single green accent, interactive graph + risk heatmap. |
| `07_optional_extra_views` | `graph_render.py`, `dashboard.py` | Optional extras: a standalone HTML graph export and a Streamlit version of the dashboard. Not required. |
| `08_run_these_scripts` | `generate_dataset.py`, `build_graph.py`, `run_all.py` | The commands you actually run. `run_all.py` does the whole pipeline in one go. |
| `09_automated_tests` | `conftest.py`, `test_*.py` | Automated checks (23 tests) that prove each part works. |
| `10_generated_datasets` | `*.csv`, `features.csv` | The actual fake dataset that got produced, plus the feature table fed to the AI. |
| `11_trained_models` | `RandomForest.joblib`, `XGBoost.joblib`, `metrics.json` | The saved, trained AI models and their scores. |
| `12_documentation_research` | `paper.md`, `benchmark_results.md`, `feature_importance.png`, `WEEK_PLAN.md` | The research paper, the results tables, the importance chart, and the build plan. |

## The flow, in one line

`02 data` -> `03 graph` -> `04 machine learning` -> `05 backend` + `06 website`,
with `01 shared` used by all of them, `08 scripts` to run it, `09 tests` to
check it, `10/11` holding what it produced, and `12` writing it up.

## Important note (read this)

This is a **browsable, organized snapshot** - everything is laid out for clarity,
not to be run as-is. The original code was a connected Python package, so the
files here reference each other by their old locations. To actually **run** the
project again (dashboard, training, etc.), ask and it can be reassembled into a
runnable layout in minutes - all the source is intact, just rearranged for
reading.

The plain inputs you started with (the spec docs and the zip) are in the
sibling `1_original_inputs` folder.
