# Retrieval and Generation Fairness

Run retrieval and generation fairness experiments on FairWeb (Movie and
Researcher) and TREC Fair Ranking. The pipeline prepares retrieved context,
generates answers, evaluates retrieval and generation, and produces tables and
figures. You can also start from saved answers, evaluation reports, or scores.

```text
Data and rankings → Prepare → Generate answers → Evaluate → Analyze
Saved answers + prepared inputs                 → Evaluate → Analyze
Saved reports or scores                                    → Analyze
```

The repository includes prompts, model settings, target distributions, and
the experiments' answers and results. New experiments write to `outputs/`;
included results are in `results/`.

## Files and code

- [inputs/README.md](inputs/README.md): external data, evaluator setup, and ranking construction.
- [configs/README.md](configs/README.md): editable configurations, defaults, and saved settings.
- [results/README.md](results/README.md): answer format, evaluation reports, scores, and figures.
- [prompts/](src/retrieval_generation_fairness/prompts/): full domain-specific prompts.
- [models.json](src/retrieval_generation_fairness/configs/models.json): available models and weight versions.

Start reading the code at
[pipeline.py](src/retrieval_generation_fairness/pipeline.py) for the workflow,
[configuration.py](src/retrieval_generation_fairness/configuration.py) for
settings, and [evaluation/answers.py](src/retrieval_generation_fairness/evaluation/answers.py)
for saved-answer evaluation. [analysis/](src/retrieval_generation_fairness/analysis/)
collects scores and produces the tables and figures.

## Installation

Use Python 3.11–3.13. Run all commands below from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Run an experiment

### 1. Prepare the data and configuration

Download the benchmark data and retrieval rankings, and compile 
NTCIREVAL 230130. [Input setup](inputs/README.md) lists the sources, 
file formats, and target files to place beside the evaluator.

Copy the example for your domain within `configs/`:

```bash
cp configs/movie.example.json configs/movie.json
```

For the other domains, use `researcher.example.json` or `trec.example.json`.
Edit the copy with your data paths and `domain`, `dataset`, `model`, and `run`.
`model` selects a model from
[models.json](src/retrieval_generation_fairness/configs/models.json); `run`
names the retrieval ranking. The example uses `qwen35_9b`.

Relative data paths start from the configuration's folder. Keeping the copy
in `configs/` makes `../inputs/` point to the repository's `inputs/` directory.
See [configuration options](configs/README.md) for the JSON fields, prompts,
generation settings, and context limits.

### 2. Start the model server

Generation uses vLLM 0.19.1 on a Linux GPU machine. Print the startup command
for the model selected in your configuration:

```bash
python -m retrieval_generation_fairness server-command --model qwen35_9b
```

In a second terminal on the GPU machine, install vLLM in its own environment:

```bash
python -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install 'vllm==0.19.1'
```

Run the printed startup command there and keep the server running at
`http://127.0.0.1:8000/v1`. Model and server settings are described in
[configuration defaults](configs/README.md#defaults-and-prompts).

### 3. Run the pipeline

Back in the project environment:

```bash
python -m retrieval_generation_fairness run \
  --config configs/movie.json --output outputs/movie
```

This prepares the retrieval inputs, generates and saves answers, evaluates
them, and creates the analysis. The output contains:

- `experiments/<dataset>/<domain>/<run>/<model>/`: answers, settings, retrieval input, and the matching `comparison.csv` evaluation table.
- `runs.json` and `reports_manifest.json`: indexes of the answers and evaluation reports.
- `scores/`: fairness (GF) and utility (ERR@10 and iRBU@10) scores collected from those reports.
- `analysis/`: tables, figures, and their data.
- `run.json`: completed stages and output paths.

Use `--stop-after prepare`, `--stop-after inference`, or
`--stop-after evaluation` to finish at an earlier stage. Choose a new output
directory for each run. [Output details](results/README.md#pipeline-outputs)
explain the files written at each stage.

### Reuse prepared retrieval inputs

For experiments using the same ranking and benchmark data, prepare the retrieval
input once:

```bash
python -m retrieval_generation_fairness run \
  --config configs/movie.json --stop-after prepare --output outputs/movie-context
```

Then pass it to inference with `--artifact`:

```bash
python -m retrieval_generation_fairness run \
  --config configs/movie.json \
  --artifact outputs/movie-context/retrieval_artifact.json \
  --output outputs/movie-reused
```

To run another model on those inputs, update `model` and `api_base` in the
configuration and use the same artifact with a new output directory.
The new run records the artifact's location in `runs.json`.

## Continue from saved answers

To evaluate answers generated by an earlier run, pass its saved run list:

```bash
python -m retrieval_generation_fairness run \
  --start answers --manifest outputs/movie/runs.json \
  --output outputs/saved
```

The list connects the answers to their configuration and prepared retrieval
inputs. Evaluation reads those files and uses NTCIREVAL, then writes reports,
scores, tables, and figures to the new output directory.

The included experimental answers (`answers.jsonl.gz`) are indexed in
[results/experiments.csv](results/experiments.csv). To evaluate them, prepare their
retrieval inputs from the corresponding runfiles and benchmark data; see
[evaluate the included answers](results/README.md#evaluate-the-included-answers)
for the commands and [saved-answer batches](results/README.md#saved-answer-batches)
for the run-list format.

## Analyze the included reports

The repository includes 2,030 per-run `comparison.csv` files and a
[dataset/run/model index](results/reports_manifest.json).
Collect GF and utility scores from these reports and generate the tables and
figures with:

```bash
python -m retrieval_generation_fairness run \
  --start scores --reports results/reports_manifest.json \
  --output outputs/from-reports
```

Collected scores appear under `outputs/from-reports/scores/`; tables and
figures appear under `outputs/from-reports/analysis/`. For a new experiment's
reports, use its `reports_manifest.json` in the same command.

## Analyze the included scores

To generate the tables and figures from the collected score files:

```bash
python -m retrieval_generation_fairness run \
  --start scores --scores results/source/fairness_scores.csv.gz \
  --output outputs/paper-scores
```

The command reads GF scores and the `utility_scores.csv.gz` beside them.
New tables and figures appear under `outputs/paper-scores/analysis/`.
[Results](results/README.md#tables-and-figures) describes the paper tables,
main figures, and supplementary GF and utility plots for both citation policies.

## Run a batch

List experiment configurations in `configs/batch.json`, following
[the batch example](configs/README.md#inference-batches), then run:

```bash
python -m retrieval_generation_fairness run \
  --manifest configs/batch.json --output outputs/batch
```

## Construct Oracle and Worst rankings

Use the separate `oracle movie`, `oracle researcher`, or `oracle trec`
commands to construct rankings from the benchmark inputs. The
[Oracle/Worst instructions](inputs/README.md#construct-oracle-and-worst-rankings)
give complete commands for each domain. Set `inputs.runfile_path` in an
experiment configuration to the resulting ranking.
