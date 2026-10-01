# Answers and results

This directory contains the saved model answers and results from the experiments.
You can regenerate the figures from scores, rebuild the scores from evaluation
reports, or evaluate the saved answers again.

Run all commands from the repository root. Use a new output directory for each run.

| Location | Contents |
| --- | --- |
| [experiments/](experiments/) and [experiments.csv](experiments.csv) | 2,030 experiments, each with its answers, evaluation table, and evaluation settings. The CSV lists their dataset, domain, retrieval run, model, and file paths. |
| [runs.json](runs.json) and [configs/](configs/) | File paths and settings for evaluating the included answers. |
| [source/](source/) | Scores collected from the reports: `fairness_scores.csv.gz` and `utility_scores.csv.gz`. |
| [paper/](paper/) | Four main figures, three paper tables, and eight analysis CSVs. |
| [supplement/](supplement/) | Fairness and utility bar charts, run-ranking plots, and their data. |

## Find an experiment

Answers and evaluation results are stored together:

```text
experiments/
  FairWeb-1/
    Movie/<run>/<model>/
      answers.jsonl.gz
      comparison.csv
      evaluation_manifest.json
    Researcher/<run>/<model>/...
  FairWeb-2/
    Movie/<run>/<model>/...
    Researcher/<run>/<model>/...
  TREC21/TREC/<run>/<model>/...
  TREC22/TREC/<run>/<model>/...
```

`answers.jsonl.gz` contains the model's responses; `comparison.csv` contains the
scores for those same topics. `evaluation_manifest.json` records the topic
list and evaluation settings. The 2,030 answer files contain 52,850 responses.

## Generate tables and figures

### From the included scores

Use this command to regenerate the tables and figures:

```bash
python -m retrieval_generation_fairness run \
  --start scores --scores results/source/fairness_scores.csv.gz \
  --output outputs/paper-scores
```

It reads `fairness_scores.csv.gz` for GF and `utility_scores.csv.gz` in the same
folder for ERR@10 and iRBU@10. The tables, figures, and analysis data are written
to `outputs/paper-scores/analysis/`.

### From the per-run evaluation reports

Use this command to rebuild the score files from the reports, then generate
the same tables and figures:

```bash
python -m retrieval_generation_fairness run \
  --start scores --reports results/reports_manifest.json \
  --output outputs/from-reports
```

[reports_manifest.json](reports_manifest.json) lists the locations
of the 2,030 `comparison.csv` reports and identifies their datasets, retrieval
runs, and models. Evaluation creates this index automatically.

The command writes both compressed score files to `outputs/from-reports/scores/`
and the tables and figures to `outputs/from-reports/analysis/`.

## Evaluate the included answers

This example evaluates one Movie retrieval run with one model. Each answer
file contains that combination's responses across its topics.

Choose a row in [experiments.csv](experiments.csv). Copy the
[Movie example configuration](../configs/movie.example.json) to
`configs/movie.json`, then set:

- `dataset`, `model`, `run`, `cohort`, and `construction` to the values in that row.
- `inputs` to the corresponding runfile, benchmark files, and NTCIREVAL, following [input setup](../inputs/README.md).

The preparation stage reads the configured queries, runfile, corpus, and
annotations and creates `retrieval_artifact.json`. This file holds the ranked
documents and annotations needed to evaluate the answers. These large generated
files are not included in the package. Prepare the matching artifact with:

```bash
python -m retrieval_generation_fairness run \
  --config configs/movie.json --stop-after prepare --output outputs/movie-context
```

Next, evaluate the saved answers using that artifact. Replace
`path/to/answers.jsonl.gz` with `results/` followed by the row's `answer_file` value:

```bash
python -m retrieval_generation_fairness run \
  --start answers --config configs/movie.json \
  --answers path/to/answers.jsonl.gz \
  --artifact outputs/movie-context/retrieval_artifact.json \
  --output outputs/movie-answers
```

This writes evaluation reports, collected scores, and figures under
`outputs/movie-answers/`. For Researcher or TREC, use the corresponding domain
configuration and data in the same two commands.

## Saved-answer batches

A `runs.json` file lists one or more experiments to evaluate. Each entry gives
the answer file, matching retrieval artifact, configuration, dataset, retrieval
run, and model. Paths are relative to the folder containing `runs.json`.

### Answers from your own experiments

When the pipeline generates answers, it also saves `runs.json` in
the output directory. To re-evaluate all entries from a run saved under
`outputs/movie/`, use:

```bash
python -m retrieval_generation_fairness run \
  --start answers --manifest outputs/movie/runs.json \
  --output outputs/saved
```

New evaluation reports, scores, tables, and figures are written under `outputs/saved/`.

### Create your own run list

To combine answer files from different runs, or use newly prepared artifacts,
save a list such as `configs/saved-runs.json`:

```json
{
  "schema_version": 1,
  "runs": [
    {
      "id": "movie-qwen35",
      "config": "movie.json",
      "results": "../outputs/movie/experiments/FairWeb-1/Movie/my-retrieval-run/qwen35_9b/answers.jsonl",
      "retrieval_artifact": "../outputs/movie-context/retrieval_artifact.json",
      "metadata": {
        "dataset": "FairWeb-1",
        "topic_type": "Movie",
        "model": "qwen35_9b",
        "run": "my-retrieval-run",
        "cohort": "participant",
        "construction": ""
      }
    }
  ]
}
```

Replace the paths and labels with those for your experiment. `results` is the
path to its answer file. All three file paths start from this list's folder.
`metadata` supplies the experiment labels used in output folders and analysis;
`topic_type` is `Movie`, `Researcher`, or `TREC`.
Add an entry for each answer file, with a different `id` for each entry.

```bash
python -m retrieval_generation_fairness run \
  --start answers --manifest configs/saved-runs.json --output outputs/custom-answers
```

### Evaluate completed runs from an interrupted batch

A batch updates `completed_runs.json` in its output directory after each
finished run. To evaluate the answers completed before an interruption:

```bash
python -m retrieval_generation_fairness run \
  --start answers --manifest outputs/batch/completed_runs.json \
  --output outputs/batch-completed
```

### Included experimental answers

The repository's [results/runs.json](runs.json) lists the original experiments.
Set each `retrieval_artifact` path to the matching prepared file, relative to
`results/`. Once [NTCIREVAL is set up](../inputs/README.md#targets-and-evaluator),
evaluate the list with:

```bash
python -m retrieval_generation_fairness run \
  --start answers --manifest results/runs.json --output outputs/paper-answers
```

`runs.json` lists the inputs to evaluation. After evaluation, the program writes
`reports_manifest.json`, which lists the resulting reports for score
collection and plotting.

## Tables and figures

[paper/](paper/) contains Figures 1–4 and these tables:

- [Table 1](paper/tables/table1_datasets.csv): dataset statistics.
- [Table 3](paper/tables/table3_rq1_setting_results.csv): retrieval-to-generation score transfer.
- [Table 4](paper/tables/table4_rq2_participant_ordering.csv): participant-run ordering.

The tables' `paper_display` column contains the values formatted for the paper.
Main figures and tables use `include_wrong_citation`.

[supplement/](supplement/) has separate folders for the two citation policies:

- `include_wrong_citation`: score identified items by topic relevance, including items with incorrect citations.
- `exclude_wrong_citation`: items without supporting citations keep their rank and count as non-relevant.

Each policy folder contains `fairness/` for GF and `utility/` for ERR@10 and
iRBU@10. Each has `data/` and `figures/` folders. Every figure states its metric
and citation policy.

## Answer files

The included answers use gzip-compressed JSONL, which the pipeline reads directly;
each line is a JSON record for one topic response.
Files are stored as `experiments/<dataset>/<domain>/<run>/<model>/answers.jsonl.gz`.
The paths in [experiments.csv](experiments.csv) are relative to `results/`.

Each record contains:

- `task_id` and `topic_id`: generation-task and benchmark-topic identifiers.
- `generation_prompt` and `generation_input`: the topic prompt and formatted model input.
- `answer`: the model's recorded response.
- `citations` and `retrieved_chunk_ids`: citation identifiers and the ordered IDs of the retrieved documents and supplementary context.

## Pipeline outputs

A full run creates the following folders under the directory given by `--output`:

| Directory | Contents |
| --- | --- |
| `experiments/<dataset>/<domain>/<run>/<model>/` | `answers.jsonl` or `answers.jsonl.gz`, `comparison.csv`, `config.json`, and `evaluation_manifest.json`. Inputs prepared during inference are saved as `retrieval_artifact.json`; detailed evaluator outputs are under `evaluation/` inside the experiment. |
| `scores/` | `fairness_scores.csv.gz` and `utility_scores.csv.gz`, collected from the reports. |
| `analysis/` | Tables, figures, analysis data, and supplementary results. |

The output root contains `runs.json` for answers and `reports_manifest.json`
for evaluation tables. Starting from saved answers copies them unchanged into
the new experiment folders and writes new evaluation results, `scores/`, and `analysis/`.
Starting from reports writes `scores/` and `analysis/`; starting from scores
writes `analysis/`.

`run.json` records completed stages and output paths. With `--stop-after prepare`,
the artifact is saved directly as `<output>/retrieval_artifact.json`.
Paths in saved configurations and file lists are relative to their own folder.

## Inspect evaluation details

After running evaluation, start with `comparison.csv` in each experiment folder
for the topic scores. Detailed files are under `evaluation/fairweb_movie/`,
`evaluation/fairweb_researcher/`, or `evaluation/trec_fair_ranking/` in that same
folder:

| File | What to inspect |
| --- | --- |
| `generation_movie_answers.jsonl`, `generation_researcher_answers.jsonl`, or `generation_article_answers.jsonl` | The parsed ranked answers, relevance and citation information for both citation policies. |
| `aggregate_summary.csv` and `summary.md` | Mean scores across topics, grouped by stage and metric. |
| `ntcir_inputs/` | The rankings, relevance judgments, and group memberships passed to NTCIREVAL. |
| `*.GFRnev` | NTCIREVAL's original score output for each stage and attribute. |
| `retrieval_input_audit.csv` (TREC) | The retrieved documents and their relevance and group labels. |
| `retrieval_generation_gfr_comparison.csv` (TREC) | Retrieval and generation scores side by side, with `delta` = generation minus retrieval for each topic, attribute, and metric. |
| `retrieval_gfr_topic_metrics.csv` and `generation_gfr_topic_metrics.csv` (TREC) | The topic scores separated by stage. |
