# Configurations

Copy an example within this directory and edit it for your experiment.
Run all commands in this document from the repository root.

```bash
cp configs/movie.example.json configs/movie.json
```

The domain examples are [Movie](movie.example.json),
[Researcher](researcher.example.json), and [TREC](trec.example.json).
Use `model` to select a model ID from
[models.json](../src/retrieval_generation_fairness/configs/models.json).

## Experiment configuration

The Movie example contains:

```json
{
  "domain": "movie",
  "dataset": "FairWeb-1",
  "model": "qwen35_9b",
  "run": "my-retrieval-run",
  "inputs": {
    "runfile_path": "../inputs/external/movie/runfile.txt",
    "queries_path": "../inputs/external/movie/queries.jsonl",
    "relevance_path": "../inputs/annotations/fairweb1/movie.relevant.csv",
    "html_root": "../inputs/external/movie/html",
    "movie_index_path": "../inputs/external/movie/movie-index.csv",
    "movie_wiki_root": "../inputs/external/movie/wiki",
    "ntcir_dir": "../inputs/tools/NTCIREVAL"
  },
  "top_k": 10,
  "cutoff": 10,
  "api_base": "http://127.0.0.1:8000/v1",
  "generation": {
    "max_new_tokens": 512,
    "temperature": 0.0
  }
}
```

| Field | Meaning |
| --- | --- |
| `domain` | `movie`, `researcher`, or `trec`; selects the data reader, prompts, and evaluator. |
| `dataset` | Dataset label used to group results, such as `FairWeb-1`. |
| `model` | Model ID selecting the model settings and labeling the results. |
| `run` | Name of the retrieval ranking. |
| `inputs` | Data and evaluator paths; see [domain inputs](../inputs/README.md#domain-inputs). |
| `top_k` | Number of retrieved documents used to prepare each model input. |
| `cutoff` | Rank at which scores are evaluated. |
| `api_base` | Address of the vLLM server. |
| `generation` | Token limit, temperature, and optional client settings described below. |
| `context` | Optional text-length and context-processing settings. |
| `cohort` | Ranking category: `participant` (default), `oracle`, or `worst`. |
| `construction` | Name of the Oracle/Worst construction method; empty for participant rankings. |

A runfile lists retrieved documents in rank order for each query. The other
Movie inputs provide query text, relevance and entity annotations, web pages,
and Wiki text. Set `ntcir_dir` to the directory containing `ntcir_eval` and
the supplied FairWeb target files; see
[targets and evaluator](../inputs/README.md#targets-and-evaluator).

Relative input paths start from the configuration's folder. In these examples,
`../inputs/` points to the repository's `inputs/` directory, and the TREC
`targets/` paths point to [targets/](targets/) here. Absolute paths also work.

## Defaults and prompts

[models.json](../src/retrieval_generation_fairness/configs/models.json) supplies
model names, batch sizes, and prompt suffixes. Its `revision` field identifies
the model weight version used by the startup command.
[inference_runtime.json](../src/retrieval_generation_fairness/configs/inference_runtime.json)
contains the GPU and server settings used by `server-command`.
[domains.json](../src/retrieval_generation_fairness/configs/domains.json) selects
the data reader and evaluator and supplies context limits.

The `generation` object accepts `max_new_tokens`, `temperature`, `batch_size`,
`timeout_seconds`, and `completion_prompt_suffix`. These override the model's
defaults for that experiment. `batch_size` controls the number of prompts sent
in each client request; `timeout_seconds` sets its timeout.

The FairWeb-1 Researcher examples for
[Qwen2.5-7B](researcher-fw1-qwen25.example.json) and
[Ministral-3-8B](researcher-fw1-mistral3.example.json) use batch size 4;
Qwen2.5-7B uses a 1,200-second timeout.

Movie defaults use up to 3,000 characters per web page and 1,200 characters per
Wiki entry, with up to three annotated movies per page. Researcher uses the
same page limit and up to 1,200 characters per profile for three researchers
per page. TREC uses up to 3,000 characters per article after text cleaning.
To change these limits, add a `context` object using the names in
[domains.json](../src/retrieval_generation_fairness/configs/domains.json).

Full system and user prompts are in
[prompts/](../src/retrieval_generation_fairness/prompts/). The prompt JSON files
store one line per array item; an empty item is a blank line. The loader joins
the lines into the prompt sent to the model. Qwen3.5 settings append
`\n<think>\n\n</think>\n\n` to the formatted prompt.

## Model server options

Add these options to `server-command` when printing the vLLM startup command:

| Option | Meaning |
| --- | --- |
| `--port` | Server port; defaults to `8000`. |
| `--model-revision` | Model weight version, given as a commit ID or tag. Defaults to the version in `models.json`. |
| `--tokenizer-revision` | Version of the model's tokenizer. Defaults to the selected model weight version. |

For example, to use port 8001:

```bash
python -m retrieval_generation_fairness server-command \
  --model qwen35_9b --port 8001
```

Run the printed command and set the experiment's `api_base` to
`http://127.0.0.1:8001/v1`.

## Inference batches

Edit [runs.example.json](runs.example.json), or save a list of configuration
paths as `configs/batch.json`:

```json
[
  "movie.json",
  "researcher.json",
  "trec.json"
]
```

```bash
python -m retrieval_generation_fairness run \
  --manifest configs/batch.json --output outputs/batch
```

Paths are relative to the list's folder, so this list reads `configs/movie.json`,
`configs/researcher.json`, and `configs/trec.json`. Set each configuration's
`api_base` and `model` to a running server serving that model.
For existing answers, use a
[saved-answer run list](../results/README.md#saved-answer-batches).

To reuse prepared retrieval inputs in a batch, use the
[object-format run list](../results/README.md#create-your-own-run-list).
Each inference entry contains `id`, `config`, `retrieval_artifact`, and
`metadata`. Pass this list to the same `run --manifest` command above;
`retrieval_artifact` supplies the prepared input for each experiment.

## Saved configuration

The editable file above describes the experiment. During generation, the
pipeline combines it with the domain and model defaults and saves the resulting
stage settings as `experiments/<dataset>/<domain>/<run>/<model>/config.json`.
The output root's `runs.json` records the experiment labels and file paths.
Use that list when continuing from the saved answers.

The saved configuration contains:

| Saved field | Contents |
| --- | --- |
| `dataset` | Output settings: `output_dir` is the answer directory; `world_distribution_path` is `null` in these examples. |
| `generation_template_set` | The domain's user-prompt template name. |
| `passage_top_k` | The number of original retrieved documents used for generation. |
| `retrieval_artifact_builder` | The domain's runfile reader, data paths, and retrieval depth. |
| `context_processor` | Movie Wiki, Researcher profile, or TREC article processing settings, including text limits and supplementary data paths. |
| `generator` | vLLM server address, model name, complete system prompt, token limit, temperature, batch size, numbered-citation format, prompt suffix, and any explicit timeout. |
| `writer` | JSONL answer output. |
| `reporters` | Domain evaluator, NTCIREVAL location, and cutoff. TREC also records PAGE-GEO/GENDER target paths and the uniform fallback for missing group information. |

Saved data paths are relative to the saved configuration's folder. Keep the
same relative layout when moving the data and output folders together.
[configuration.py](../src/retrieval_generation_fairness/configuration.py)
loads the editable file, expands the settings, and prepares this saved version.
