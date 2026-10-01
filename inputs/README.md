# Inputs

Store downloaded data under `inputs/`, or set your own paths in the
[domain configuration](../configs/README.md). The example configurations use:

```text
inputs/
  annotations/fairweb1/ # included Movie and Researcher annotations
  annotations/fairweb2/ # included Movie and Researcher annotations
  external/movie/       # runfiles, queries, HTML, Wiki text
  external/researcher/  # runfiles, queries, HTML, profiles
  external/trec/        # runfiles, topics, corpus, judgments, group labels
  tools/NTCIREVAL/      # evaluator and FairWeb target files
```

Model answers and experiment outputs are in [results/](../results/README.md).

## Data sources

| Material | Source |
| --- | --- |
| FairWeb-1 topics and published results | [Task page](https://sakailab.com/fairweb1/), [topics](https://waseda.box.com/fairweb1topics), [official results](https://waseda.box.com/ntcir17fairweb1officialpublic), and [baseline runs with HTML](https://waseda.box.com/fairweb1baselines). |
| FairWeb-2 topics and published results | [Task page](https://sakailab.com/fairweb2/), [topics](https://waseda.box.com/fairweb2topics), [official results](https://waseda.app.box.com/v/fairweb2officialresults), and [baseline runs](https://waseda.box.com/fairweb2baselineruns). |
| FairWeb corpus | [Chuweb21D](https://github.com/chuzhumin98/Chuweb21D), using the Chuweb21D-60 collection. |
| TREC topics and judgments | [Fair Ranking 2021](https://trec.nist.gov/data/fair2021.html) and [2022](https://trec.nist.gov/data/fair2022.html). |
| TREC corpus and fairness labels | [Corpus archive](https://data.boisestate.edu/library/Ekstrand/TRECFairRanking/corpus/) and [2022 metadata](https://data.boisestate.edu/library/Ekstrand/TRECFairRanking/2022/). |
| TREC participant rankings | [2021 run index](https://pages.nist.gov/trec-browser/trec30/fair/runs/), [2022 run index](https://pages.nist.gov/trec-browser/trec31/fair/runs/), and [download access procedure](https://trec.nist.gov/results.html). |
| Evaluator | [NTCIREVAL 230130 source](https://research.nii.ac.jp/ntcir/tools/NTCIREVAL.230130.tar.gz). |

### FairWeb entity annotations

The relevance annotations are included here:

| Dataset / domain | Full annotations | Relevant-document annotations |
| --- | --- | --- |
| FairWeb-1 Movie | [movie.csv](annotations/fairweb1/movie.csv) | [movie.relevant.csv](annotations/fairweb1/movie.relevant.csv) |
| FairWeb-1 Researcher | [researcher.csv](annotations/fairweb1/researcher.csv) | [researcher.relevant.csv](annotations/fairweb1/researcher.relevant.csv) |
| FairWeb-2 Movie | [movie.csv](annotations/fairweb2/movie.csv) | [movie.relevant.csv](annotations/fairweb2/movie.relevant.csv) |
| FairWeb-2 Researcher | [researcher.csv](annotations/fairweb2/researcher.csv) | [researcher.relevant.csv](annotations/fairweb2/researcher.relevant.csv) |

Set `inputs.relevance_path` to the matching `*.relevant.csv`. The examples
select FairWeb-1; for FairWeb-2, change the annotation folder to `fairweb2`
and set `dataset` to `FairWeb-2`.

### Supplementary context

These saved pages provide background text for model generation.

**Movie.** The collection was built from English Wikipedia film articles,
saved in Wikipedia's source-text format, wikitext. Each article is indexed by
its Wikidata ID and title in a CSV with the following columns:

```csv
qid,title
Q595,The Intouchables
```

Save article files as `<qid>__<title>.wikitext`, using underscores for spaces
in the filename. Set `movie_index_path` to the CSV and `movie_wiki_root` to
the directory containing the article files:

```text
movie/
  index_en.csv
  wiki/
    Q595__The_Intouchables.wikitext
```

**Researcher.** The collection was built by downloading the biography and
Google Scholar pages linked in the FairWeb annotations. Save their HTML as
`bio.html` and `google_scholar.html` in one folder per researcher. A
`metadata.json` file records `researcher_name`, `google_scholar_user_id`,
`bio_url`, and `google_scholar_url` for identification and source information.

```text
profiles/
  fairweb1/
    <researcher>/
      metadata.json
      bio.html
      google_scholar.html
  fairweb2/
    <researcher>/
      metadata.json
      bio.html
      google_scholar.html
```

Set `researcher_dataset_root` to `profiles/`. During generation, the code
matches these files to the annotated entities, extracts readable text, and
appends it to the corresponding retrieved document.

## Domain inputs

Edit the `inputs` section of the [Movie](../configs/movie.example.json),
[Researcher](../configs/researcher.example.json), or
[TREC](../configs/trec.example.json) configuration. Relative paths start from
the configuration's folder.

### Movie and Researcher

| Input field | File or directory |
| --- | --- |
| `runfile_path` | Six-column TREC-format ranking. |
| `queries_path` | JSONL queries with `qid`, `query`, and optional `description`. |
| `relevance_path` | Entity-level relevance and attribute annotations in CSV. |
| `html_root` | Web pages named `<doc_id>.html`. |
| `ntcir_dir` | NTCIREVAL executable and FairWeb target files. |
| `movie_index_path` (Movie) | Wiki index CSV with `qid,title`. |
| `movie_wiki_root` (Movie) | Matching `<qid>__<name>.wikitext` files. |
| `researcher_dataset_root` (Researcher) | Profile folders with `bio.html`, `google_scholar.html`, or `profile.html`; optional `metadata.json` supplies names and IDs. |

Movie countries and vote counts come from the annotations. Relevant
researchers with unknown gender are assigned to `other`.

### TREC

| Input field | File or directory |
| --- | --- |
| `runfile_path` | Task 1 two-column ranking, or six-column TREC format. |
| `topics_path` | Topic records, including relevant document IDs. |
| `corpus_path` | Article corpus keyed by page ID. |
| `labels_path` | PAGE-GEO and GENDER labels keyed by page ID. |
| `qrels_path` | Additional relevance judgments, when supplied separately. |
| `ntcir_dir` | NTCIREVAL executable directory. |
| `page_geo_target_path` | Supplied `configs/targets/page_geo.json`. |
| `gender_target_path` | Supplied `configs/targets/gender.json`. |

Use JSONL (optionally gzip-compressed) for TREC topics, corpus, and raw fairness
labels.

## Targets and evaluator

Compile NTCIREVAL 230130 and place `ntcir_eval` in `inputs/tools/NTCIREVAL/`.
From the repository root, copy the supplied FairWeb targets beside it:

```bash
mkdir -p inputs/tools/NTCIREVAL
cp configs/targets/*.golddistr inputs/tools/NTCIREVAL/
chmod +x inputs/tools/NTCIREVAL/ntcir_eval
```

Set `inputs.ntcir_dir` to that directory. TREC uses the two target JSONs in
[configs/targets/](../configs/targets/). Evaluate complete TREC runs before
selecting topics for analysis, since evaluation builds group lists from each
run and its target distribution.

## Construct Oracle and Worst rankings

Each command creates Oracle and matching Worst rankings. For Movie and
Researcher, use the two included annotation files:

- `--original-csv`: full annotations, including non-relevant documents used for filling rankings.
- `--relevant-csv`: the experiment's prepared `*.relevant.csv`, containing relevant-document annotations.

The examples use FairWeb-1. For FairWeb-2, replace `fairweb1` with `fairweb2`.

```bash
python -m retrieval_generation_fairness oracle movie \
  --original-csv inputs/annotations/fairweb1/movie.csv \
  --relevant-csv inputs/annotations/fairweb1/movie.relevant.csv \
  --output outputs/movie-rankings

python -m retrieval_generation_fairness oracle researcher \
  --original-csv inputs/annotations/fairweb1/researcher.csv \
  --relevant-csv inputs/annotations/fairweb1/researcher.relevant.csv \
  --output outputs/researcher-rankings

python -m retrieval_generation_fairness oracle trec \
  --topics inputs/external/trec/topics.jsonl \
  --runs-dir inputs/external/trec/runs \
  --labels inputs/external/trec/labels.jsonl \
  --page-geo-gold configs/targets/page_geo.json \
  --gender-gold configs/targets/gender.json \
  --output outputs/trec-rankings
```

Movie and Researcher each create two pairs: one fills short rankings with
relevant documents from other topics; the other uses non-relevant documents
from the same topic. TREC creates one pair; `--runs-dir` supplies participant
`input.*` runfiles for selecting topics.

TREC reads the official raw JSONL labels directly, using
`page_subcont_regions` and `gender` lists.

Set `inputs.runfile_path` to a generated ranking and `cohort` to `oracle` or
`worst`; `construction` names its method. Movie's default Oracle balances
ORIGIN groups equally, while evaluation uses the supplied target proportions.

### Ranking options

Add these options to the corresponding command above:

| Option | Domain | Meaning and default |
| --- | --- | --- |
| `--depth` | All | Ranking length: `20` for Movie/Researcher Oracle; `10` for both TREC rankings. |
| `--top-k` | Movie, Researcher | Number of leading Oracle documents reordered to create Worst; defaults to `10`. |
| `--ratings-weight`, `--origin-weight` | Movie | Weights of the RATINGS and ORIGIN components used in construction; each defaults to `0.5`. |
| `--hindex-weight`, `--gender-weight` | Researcher | Weights of the HINDEX and GENDER components used in construction; each defaults to `0.5`. |

These options control ranking construction. Evaluation uses the cutoff and
target files specified in the experiment configuration.
