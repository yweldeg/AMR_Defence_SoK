# AMR Physical-Attack Defense SoK: Paper Retrieval

This directory contains the paper-retrieval pipeline used to construct the literature corpus for the SoK on physical-attack detection and recovery in autonomous mobile robots (AMRs).

The pipeline queries Semantic Scholar using the search terms and venue list specified in `config.yaml`. It supports systematic keyword search, venue filtering, one-hop backward and forward citation snowballing, deduplication, seed-paper recall checking, and export of the retrieved corpus and search statistics.

## Repository structure

```text
.
├── config.yaml       # Search terms, queries, venues, seeds, and retrieval settings
├── retrieve.py       # Paper retrieval and corpus construction script
├── results/           # Retrieved corpus and search outputs
└── README.md
```

## Requirements

The retrieval script requires Python 3 and the following Python packages:

```bash
pip install requests pyyaml pandas
```

`pandas` is used to generate the CSV output files. The script can still write the JSON corpus if `pandas` is unavailable, but installing all three packages is recommended.

## Semantic Scholar API key

The script uses the Semantic Scholar Graph API. An API key is optional, but strongly recommended because unauthenticated requests are subject to more aggressive rate limiting.

Set the API key as an environment variable:

```bash
export S2_API_KEY="YOUR_SEMANTIC_SCHOLAR_API_KEY"
```

The key is read from the `S2_API_KEY` environment variable and is not stored in `config.yaml` or the repository.

## Configuration

All search configuration is specified in:

```text
config.yaml
```

The configuration contains:

* publication window;
* enabled venues and venue aliases;
* AMR platform terms;
* sensing and actuation attack terms;
* detection and recovery terms;
* composed search queries;
* seed papers for recall checking;
* snowballing settings;
* retrieval and venue-matching settings.

The current configuration uses the publication window 2010--2026, retrieves up to 200 results per query, requires a configured venue match, and performs one-hop backward and forward citation snowballing.

To modify the search, edit `config.yaml` rather than changing `retrieve.py`. The script constructs the final Semantic Scholar queries from the term blocks defined in the configuration.

## Running the retrieval

From the repository root:

```bash
python retrieve.py --config config.yaml --out results/
```

The script will:

1. load the search configuration;
2. construct the configured Semantic Scholar queries;
3. query Semantic Scholar;
4. match papers to the configured venues;
5. deduplicate papers across queries;
6. record which query found each retained paper;
7. perform one-hop backward and forward citation snowballing;
8. apply the configured year, venue, and topical filters to snowballed papers;
9. check whether predefined seed papers were recovered;
10. write the resulting corpus and search statistics to `results/`.

The retrieval script uses DBLP stream identifiers when available for venue matching and falls back to normalized exact venue aliases. It deliberately avoids loose substring matching to reduce incorrect venue matches.

## Dry run

To inspect the composed queries without making API requests:

```bash
python retrieve.py --config config.yaml --dry-run
```

This prints each configured query and exits without contacting Semantic Scholar.

## Output files

The `results/` directory contains the following outputs:

### `corpus.csv`

CSV representation of the retained corpus, including:

* title;
* authors;
* year;
* matched venue;
* venue group and type;
* citation count;
* DOI;
* DBLP identifier;
* arXiv identifier;
* Semantic Scholar paper ID;
* URL;
* abstract;
* query provenance.

### `corpus.json`

The same retained corpus in JSON format.

### `query_stats.csv`

Per-query retrieval statistics, including the number of papers fetched and retained.

### `venue_counts.csv`

Number of retained papers by venue group and venue.

### `seed_recall.csv`

Results of the seed-paper recall check. This records whether predefined known systems were found and whether they were discovered through the systematic search or only through citation snowballing.

### `queries.txt`

The exact composed Semantic Scholar query strings generated from `config.yaml`. This file is useful for reproducing and documenting the search reported in the paper.

## Citation snowballing

When enabled in `config.yaml`, the script performs one-hop backward and forward citation snowballing from the papers retained by the initial search.

Snowballed papers are subject to the configured:

* publication-year range;
* venue filter;
* topical relevance filter.

The topical filter checks for platform, attack, and defense-related vocabulary in the available title and abstract. For records without an abstract, the configuration can relax this requirement to avoid dropping relevant papers whose indexed records contain incomplete metadata.

## Reproducibility

To reproduce the search:

```bash
git clone <REPOSITORY_URL>
cd <REPOSITORY_DIRECTORY>

python -m venv .venv
source .venv/bin/activate

pip install requests pyyaml pandas

export S2_API_KEY="YOUR_SEMANTIC_SCHOLAR_API_KEY"

python retrieve.py --config config.yaml --out results/
```

The search configuration is separated from the retrieval implementation so that the search terms, venue scope, seed papers, and retrieval settings can be inspected and modified independently of the API and corpus-processing code.

The existing files in `results/` provide the retrieved outputs used during the study and can also be compared against a newly generated retrieval to assess changes caused by updates to the Semantic Scholar index or search configuration.

## Notes

Semantic Scholar results can change over time as the underlying index is updated. Consequently, rerunning the script may not produce byte-identical results even when `config.yaml` is unchanged. The committed query configuration and generated results provide the search provenance used for the study.

