#!/usr/bin/env python3
"""
Paper retrieval for the AMR physical-attack defense SoK.

Driven entirely by sok_search_config.yaml. Key differences from a naive
Scholar/S2 scrape:

  * Venue matching is done on DBLP stream keys first (conf/uss, journals/tdsc),
    falling back to normalized alias matching. Substring matching on venue
    strings is never used, since it both over-matches ("sp" inside "dsp") and
    under-matches (S2's venue field is frequently empty or inconsistent).
  * Queries are composed from the config's term blocks, so the query set in the
    paper's appendix is generated from the same source that drives the search.
  * Every retained paper records which query found it, for provenance.
  * Optional one-hop snowballing over references and citations, with the same
    venue filter applied.
  * A seed recall check reports whether known systems were found by the
    systematic queries. If a seed is missed, the query set is too narrow.

Usage:
    export S2_API_KEY=...            # optional but strongly recommended
    python retrieve.py --config sok_search_config.yaml --out results/
    python retrieve.py --config sok_search_config.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests
import yaml

try:
    import pandas as pd
except ImportError:  # pandas only needed for CSV export
    pd = None


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

S2_BULK = "https://api.semanticscholar.org/graph/v1/paper/search/bulk"
S2_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_PAPER = "https://api.semanticscholar.org/graph/v1/paper"

FIELDS = ",".join([
    "paperId",
    "title",
    "abstract",
    "venue",
    "publicationVenue",
    "year",
    "publicationDate",
    "authors",
    "externalIds",
    "url",
    "citationCount",
    "publicationTypes",
])


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def normalize(s: Optional[str]) -> str:
    """Lowercase, strip punctuation except & and -, collapse whitespace."""
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s&\-\+]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


@dataclass
class Venue:
    name: str
    short: str
    aliases: Set[str]
    dblp: str
    type: str
    group: str


class VenueIndex:
    """
    Matches a paper to a configured venue.

    Resolution order:
      1. DBLP stream key from externalIds (most reliable: 'conf/uss/Foo24' -> 'conf/uss')
      2. publicationVenue.name and its alternate_names, normalized, exact match
      3. venue string, normalized, exact match against aliases

    Never substring-matches, to avoid 'sp' matching 'dsp' and similar.
    """

    def __init__(self, venues: List[Venue]):
        self.venues = venues
        self.by_dblp: Dict[str, Venue] = {}
        self.by_alias: Dict[str, Venue] = {}
        for v in venues:
            if v.dblp:
                self.by_dblp[v.dblp.lower()] = v
            for a in v.aliases:
                self.by_alias[normalize(a)] = v
            self.by_alias[normalize(v.name)] = v
            self.by_alias[normalize(v.short)] = v

    @staticmethod
    def _dblp_stream(dblp_key: str) -> str:
        """'conf/uss/ChoiLA18' -> 'conf/uss'; 'journals/tdsc/X21' -> 'journals/tdsc'."""
        parts = [p for p in dblp_key.split("/") if p]
        return "/".join(parts[:2]).lower() if len(parts) >= 2 else ""

    def match(self, paper: Dict[str, Any]) -> Optional[Venue]:
        ext = paper.get("externalIds") or {}
        dblp_key = ext.get("DBLP") or ""
        if dblp_key:
            stream = self._dblp_stream(dblp_key)
            if stream in self.by_dblp:
                return self.by_dblp[stream]

        pv = paper.get("publicationVenue") or {}
        candidates: List[str] = []
        if isinstance(pv, dict):
            if pv.get("name"):
                candidates.append(pv["name"])
            for alt in pv.get("alternate_names") or []:
                candidates.append(alt)
        if paper.get("venue"):
            candidates.append(paper["venue"])

        for c in candidates:
            v = self.by_alias.get(normalize(c))
            if v:
                return v
        return None


def load_config(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_venue_index(cfg: Dict[str, Any]) -> VenueIndex:
    venues: List[Venue] = []
    for group_name, group in (cfg.get("venues") or {}).items():
        if not isinstance(group, dict) or not group.get("enabled", False):
            continue
        for e in group.get("entries", []) or []:
            venues.append(Venue(
                name=e.get("name", ""),
                short=e.get("short", ""),
                aliases=set(e.get("aliases", []) or []),
                dblp=e.get("dblp", "") or "",
                type=e.get("type", ""),
                group=group_name,
            ))
    if not venues:
        raise SystemExit("No enabled venues in config. Enable at least one group.")
    return VenueIndex(venues)


def resolve_block(terms: Dict[str, Any], dotted: str) -> List[str]:
    """Resolve 'approach_detection.invariant_physics' into its term list."""
    node: Any = terms
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Term block not found in config: {dotted}")
        node = node[part]
    if not isinstance(node, list):
        raise KeyError(f"Term block is not a list of terms: {dotted}")
    return node


def quote_term(t: str) -> str:
    """Bulk-search syntax: phrases must be quoted."""
    return f'"{t}"' if " " in t else t


def compose_bulk_query(blocks: List[List[str]]) -> str:
    """(a|b|c) + (d|e) + (f|g)  -- '+' is AND, '|' is OR in S2 bulk syntax."""
    groups = []
    for terms in blocks:
        if not terms:
            continue
        groups.append("(" + " | ".join(quote_term(t) for t in terms) + ")")
    return " + ".join(groups)


def compose_relevance_query(blocks: List[List[str]]) -> str:
    """Plain-text fallback for the relevance endpoint, which has no boolean syntax."""
    parts = []
    for terms in blocks:
        if terms:
            parts.append(" ".join(quote_term(t) for t in terms[:6]))
    return " ".join(parts)


def _flatten_terms(node: Any) -> List[str]:
    """Collect all terms from a list or a nested dict of lists."""
    if isinstance(node, list):
        return [t for t in node if isinstance(t, str)]
    if isinstance(node, dict):
        out: List[str] = []
        for v in node.values():
            out.extend(_flatten_terms(v))
        return out
    return []


class RelevanceMatcher:
    """
    Topical filter applied to snowballed papers.

    A venue filter alone is not enough: a paper can be at CCS or ICRA and be
    entirely off-topic (buffer overflows, ASLR, simulator papers, generic
    control theory). This requires the title+abstract to hit all three term
    groups drawn from the same config that drives the queries:

        platform  AND  attack  AND  (defense | approach)

    Rejection reasons are tracked so it is visible whether papers are dropped
    for being off-topic or merely for missing an abstract.
    """

    def __init__(self, cfg: Dict[str, Any]):
        terms = cfg.get("terms") or {}
        self.platform = [normalize(t) for t in _flatten_terms(terms.get("platform"))]
        self.attack = [normalize(t) for t in
                       _flatten_terms(terms.get("attack_sensor"))
                       + _flatten_terms(terms.get("attack_actuator"))]
        self.defense = [normalize(t) for t in
                        _flatten_terms(terms.get("defense_detection"))
                        + _flatten_terms(terms.get("defense_recovery"))
                        + _flatten_terms(terms.get("approach_detection"))
                        + _flatten_terms(terms.get("approach_recovery"))]
        extra = cfg.get("relevance_terms") or {}
        self.platform += [normalize(t) for t in extra.get("platform_extra", [])]
        self.attack += [normalize(t) for t in extra.get("attack_extra", [])]
        self.defense += [normalize(t) for t in extra.get("defense_extra", [])]
        settings = (cfg.get("settings") or {}).get("snowball") or {}
        self.relax_no_abstract = bool(settings.get("relax_when_no_abstract", True))
        self.counts: Dict[str, int] = {
            "kept": 0, "kept_relaxed": 0, "no_text": 0,
            "no_platform": 0, "no_attack": 0, "no_defense": 0,
        }

    @staticmethod
    def _hit(text: str, group: Sequence[str]) -> bool:
        return any(t and t in text for t in group)

    def matches(self, paper: Dict[str, Any]) -> bool:
        title = normalize(paper.get("title") or "")
        abstract = normalize(paper.get("abstract") or "")
        text = (title + " " + abstract).strip()
        if not text:
            self.counts["no_text"] += 1
            return False

        if not self._hit(text, self.platform):
            self.counts["no_platform"] += 1
            return False

        hit_attack = self._hit(text, self.attack)
        hit_defense = self._hit(text, self.defense)

        # Semantic Scholar has no abstract for a meaningful fraction of papers
        # (SAVIOR, USENIX Sec'20, is one). Titles usually name the platform and
        # the defense but not the threat, so the strict three-way conjunction
        # silently drops them. When only a title is available, require the
        # platform plus either an attack or a defense term.
        if self.relax_no_abstract and not abstract:
            if hit_attack or hit_defense:
                self.counts["kept_relaxed"] += 1
                return True
            self.counts["no_attack"] += 1
            return False

        if not hit_attack:
            self.counts["no_attack"] += 1
            return False
        if not hit_defense:
            self.counts["no_defense"] += 1
            return False
        self.counts["kept"] += 1
        return True


@dataclass
class Query:
    id: str
    phase: str
    bulk: str
    relevance: str
    blocks: List[str]


def build_queries(cfg: Dict[str, Any]) -> List[Query]:
    terms = cfg.get("terms") or {}
    out: List[Query] = []
    for q in cfg.get("queries") or []:
        resolved = [resolve_block(terms, b) for b in q["blocks"]]
        out.append(Query(
            id=q["id"],
            phase=q.get("phase", ""),
            bulk=compose_bulk_query(resolved),
            relevance=compose_relevance_query(resolved),
            blocks=q["blocks"],
        ))
    return out


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

class S2Client:
    def __init__(self, api_key: Optional[str] = None, pace: float = 1.2):
        self.session = requests.Session()
        self.api_key = api_key or os.environ.get("S2_API_KEY")
        self.pace = pace
        if self.api_key:
            self.session.headers.update({"x-api-key": self.api_key})

    def _get(self, url: str, params: Dict[str, Any], max_tries: int = 8) -> Dict[str, Any]:
        for attempt in range(max_tries):
            try:
                r = self.session.get(url, params=params, timeout=45)
            except requests.RequestException as e:
                wait = min(120, (2 ** attempt) * 3) + random.random() * 2
                print(f"  network error ({e}); retrying in {wait:.1f}s", file=sys.stderr)
                time.sleep(wait)
                continue

            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else min(300, (2 ** attempt) * 5)
                wait += random.random() * 3
                print(f"  rate limited; sleeping {wait:.1f}s", file=sys.stderr)
                time.sleep(wait)
                continue

            if r.status_code >= 500:
                wait = min(120, (2 ** attempt) * 3) + random.random() * 2
                print(f"  server error {r.status_code}; retrying in {wait:.1f}s", file=sys.stderr)
                time.sleep(wait)
                continue

            r.raise_for_status()
            time.sleep(self.pace + random.random() * 0.5)
            return r.json()

        raise RuntimeError(f"Repeated failures for {url}")

    def bulk_search(self, query: str, year_range: str, limit: int) -> List[Dict[str, Any]]:
        """Bulk endpoint: boolean syntax, paginated by continuation token."""
        out: List[Dict[str, Any]] = []
        token: Optional[str] = None
        while len(out) < limit:
            params = {"query": query, "fields": FIELDS, "year": year_range}
            if token:
                params["token"] = token
            data = self._get(S2_BULK, params)
            batch = data.get("data") or []
            out.extend(batch)
            token = data.get("token")
            if not token or not batch:
                break
        return out[:limit]

    def relevance_search(self, query: str, year_range: str, limit: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        offset = 0
        while len(out) < limit:
            n = min(100, limit - len(out))
            params = {"query": query, "fields": FIELDS, "year": year_range,
                      "limit": n, "offset": offset}
            data = self._get(S2_SEARCH, params)
            batch = data.get("data") or []
            if not batch:
                break
            out.extend(batch)
            offset += len(batch)
            if len(batch) < n:
                break
        return out[:limit]

    def neighbors(self, paper_id: str, direction: str, limit: int = 200) -> List[Dict[str, Any]]:
        """direction: 'references' (backward) or 'citations' (forward)."""
        key = "citedPaper" if direction == "references" else "citingPaper"
        url = f"{S2_PAPER}/{paper_id}/{direction}"
        out: List[Dict[str, Any]] = []
        offset = 0
        while len(out) < limit:
            n = min(100, limit - len(out))
            params = {"fields": FIELDS, "limit": n, "offset": offset}
            try:
                data = self._get(url, params)
            except RuntimeError:
                break
            batch = data.get("data") or []
            if not batch:
                break
            for item in batch:
                p = item.get(key)
                if p:
                    out.append(p)
            offset += len(batch)
            if len(batch) < n:
                break
        return out[:limit]


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def dedup_key(p: Dict[str, Any]) -> str:
    ext = p.get("externalIds") or {}
    if ext.get("DOI"):
        return "doi:" + ext["DOI"].lower()
    if ext.get("DBLP"):
        return "dblp:" + ext["DBLP"].lower()
    if p.get("paperId"):
        return "s2:" + p["paperId"]
    return "ty:" + normalize(p.get("title")) + "|" + str(p.get("year") or "")


def to_row(p: Dict[str, Any], venue: Venue, found_by: str, source: str) -> Dict[str, Any]:
    ext = p.get("externalIds") or {}
    authors = ", ".join(a.get("name", "") for a in (p.get("authors") or []) if a.get("name"))
    return {
        "found_by": found_by,
        "source": source,
        "title": p.get("title", ""),
        "authors": authors,
        "year": p.get("year", ""),
        "venue_raw": p.get("venue", ""),
        "venue_matched": venue.short,
        "venue_group": venue.group,
        "venue_type": venue.type,
        "citations": p.get("citationCount", ""),
        "doi": ext.get("DOI", ""),
        "dblp": ext.get("DBLP", ""),
        "arxiv": ext.get("ArXiv", ""),
        "s2_id": p.get("paperId", ""),
        "url": p.get("url", ""),
        "abstract": (p.get("abstract") or "").replace("\n", " "),
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(cfg: Dict[str, Any], outdir: Path, dry_run: bool = False) -> None:
    meta = cfg.get("meta") or {}
    settings = cfg.get("settings") or {}
    year_min = int(meta.get("year_min", 2000))
    year_max = int(meta.get("year_max", 2026))
    year_range = f"{year_min}-{year_max}"
    per_query = int(settings.get("results_per_query", 200))
    require_venue = bool(settings.get("require_venue_match", True))

    index = build_venue_index(cfg)
    queries = build_queries(cfg)

    print(f"Venues enabled: {len(index.venues)} across "
          f"{len(set(v.group for v in index.venues))} groups")
    print(f"Queries composed: {len(queries)}")
    print(f"Year range: {year_range}\n")

    if dry_run:
        for q in queries:
            print(f"[{q.id}] ({q.phase})")
            print(f"  {q.bulk}\n")
        return

    client = S2Client()
    if not client.api_key:
        print("WARNING: no S2_API_KEY set. Expect aggressive rate limiting.\n",
              file=sys.stderr)

    kept: Dict[str, Dict[str, Any]] = {}
    seen_all: Set[str] = set()
    stats: List[Dict[str, Any]] = []

    for q in queries:
        print(f"=== [{q.id}] {q.phase} ===")
        try:
            papers = client.bulk_search(q.bulk, year_range, per_query)
            source = "bulk"
        except Exception as e:
            print(f"  bulk failed ({e}); falling back to relevance search", file=sys.stderr)
            papers = client.relevance_search(q.relevance, year_range, per_query)
            source = "relevance"

        n_kept = 0
        for p in papers:
            seen_all.add(dedup_key(p))
            venue = index.match(p)
            if venue is None and require_venue:
                continue
            k = dedup_key(p)
            if k in kept:
                # record that another query also found it
                kept[k]["found_by"] += f";{q.id}"
                continue
            kept[k] = to_row(p, venue, q.id, source)
            n_kept += 1

        print(f"  fetched {len(papers)}, kept {n_kept}, corpus now {len(kept)}")
        stats.append({"query": q.id, "phase": q.phase,
                      "fetched": len(papers), "kept": n_kept})

    # -----------------------------------------------------------------------
    # Snowballing
    # -----------------------------------------------------------------------
    snow = settings.get("snowball") or {}
    if snow.get("enabled"):
        directions = snow.get("directions", ["backward"])
        dir_map = {"backward": "references", "forward": "citations"}
        restrict = bool(snow.get("restrict_to_venues", True))
        require_topic = bool(snow.get("require_topical_match", True))
        apply_years = bool(snow.get("apply_year_range", True))
        matcher = RelevanceMatcher(cfg)
        seed_ids = [r["s2_id"] for r in kept.values() if r["s2_id"]]
        print(f"\n=== snowballing from {len(seed_ids)} papers ===")
        if require_topic:
            print("  topical filter ON (platform AND attack AND defense)")
        if apply_years:
            print(f"  year filter ON ({year_min}-{year_max})")

        added = 0
        off_venue = 0
        off_year = 0
        for i, pid in enumerate(seed_ids, 1):
            for d in directions:
                api_dir = dir_map.get(d)
                if not api_dir:
                    continue
                for p in client.neighbors(pid, api_dir):
                    k = dedup_key(p)
                    if k in kept:
                        continue
                    # The references/citations endpoints have no year parameter,
                    # so the config window must be enforced here or the snowball
                    # will reach back decades past year_min.
                    if apply_years:
                        yr = p.get("year")
                        if not isinstance(yr, int) or yr < year_min or yr > year_max:
                            off_year += 1
                            continue
                    venue = index.match(p)
                    if venue is None and restrict:
                        off_venue += 1
                        continue
                    if require_topic and not matcher.matches(p):
                        continue
                    kept[k] = to_row(p, venue, f"snowball:{d}", "snowball")
                    added += 1
            if i % 10 == 0:
                print(f"  {i}/{len(seed_ids)} expanded, {added} added")

        print(f"  snowball added {added}")
        print(f"  rejected: {off_year} off-year, {off_venue} off-venue", end="")
        if require_topic:
            c = matcher.counts
            print(f", {c['no_platform']} no-platform, {c['no_attack']} no-attack, "
                  f"{c['no_defense']} no-defense, {c['no_text']} no-abstract")
        else:
            print()

    # -----------------------------------------------------------------------
    # Seed recall check
    # -----------------------------------------------------------------------
    title_index = {normalize(r["title"]): r for r in kept.values()}
    seed_report = []
    for phase, seed_list in (cfg.get("seeds") or {}).items():
        for s in seed_list:
            ns = normalize(s)
            match = None
            for t, row in title_index.items():
                if ns in t or t in ns:
                    match = row
                    break
            seed_report.append({
                "phase": phase,
                "seed": s,
                "found": match is not None,
                "found_by": match["found_by"] if match else "",
                "venue": match["venue_matched"] if match else "",
            })
    missed = [s for s in seed_report if not s["found"]]
    # A seed found only by snowball means the systematic queries did not
    # retrieve it directly, which is worth knowing: it usually indicates the
    # paper has no abstract in the index, or uses vocabulary the queries miss.
    snowball_only = [s for s in seed_report
                     if s["found"] and s["found_by"].startswith("snowball")]

    # -----------------------------------------------------------------------
    # Output
    # -----------------------------------------------------------------------
    outdir.mkdir(parents=True, exist_ok=True)
    rows = list(kept.values())

    with open(outdir / "corpus.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    if pd is not None:
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values(["venue_group", "year", "citations"],
                                ascending=[True, False, False], na_position="last")
        df.to_csv(outdir / "corpus.csv", index=False)

        pd.DataFrame(stats).to_csv(outdir / "query_stats.csv", index=False)
        pd.DataFrame(seed_report).to_csv(outdir / "seed_recall.csv", index=False)

        by_venue = df.groupby(["venue_group", "venue_matched"]).size() \
                     .reset_index(name="n") if not df.empty else pd.DataFrame()
        by_venue.to_csv(outdir / "venue_counts.csv", index=False)

    # queries as retrieved, for the appendix
    with open(outdir / "queries.txt", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(f"[{q.id}] ({q.phase})\n{q.bulk}\n\n")

    print("\n" + "=" * 60)
    print(f"corpus:        {len(rows)} papers")
    print(f"total seen:    {len(seen_all)} (before venue filter)")
    print(f"seeds found:   {len(seed_report) - len(missed)}/{len(seed_report)}")
    for m in missed:
        print(f"  MISSED: {m['seed']}")
    for s in snowball_only:
        print(f"  via snowball only (queries missed it): {s['seed']}")
    print(f"written to:    {outdir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--dry-run", action="store_true",
                    help="print composed queries and exit, no API calls")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run(cfg, args.out, dry_run=args.dry_run)


if __name__ == "__main__":
    main()