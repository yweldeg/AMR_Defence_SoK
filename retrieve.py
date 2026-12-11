#!/usr/bin/env python3
"""
Paper retrieval for the AMR physical-attack defense SoK.

Driven entirely by config.yaml. Key differences from a naive
Scholar/S2 scrape:

  * Venue matching is done on DBLP stream keys first (conf/uss, journals/tdsc),
    falling back to normalized alias matching. Substring matching on venue
    strings is never used, since it both over-matches ("sp" inside "dsp") and
    under-matches (S2's venue field is frequently empty or inconsistent).
    Every row records how its venue was matched, and name-only matches to a
    venue that has a DBLP stream are flagged for manual verification.
  * Targeted queries are composed from the config's term blocks, so the query
    set in the paper's appendix is generated from the same source that drives
    the search.
  * Retrieval and inclusion are separate: every venue-matched candidate, from
    any source, is screened by the explicit rules in config `screening`
    (platform AND physical threat AND defense contribution, minus exclusions).
    Included papers go to corpus.csv, attack-only papers to attack_papers.csv,
    the rest to excluded.csv with the rule that rejected them, and the counts
    to screening_stats.csv (PRISMA-style).
  * Bulk results are paged to exhaustion by default; the bulk endpoint is not
    relevance-ranked, so a cap keeps an arbitrary subset.
  * Optional DBLP sweep: every paper at every enabled venue (from the DBLP XML
    dump) whose title passes a cheap gate is enriched from S2 and screened,
    which catches records the queries miss for lack of an abstract.
  * Every retained paper records which query found it, for provenance.
  * Optional snowballing over references and citations from the included set
    and the seeds; neighbours pass the same venue, year and screening rules.
    The citation graph comes from OpenAlex by default (no key, batched
    lookups), with DBLP keys attached from the dump for venue matching.
  * A seed recall check reports whether known systems were retrieved and
    included by the systematic search alone.
  * Raw API responses are cached on disk, and run metadata (date, config hash,
    git commit) is written next to the corpus, so a run can be reproduced.

Usage:
    export S2_API_KEY=...            # optional but strongly recommended
    python retrieve.py --config config.yaml --out results/
    python retrieve.py --config config.yaml --dry-run
    python retrieve.py --refresh     # ignore the response cache
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html.entities
import json
import os
import random
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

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
S2_MATCH = f"{S2_PAPER}/search/match"
S2_BATCH = f"{S2_PAPER}/batch"
OA_WORKS = "https://api.openalex.org/works"

OA_SELECT = ("id,doi,title,publication_year,primary_location,cited_by_count,"
             "authorships,abstract_inverted_index,referenced_works")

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

# Similarity above which two titles are treated as the same paper.
TITLE_MATCH = 0.9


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


def title_similar(a: Optional[str], b: Optional[str]) -> bool:
    """Same paper if the titles are near-identical, or one is a distinctive
    prefix/substring of the other (seeds are often written in shortened form;
    the length floor stops short or empty titles matching everything)."""
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    short, long_ = sorted((na, nb), key=len)
    return (na == nb or (len(short) >= 30 and short in long_)
            or SequenceMatcher(None, na, nb).ratio() >= TITLE_MATCH)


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
    Returns the venue and how it was matched ('dblp', 'publicationVenue', 'venue').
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
    def dblp_stream(dblp_key: str) -> str:
        """'conf/uss/ChoiLA18' -> 'conf/uss'; 'journals/tdsc/X21' -> 'journals/tdsc'."""
        parts = [p for p in dblp_key.split("/") if p]
        return "/".join(parts[:2]).lower() if len(parts) >= 2 else ""

    def match(self, paper: Dict[str, Any]) -> Tuple[Optional[Venue], str]:
        ext = paper.get("externalIds") or {}
        dblp_key = ext.get("DBLP") or ""
        if dblp_key:
            stream = self.dblp_stream(dblp_key)
            if stream in self.by_dblp:
                return self.by_dblp[stream], "dblp"

        pv = paper.get("publicationVenue") or {}
        candidates: List[Tuple[str, str]] = []
        if isinstance(pv, dict):
            if pv.get("name"):
                candidates.append((pv["name"], "publicationVenue"))
            for alt in pv.get("alternate_names") or []:
                candidates.append((alt, "publicationVenue"))
        if paper.get("venue"):
            candidates.append((paper["venue"], "venue"))

        for c, via in candidates:
            v = self.by_alias.get(normalize(c))
            if v:
                return v, via
        return None, ""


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


def resolve_block(terms: Dict[str, Any], dotted: str) -> List[str]:
    """Resolve 'approach_detection.invariant_physics' into its term list."""
    node: Any = terms
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Term block not found in config: {dotted}")
        node = node[part]
    out = _flatten_terms(node)
    if not out:
        raise KeyError(f"Term block has no terms: {dotted}")
    return out


def quote_term(t: str) -> str:
    """Bulk-search syntax: phrases must be quoted; '*' is a prefix wildcard.
    Hyphenated terms are quoted too, or '-' could be read as negation."""
    if " " in t or "-" in t:
        if "*" in t:
            raise ValueError(f"Wildcards are not supported inside phrases: {t!r}")
        return f'"{t}"'
    return t


def _group(terms: List[str]) -> str:
    return "(" + " | ".join(quote_term(t) for t in terms) + ")"


def compose_bulk_query(blocks: List[List[str]], exclude: Sequence[str] = ()) -> str:
    """(a|b|c) + (d|e) + (f|g) -(x|y)  -- '+' AND, '|' OR, '-' NOT in S2 bulk syntax."""
    q = " + ".join(_group(terms) for terms in blocks if terms)
    if exclude:
        q += " -" + _group(list(exclude))
    return q


def compose_relevance_query(blocks: List[List[str]]) -> str:
    """Plain-text fallback for the relevance endpoint, which has no boolean syntax."""
    parts = []
    for terms in blocks:
        if terms:
            parts.append(" ".join(quote_term(t.replace("*", "")) for t in terms[:6]))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Local term matching
# ---------------------------------------------------------------------------

def term_pattern(term: str) -> Optional[re.Pattern]:
    """
    Local counterpart of an S2 bulk term, applied to normalized text.

    Anchored at a word start and open at the end, so 'drone' matches 'drones'
    and 'detect*' matches 'detection' (S2 stems phrases, so plurals must match
    here too), while 'rover' no longer matches inside 'improver'. Spaces and
    hyphens are interchangeable ('self-driving' ~ 'self driving').
    """
    words = [w for w in re.split(r"[\s\-]+", normalize(term)) if w]
    if not words:
        return None
    return re.compile(r"(?<![a-z0-9])" + r"[\s\-]+".join(re.escape(w) for w in words))


class TermSet:
    def __init__(self, terms: Sequence[str]):
        self.terms: List[Tuple[str, re.Pattern]] = []
        seen: Set[str] = set()
        for t in terms:
            p = term_pattern(t)
            if p is not None and p.pattern not in seen:
                seen.add(p.pattern)
                self.terms.append((t, p))

    def hits(self, text: str) -> List[str]:
        return [t for t, p in self.terms if p.search(text)]

    def any(self, text: str) -> bool:
        return any(p.search(text) for _, p in self.terms)


INCLUDE = "include"
ATTACK_PAPER = "attack-paper"


class Screener:
    """
    The inclusion criteria from config `screening`, applied identically to
    every candidate regardless of source (queries, DBLP sweep, snowball).
    See the config for the rule order (E1, E2, C1-C3). Every decision carries
    a reason so excluded.csv can be audited.

    Records without an abstract are judged on the title alone, which is the
    usual case for DBLP-only and some USENIX records (SAVIOR).
    """

    def __init__(self, cfg: Dict[str, Any]):
        sc = cfg.get("screening") or {}
        if not sc:
            raise SystemExit("config has no `screening` section")

        def ts(key: str) -> TermSet:
            return TermSet(sc.get(key) or [])

        self.platform = ts("platform")
        self.threat = ts("threat_physical")
        self.attack_word = ts("attack_word")
        self.context = ts("physical_context")
        self.defense_title = ts("defense_title")
        self.defense_abstract = ts("defense_abstract")
        self.perception_task = ts("perception_task")
        self.hard = ts("exclude_hard")
        self.soft = ts("exclude_soft")
        self.platform_min = int(sc.get("platform_min_abstract", 2))
        self.defense_min = int(sc.get("defense_min_abstract", 2))
        # "... control ... under/against ... attack": a controller designed for attacks
        self.control_design = re.compile(r"(?<![a-z])control\b.*\b(under|against)\b.*\battack")

        terms = cfg.get("terms") or {}
        self.tags: Dict[str, TermSet] = {}
        for prefix, key in (("det", "approach_detection"), ("rec", "approach_recovery")):
            for name, node in (terms.get(key) or {}).items():
                self.tags[f"{prefix}:{name}"] = TermSet(_flatten_terms(node))

    @staticmethod
    def text(paper: Dict[str, Any]) -> Tuple[str, str]:
        return normalize(paper.get("title") or ""), normalize(paper.get("abstract") or "")

    @staticmethod
    def _count(ts: TermSet, text: str) -> int:
        return sum(len(p.findall(text)) for _, p in ts.terms)

    def title_gate(self, title: str) -> bool:
        """Cheap pre-filter for the DBLP sweep, before S2 enrichment."""
        t = normalize(title)
        return self.platform.any(t) and (self.threat.any(t) or self.attack_word.any(t)) \
            and not self.hard.any(t)

    def classify(self, paper: Dict[str, Any]) -> Tuple[str, str]:
        """Returns (decision, reason); decision is include, attack-paper or exclude."""
        t, a = self.text(paper)
        x = (t + " " + a).strip()
        if not t:
            return "exclude", "no-title"

        hits = self.hard.hits(t)
        if hits:
            return "exclude", "E1:" + ",".join(hits[:2])
        if not self.threat.any(t):
            hits = self.soft.hits(t)
            if not hits and a:
                ah = self.soft.hits(a)
                hits = ah if len(ah) >= 2 else []
            if hits:
                return "exclude", "E2:" + ",".join(hits[:2])

        if not (self.platform.any(t) or self._count(self.platform, a) >= self.platform_min):
            return "exclude", "C1:no-platform"

        named_in_title = self.threat.any(t) or self.attack_word.any(t)
        if not (self.threat.any(x)
                or (self.attack_word.any(x) and self.context.any(x) and named_in_title)):
            return "exclude", "C2:no-physical-threat"

        t_def = t
        for _, p in self.perception_task.terms:
            t_def = p.sub(" ", t_def)
        if self.defense_title.any(t_def) or self.control_design.search(t):
            return INCLUDE, "C3:defense-in-title"
        if self.threat.any(t) or self.attack_word.any(t_def):
            return ATTACK_PAPER, "C3:attack-in-title"
        if a and len(self.defense_abstract.hits(a)) >= self.defense_min:
            return INCLUDE, "C3:defense-in-abstract"
        return "exclude", "C3:no-defense"

    def annotate(self, paper: Dict[str, Any]) -> Dict[str, str]:
        """Matched terms and approach tags, as columns for screening."""
        text = " ".join(self.text(paper)).strip()
        return {
            "hits_platform": "; ".join(self.platform.hits(text)),
            "hits_threat": "; ".join(self.threat.hits(text)),
            "hits_defense": "; ".join(self.defense_abstract.hits(text)),
            "tags": "; ".join(name for name, ts in self.tags.items() if ts.any(text)),
        }


@dataclass
class Query:
    id: str
    phase: str
    bulk: str
    relevance: str
    blocks: List[Any]


def build_queries(cfg: Dict[str, Any]) -> List[Query]:
    terms = cfg.get("terms") or {}
    out: List[Query] = []
    for q in cfg.get("queries") or []:
        resolved: List[List[str]] = []
        for b in q["blocks"]:
            # a nested list of block names is OR-merged into one group
            names = b if isinstance(b, list) else [b]
            merged: List[str] = []
            for n in names:
                merged.extend(t for t in resolve_block(terms, n) if t not in merged)
            resolved.append(merged)
        exclude: List[str] = []
        for n in q.get("exclude") or []:
            exclude.extend(resolve_block(terms, n))
        out.append(Query(
            id=q["id"],
            phase=q.get("phase", ""),
            bulk=compose_bulk_query(resolved, exclude),
            relevance=compose_relevance_query(resolved),
            blocks=q["blocks"],
        ))
    return out


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

class CachedClient:
    """HTTP client with a disk cache, retries and adaptive pacing. Credentials
    go on the session, so they stay out of the cache keys."""

    def __init__(self, pace: float, cache_dir: Optional[Path] = None,
                 refresh: bool = False):
        self.session = requests.Session()
        self.base_pace = pace
        self.pace = pace
        self.cache_dir = cache_dir
        self.refresh = refresh
        self.n_requests = 0
        self.n_cached = 0
        # neighbour lookups given up on; not cached, so a rerun retries them
        self.failed: List[str] = []

    def _cache_path(self, method: str, url: str, params: Dict[str, Any],
                    body: Any) -> Optional[Path]:
        if not self.cache_dir:
            return None
        h = hashlib.sha1(json.dumps([method, url, params, body], sort_keys=True)
                         .encode("utf-8")).hexdigest()
        return self.cache_dir / h[:2] / f"{h}.json"

    def _request(self, method: str, url: str, params: Dict[str, Any],
                 body: Any = None, max_tries: int = 8) -> Any:
        path = self._cache_path(method, url, params, body)
        if path and not self.refresh and path.exists():
            self.n_cached += 1
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        for attempt in range(max_tries):
            try:
                r = self.session.request(method, url, params=params, json=body, timeout=45)
            except requests.RequestException as e:
                wait = min(120, (2 ** attempt) * 3) + random.random() * 2
                print(f"  network error ({e}); retrying in {wait:.1f}s", file=sys.stderr)
                time.sleep(wait)
                continue

            if r.status_code == 429:
                retry_after = r.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else min(300, (2 ** attempt) * 5)
                if wait > 900:
                    # a daily budget, not a burst limit: waiting it out stalls the run
                    raise RuntimeError(f"rate limit budget exhausted for {url} "
                                       f"(resets in {wait / 3600:.1f}h)")
                wait += random.random() * 3
                # The unauthenticated pool is shared by all keyless clients, so
                # slow the steady-state rate too, not just this one request.
                self.pace = min(self.pace * 2, 20.0)
                print(f"  rate limited; sleeping {wait:.1f}s (pace now {self.pace:.1f}s)",
                      file=sys.stderr)
                time.sleep(wait)
                continue

            if r.status_code >= 500:
                wait = min(120, (2 ** attempt) * 3) + random.random() * 2
                print(f"  server error {r.status_code}; retrying in {wait:.1f}s", file=sys.stderr)
                time.sleep(wait)
                continue

            # 4xx other than 429 is a bad request, not a transient failure
            r.raise_for_status()
            self.n_requests += 1
            time.sleep(self.pace + random.random() * 0.5)
            self.pace = max(self.base_pace, self.pace * 0.9)
            data = r.json()
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(data, f)
            return data

        raise RuntimeError(f"Repeated failures for {url}")

    def _get(self, url: str, params: Dict[str, Any]) -> Any:
        return self._request("GET", url, params)


class S2Client(CachedClient):
    def __init__(self, api_key: Optional[str] = None, pace: float = 1.2,
                 cache_dir: Optional[Path] = None, refresh: bool = False):
        super().__init__(pace, cache_dir, refresh)
        self.api_key = api_key or os.environ.get("S2_API_KEY")
        if self.api_key:
            self.session.headers.update({"x-api-key": self.api_key})

    def bulk_search(self, query: str, year_range: str, limit: int = 0,
                    venues: Optional[str] = None) -> Tuple[List[Dict[str, Any]], int]:
        """Bulk endpoint: boolean syntax, paginated by continuation token. limit 0 = all.
        Returns the papers and the total S2 reports for the query."""
        out: List[Dict[str, Any]] = []
        token: Optional[str] = None
        total = 0
        while not limit or len(out) < limit:
            params = {"query": query, "fields": FIELDS, "year": year_range}
            if venues:
                params["venue"] = venues
            if token:
                params["token"] = token
            data = self._get(S2_BULK, params)
            total = data.get("total") or total
            batch = data.get("data") or []
            out.extend(batch)
            token = data.get("token")
            if not token or not batch:
                break
        return (out[:limit] if limit else out), total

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

    def neighbors(self, paper_id: str, direction: str, limit: int = 2000) -> List[Dict[str, Any]]:
        """direction: 'references' (backward) or 'citations' (forward)."""
        key = "citedPaper" if direction == "references" else "citingPaper"
        url = f"{S2_PAPER}/{paper_id}/{direction}"
        out: List[Dict[str, Any]] = []
        offset = 0
        while len(out) < limit:
            n = min(1000, limit - len(out))
            params = {"fields": FIELDS, "limit": n, "offset": offset}
            try:
                data = self._get(url, params)
            except (RuntimeError, requests.HTTPError) as e:
                print(f"  {direction} of {paper_id} failed ({e})", file=sys.stderr)
                self.failed.append(f"{direction}:{paper_id}")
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

    def match_title(self, title: str) -> Optional[Dict[str, Any]]:
        """Best S2 record for a title, or None if S2 has no close match."""
        try:
            data = self._get(S2_MATCH, {"query": title, "fields": FIELDS})
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                return None
            raise
        for p in data.get("data") or []:
            if title_similar(p.get("title"), title):
                return p
        return None

    def batch(self, ids: List[str]) -> List[Optional[Dict[str, Any]]]:
        """Look up papers by external id ('DOI:10.1145/...'); None where not found."""
        out: List[Optional[Dict[str, Any]]] = []
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            out.extend(self._request("POST", S2_BATCH, {"fields": FIELDS}, {"ids": chunk}))
        return out


class OpenAlexClient(CachedClient):
    """
    Citation graph for snowballing. Needs no key: single-work lookups are free
    and list queries cost one credit from a daily budget (1000 without a key,
    shared per IP; a free OPENALEX_API_KEY raises it). Neighbours are fetched
    in OR-batches, so a depth-1 snowball over ~100 roots costs ~100-200 credits.
    """

    def __init__(self, pace: float = 0.15, cache_dir: Optional[Path] = None,
                 refresh: bool = False):
        super().__init__(pace, cache_dir, refresh)
        key = os.environ.get("OPENALEX_API_KEY")
        if key:
            self.session.params = {"api_key": key}

    def resolve(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The OpenAlex work for a corpus row: by DOI (free), else by title."""
        try:
            if row.get("doi"):
                try:
                    return self._get(f"{OA_WORKS}/doi:{row['doi']}", {"select": OA_SELECT})
                except requests.HTTPError as e:
                    if e.response is None or e.response.status_code != 404:
                        raise
            # relevance search, not title.search: the latter needs every word,
            # so a subtitle missing from the OpenAlex record defeats it
            title = re.sub(r"[,|:\"]", " ", row.get("title") or "").strip()
            if not title:
                return None
            data = self._get(OA_WORKS, {"search": title, "per-page": 10,
                                        "select": OA_SELECT})
        except (RuntimeError, requests.HTTPError) as e:
            print(f"  OpenAlex lookup of '{row.get('title', '')[:60]}' failed ({e})",
                  file=sys.stderr)
            self.failed.append(f"resolve:{row.get('doi') or row.get('title')}")
            return None
        return next((w for w in data.get("results") or []
                     if title_similar(w.get("title"), row.get("title"))), None)

    def _list(self, flt: str, tag: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        page = 1
        while True:
            try:
                data = self._get(OA_WORKS, {"filter": flt, "per-page": 200,
                                            "page": page, "select": OA_SELECT})
            except (RuntimeError, requests.HTTPError) as e:
                print(f"  {tag} failed ({e})", file=sys.stderr)
                self.failed.append(tag)
                break
            batch = data.get("results") or []
            out.extend(batch)
            if len(batch) < 200 or page * 200 >= 10000:
                break
            page += 1
        return out

    def works(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Works by OpenAlex id (W...), 100 per credit."""
        ids = sorted(set(ids))
        out: List[Dict[str, Any]] = []
        for i in range(0, len(ids), 100):
            chunk = ids[i:i + 100]
            out.extend(self._list("openalex:" + "|".join(chunk), f"references:{chunk[0]}+"))
        return out

    def citing(self, ids: List[str]) -> List[Dict[str, Any]]:
        """Works citing any of the given ids."""
        ids = sorted(set(ids))
        out: List[Dict[str, Any]] = []
        for i in range(0, len(ids), 50):
            chunk = ids[i:i + 50]
            out.extend(self._list("cites:" + "|".join(chunk), f"citations:{chunk[0]}+"))
        return out


def oa_id(w: Dict[str, Any]) -> str:
    return (w.get("id") or "").rsplit("/", 1)[-1]


class DblpLookup:
    """DBLP keys for records at the enabled venues, by DOI and by title, so
    papers from sources without DBLP ids still get a key-based venue match."""

    def __init__(self, recs: List[Dict[str, Any]]):
        self.by_doi: Dict[str, str] = {}
        self.by_title: Dict[str, Tuple[str, int]] = {}
        for r in recs:
            ext = r["externalIds"]
            if ext.get("DOI"):
                self.by_doi[ext["DOI"].lower()] = ext["DBLP"]
            self.by_title.setdefault(normalize(r["title"]), (ext["DBLP"], r["year"]))

    def key(self, doi: str, title: str, year: Optional[int]) -> str:
        if doi and doi.lower() in self.by_doi:
            return self.by_doi[doi.lower()]
        hit = self.by_title.get(normalize(title))
        # a preprint usually predates its venue version by up to a year
        if hit and isinstance(year, int) and abs(hit[1] - year) <= 1:
            return hit[0]
        return ""


def openalex_to_s2(w: Dict[str, Any], dblp: Optional[DblpLookup]) -> Dict[str, Any]:
    """An OpenAlex work in the S2 record shape the rest of the pipeline uses."""
    doi = (w.get("doi") or "").replace("https://doi.org/", "")
    title = w.get("title") or ""
    year = w.get("publication_year")
    ext: Dict[str, str] = {"OpenAlex": oa_id(w)}
    if doi:
        ext["DOI"] = doi
    key = dblp.key(doi, title, year) if dblp else ""
    if key:
        ext["DBLP"] = key
    inv = w.get("abstract_inverted_index") or {}
    words = sorted((i, word) for word, pos in inv.items() for i in pos)
    source = ((w.get("primary_location") or {}).get("source") or {})
    return {
        "paperId": None,
        "title": title,
        "abstract": " ".join(word for _, word in words) or None,
        "venue": source.get("display_name") or "",
        "year": year,
        "authors": [{"name": (a.get("author") or {}).get("display_name", "")}
                    for a in w.get("authorships") or []],
        "externalIds": ext,
        "url": w.get("id", ""),
        "citationCount": w.get("cited_by_count"),
    }


# ---------------------------------------------------------------------------
# DBLP sweep
# ---------------------------------------------------------------------------

_ENTITY = re.compile(r"&([A-Za-z][A-Za-z0-9]*);")
_XML_ENTITIES = {"amp", "lt", "gt", "quot", "apos"}


def _expand_entities(line: str) -> str:
    if "&" not in line:
        return line

    def sub(m: re.Match) -> str:
        name = m.group(1)
        if name in _XML_ENTITIES:
            return m.group(0)
        cp = html.entities.name2codepoint.get(name)
        return chr(cp) if cp else " "
    return _ENTITY.sub(sub, line)


def iter_dblp_dump(path: Path, streams: Set[str], year_min: int,
                   year_max: int) -> Iterator[Dict[str, Any]]:
    """
    Stream article/inproceedings records for the given DBLP streams out of
    dblp.xml.gz without loading it. The dump declares its character entities
    (&uuml; etc.) in an external dblp.dtd that the stdlib parser does not load,
    so they are expanded to Unicode line by line before parsing.
    """
    parser = ET.XMLPullParser(events=("start", "end"))
    root: Optional[ET.Element] = None
    depth = 0
    with gzip.open(path, "rt", encoding="iso-8859-1") as f:
        for line in f:
            if line.startswith("<?xml") or line.startswith("<!DOCTYPE"):
                continue
            parser.feed(_expand_entities(line))
            for ev, el in parser.read_events():
                if ev == "start":
                    depth += 1
                    if root is None:
                        root = el
                    continue
                depth -= 1
                if depth != 1:
                    continue
                # a top-level record just closed
                key = el.get("key") or ""
                if el.tag in ("article", "inproceedings") \
                        and VenueIndex.dblp_stream(key) in streams:
                    year_s = el.findtext("year") or ""
                    year = int(year_s) if year_s.isdigit() else 0
                    if year_min <= year <= year_max:
                        t = el.find("title")
                        title = "".join(t.itertext()).strip().rstrip(".") if t is not None else ""
                        doi = ""
                        for ee in el.findall("ee"):
                            if ee.text and "doi.org/" in ee.text:
                                doi = ee.text.split("doi.org/", 1)[1]
                                break
                        yield {
                            "paperId": None,
                            "title": title,
                            "year": year,
                            "venue": "",
                            "externalIds": {"DBLP": key, **({"DOI": doi} if doi else {})},
                            "authors": [{"name": "".join(a.itertext())}
                                        for a in el.findall("author")],
                            "abstract": None,
                        }
                if root is not None:
                    root.clear()


def dblp_venue_records(path: Path, streams: Set[str], year_min: int, year_max: int,
                       cache_dir: Optional[Path], refresh: bool) -> List[Dict[str, Any]]:
    """All records at the given streams and years, cached per dump and selection
    (parsing the full dump takes several minutes)."""
    st = path.stat()
    sig = hashlib.sha1(json.dumps([str(path.resolve()), st.st_size, int(st.st_mtime),
                                   sorted(streams), year_min, year_max]).encode()).hexdigest()
    cache = cache_dir / f"dblp_sweep_{sig[:16]}.json" if cache_dir else None
    if cache and cache.exists() and not refresh:
        with open(cache, "r", encoding="utf-8") as f:
            return json.load(f)
    print(f"  parsing {path} (several minutes)...")
    recs = list(iter_dblp_dump(path, streams, year_min, year_max))
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(recs, f)
    return recs


def enrich_from_s2(client: S2Client, recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Replace DBLP records with their S2 records (abstract, citations, S2 id) where
    S2 has them, by DOI then by title. Unmatched records are kept as DBLP-only."""
    out: List[Dict[str, Any]] = []
    with_doi = [r for r in recs if r["externalIds"].get("DOI")]
    found = client.batch(["DOI:" + r["externalIds"]["DOI"] for r in with_doi]) if with_doi else []
    unresolved = [r for r in recs if not r["externalIds"].get("DOI")]
    for r, s in zip(with_doi, found):
        if s:
            out.append(_merge_dblp(s, r))
        else:
            unresolved.append(r)
    print(f"  {len(out)} resolved by DOI; matching {len(unresolved)} by title")
    for i, r in enumerate(unresolved, 1):
        try:
            s = client.match_title(r["title"])
        except RuntimeError as e:
            # persistent rate limiting: keep the DBLP record rather than abort the run
            print(f"  title match failed ({e}); keeping DBLP record", file=sys.stderr)
            s = None
        out.append(_merge_dblp(s, r) if s else r)
        if i % 50 == 0:
            print(f"  {i}/{len(unresolved)} title-matched")
    return out


def _merge_dblp(s2: Dict[str, Any], dblp: Dict[str, Any]) -> Dict[str, Any]:
    ext = dict(s2.get("externalIds") or {})
    ext.setdefault("DBLP", dblp["externalIds"]["DBLP"])
    return {**s2, "externalIds": ext}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

class Corpus:
    """
    Retained rows, deduplicated on every identifier a paper carries: S2 id,
    DOI, DBLP key, and (for titles long enough to be distinctive) the
    normalized title. The same paper reached through a preprint record, a
    DBLP record and a proceedings record therefore lands in a single row.
    """

    def __init__(self) -> None:
        self.rows: Dict[str, Dict[str, Any]] = {}
        self.alias: Dict[str, str] = {}

    @staticmethod
    def keys(p: Dict[str, Any]) -> List[str]:
        ext = p.get("externalIds") or {}
        ks: List[str] = []
        if p.get("paperId"):
            ks.append("s2:" + p["paperId"])
        if ext.get("DOI"):
            ks.append("doi:" + ext["DOI"].lower())
        if ext.get("DBLP"):
            ks.append("dblp:" + ext["DBLP"].lower())
        t = normalize(p.get("title"))
        if len(t) >= 40:
            ks.append("t:" + t)
        if not ks:
            ks.append("ty:" + t + "|" + str(p.get("year") or ""))
        return ks

    def find(self, p: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        for k in self.keys(p):
            if k in self.alias:
                return self.rows[self.alias[k]]
        return None

    def add(self, p: Dict[str, Any], row: Dict[str, Any]) -> None:
        ks = self.keys(p)
        self.rows[ks[0]] = row
        for k in ks:
            self.alias.setdefault(k, ks[0])

    def values(self) -> List[Dict[str, Any]]:
        return list(self.rows.values())

    def __len__(self) -> int:
        return len(self.rows)


def to_row(p: Dict[str, Any], venue: Optional[Venue], via: str, found_by: str,
           source: str, screener: Screener) -> Dict[str, Any]:
    ext = p.get("externalIds") or {}
    authors = ", ".join(a.get("name", "") for a in (p.get("authors") or []) if a.get("name"))
    # A name-only match to a venue that has a DBLP stream is suspicious: S2
    # reuses names across unrelated conferences (e.g. a control conference
    # recorded as "International Conference on Computer Aided Design").
    check = "verify" if venue and venue.dblp and via != "dblp" else ""
    decision, reason = screener.classify(p)
    return {
        "decision": decision,
        "reason": reason,
        "seed": False,
        "found_by": found_by,
        "source": source,
        "title": p.get("title", ""),
        "authors": authors,
        "year": p.get("year", ""),
        "venue_raw": p.get("venue", ""),
        "venue_matched": venue.short if venue else "",
        "venue_group": venue.group if venue else "",
        "venue_type": venue.type if venue else "",
        "venue_match_via": via,
        "venue_check": check,
        "citations": p.get("citationCount", ""),
        "doi": ext.get("DOI", ""),
        "dblp": ext.get("DBLP", ""),
        "arxiv": ext.get("ArXiv", ""),
        "s2_id": p.get("paperId", "") or "",
        "openalex": ext.get("OpenAlex", ""),
        "url": p.get("url", ""),
        **screener.annotate(p),
        "abstract": (p.get("abstract") or "").replace("\n", " "),
    }


def _add_or_tag(corpus: Corpus, p: Dict[str, Any], venue: Optional[Venue], via: str,
                found_by: str, source: str, screener: Screener) -> Optional[Dict[str, Any]]:
    """Add a paper, or record that another query also found it. Returns the row if added."""
    existing = corpus.find(p)
    if existing:
        if found_by not in existing["found_by"].split(";"):
            existing["found_by"] += f";{found_by}"
        return None
    row = to_row(p, venue, via, found_by, source, screener)
    corpus.add(p, row)
    return row


def included(row: Dict[str, Any]) -> bool:
    return row["decision"] == INCLUDE or row["seed"]


def seed_status(corpus: Corpus, cfg: Dict[str, Any]) -> Dict[str, Optional[Dict[str, Any]]]:
    rows = corpus.values()
    out: Dict[str, Optional[Dict[str, Any]]] = {}
    for seed_list in (cfg.get("seeds") or {}).values():
        for s in seed_list:
            out[s] = next((r for r in rows if title_similar(r["title"], s)), None)
    return out


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(cfg: Dict[str, Any], outdir: Path, dry_run: bool = False,
        refresh: bool = False, config_path: Optional[Path] = None) -> None:
    started = datetime.now(timezone.utc)
    meta = cfg.get("meta") or {}
    settings = cfg.get("settings") or {}
    year_min = int(meta.get("year_min", 2000))
    year_max = int(meta.get("year_max", 2026))
    year_range = f"{year_min}-{year_max}"
    per_query = int(settings.get("results_per_query", 0))
    require_venue = bool(settings.get("require_venue_match", True))
    cache_dir = Path(settings["cache_dir"]) if settings.get("cache_dir") else None

    index = build_venue_index(cfg)
    queries = build_queries(cfg)
    screener = Screener(cfg)

    print(f"Venues enabled: {len(index.venues)} across "
          f"{len(set(v.group for v in index.venues))} groups")
    print(f"Queries composed: {len(queries)}")
    print(f"Year range: {year_range}\n")

    if dry_run:
        for q in queries:
            print(f"[{q.id}] ({q.phase})")
            print(f"  {q.bulk}\n")
        return

    client = S2Client(cache_dir=cache_dir, refresh=refresh)
    if not client.api_key:
        print("WARNING: no S2_API_KEY set. Expect aggressive rate limiting.\n",
              file=sys.stderr)

    server_venues: Optional[str] = None
    if settings.get("server_venue_filter"):
        names = [v.name for v in index.venues if "," not in v.name]
        skipped = [v.short for v in index.venues if "," in v.name]
        server_venues = ",".join(names)
        if skipped:
            print(f"  server venue filter cannot send (comma in name): {', '.join(skipped)}",
                  file=sys.stderr)

    # Every venue-matched candidate, screened; included/attack/excluded are
    # split at output time so the exclusion reasons stay auditable.
    corpus = Corpus()
    seen_all: Set[str] = set()
    stats: List[Dict[str, Any]] = []

    for q in queries:
        print(f"=== [{q.id}] {q.phase} ===")
        try:
            papers, total = client.bulk_search(q.bulk, year_range, per_query, server_venues)
            source = "bulk"
        except RuntimeError as e:
            # only after repeated 429/5xx/network failures; a 4xx (malformed
            # query) propagates instead of silently becoming a different search
            print(f"  bulk failed ({e}); falling back to relevance search", file=sys.stderr)
            papers = client.relevance_search(q.relevance, year_range, per_query or 1000)
            total = len(papers)
            source = "relevance"

        n_venue = n_new = n_inc = 0
        for p in papers:
            seen_all.add(Corpus.keys(p)[0])
            venue, via = index.match(p)
            if venue is None and require_venue:
                continue
            n_venue += 1
            row = _add_or_tag(corpus, p, venue, via, q.id, source, screener)
            if row:
                n_new += 1
                n_inc += row["decision"] == INCLUDE

        truncated = len(papers) < total
        print(f"  fetched {len(papers)}/{total}, {n_venue} at venues, {n_new} new, "
              f"{n_inc} pass screening"
              + ("  (TRUNCATED: raise results_per_query)" if truncated else ""))
        stats.append({"query": q.id, "phase": q.phase, "source": source, "total": total,
                      "fetched": len(papers), "at_venues": n_venue, "new": n_new,
                      "included_new": n_inc, "truncated": truncated})

    # -----------------------------------------------------------------------
    # DBLP sweep
    # -----------------------------------------------------------------------
    sweep = settings.get("dblp_sweep") or {}
    dump = Path(sweep.get("dump_path", "data/dblp.xml.gz"))
    dblp_recs: Optional[List[Dict[str, Any]]] = None
    if sweep.get("enabled"):
        streams = set(index.by_dblp)
        if not dump.exists():
            print(f"\nWARNING: DBLP sweep enabled but {dump} not found; skipping. "
                  f"Download https://dblp.org/xml/dblp.xml.gz", file=sys.stderr)
        else:
            print(f"\n=== DBLP sweep over {len(streams)} venue streams ===")
            recs = dblp_recs = dblp_venue_records(dump, streams, year_min, year_max,
                                                  cache_dir, refresh)
            hits = [r for r in recs if screener.title_gate(r["title"])]
            new = []
            for r in hits:
                existing = corpus.find(r)
                if existing is None:
                    new.append(r)
                elif "dblp-sweep" not in existing["found_by"].split(";"):
                    existing["found_by"] += ";dblp-sweep"
            print(f"  {len(recs)} papers at enabled venues, {len(hits)} pass the title gate, "
                  f"{len(new)} not yet retrieved; enriching from S2")
            n_new = n_inc = 0
            for p in enrich_from_s2(client, new):
                venue, via = index.match(p)
                if venue is None:
                    # the DBLP key always maps to an enabled stream
                    venue, via = index.by_dblp.get(
                        VenueIndex.dblp_stream(p["externalIds"]["DBLP"])), "dblp"
                row = _add_or_tag(corpus, p, venue, via, "dblp-sweep", "dblp-sweep", screener)
                if row:
                    n_new += 1
                    n_inc += row["decision"] == INCLUDE
            print(f"  {n_new} new, {n_inc} pass screening")
            stats.append({"query": "dblp-sweep", "phase": "", "source": "dblp",
                          "total": len(recs), "fetched": len(hits), "at_venues": len(hits),
                          "new": n_new, "included_new": n_inc, "truncated": False})

    # Seed recall is measured here, before seeds or snowballing can add them:
    # a seed counts as found only if the systematic search retrieved it AND
    # the screening rules accept it.
    systematic = seed_status(corpus, cfg)

    # -----------------------------------------------------------------------
    # Seeds: always part of the corpus, and snowball roots
    # -----------------------------------------------------------------------
    print("\n=== seeds ===")
    for s, row in systematic.items():
        if row is None:
            try:
                p = client.match_title(s)
            except RuntimeError:
                p = None
            if not p:
                print(f"  seed not found in S2: {s}")
                continue
            venue, via = index.match(p)
            row = _add_or_tag(corpus, p, venue, via, "seed", "seed", screener) or corpus.find(p)
            print(f"  added seed not retrieved by the search: {s}")
        row["seed"] = True
        if row["decision"] != INCLUDE:
            print(f"  seed fails screening ({row['reason']}), kept as seed: {s}")

    # -----------------------------------------------------------------------
    # Snowballing: only from included papers, neighbours screened the same way
    # -----------------------------------------------------------------------
    snow = settings.get("snowball") or {}
    snow_rejects: Dict[str, int] = {}
    snow_client: CachedClient = client
    if snow.get("enabled"):
        directions = snow.get("directions", ["backward"])
        dir_map = {"backward": "references", "forward": "citations"}
        restrict = bool(snow.get("restrict_to_venues", True))
        apply_years = bool(snow.get("apply_year_range", True))
        max_depth = int(snow.get("max_depth", 1))
        neighbor_limit = int(snow.get("neighbor_limit", 2000))
        use_seeds = bool(snow.get("include_seeds", True))

        snow_source = snow.get("source", "openalex")
        roots = [r for r in corpus.values()
                 if r["decision"] == INCLUDE or (use_seeds and r["seed"])]
        print(f"\n=== snowballing ({snow_source}) from {len(roots)} included papers, "
              f"depth {max_depth} ===")

        def consider(p: Dict[str, Any], tag: str) -> bool:
            """Screen one neighbour into the corpus; True if it is included."""
            existing = corpus.find(p)
            if existing:
                if tag not in existing["found_by"].split(";"):
                    existing["found_by"] += f";{tag}"
                return False
            # The references/citations endpoints have no year parameter,
            # so the config window must be enforced here or the snowball
            # will reach back decades past year_min.
            if apply_years:
                yr = p.get("year")
                if not isinstance(yr, int) or yr < year_min or yr > year_max:
                    snow_rejects["off-year"] = snow_rejects.get("off-year", 0) + 1
                    return False
            venue, via = index.match(p)
            if venue is None and restrict:
                snow_rejects["off-venue"] = snow_rejects.get("off-venue", 0) + 1
                return False
            decision, reason = screener.classify(p)
            if decision not in (INCLUDE, ATTACK_PAPER):
                # not recorded row by row: neighbours are mostly far off-topic
                snow_rejects[reason] = snow_rejects.get(reason, 0) + 1
                return False
            _add_or_tag(corpus, p, venue, via, tag, "snowball", screener)
            return decision == INCLUDE

        added = 0
        if snow_source == "openalex":
            oa = snow_client = OpenAlexClient(cache_dir=cache_dir, refresh=refresh)
            if dblp_recs is None and dump.exists():
                dblp_recs = dblp_venue_records(dump, set(index.by_dblp), year_min,
                                               year_max, cache_dir, refresh)
            dblp = DblpLookup(dblp_recs) if dblp_recs else None
            works = [w for w in (oa.resolve(r) for r in roots) if w]
            print(f"  {len(works)}/{len(roots)} roots found in OpenAlex")
            expanded: Set[str] = set()
            for depth in range(1, max_depth + 1):
                works = [w for w in works if oa_id(w) not in expanded]
                expanded.update(oa_id(w) for w in works)
                suffix = f"@{depth}" if depth > 1 else ""
                next_works: List[Dict[str, Any]] = []
                for d in directions:
                    if d == "backward":
                        refs = [r.rsplit("/", 1)[-1] for w in works
                                for r in w.get("referenced_works") or []]
                        neigh = oa.works(refs)
                    elif d == "forward":
                        neigh = oa.citing([oa_id(w) for w in works])
                    else:
                        continue
                    n_inc = 0
                    for w in neigh:
                        if consider(openalex_to_s2(w, dblp), f"snowball:{d}{suffix}"):
                            n_inc += 1
                            next_works.append(w)
                    added += n_inc
                    print(f"  depth {depth} {d}: {len(neigh)} neighbours, {n_inc} included")
                works = next_works
        else:
            frontier = [r["s2_id"] for r in roots if r["s2_id"]]
            expanded = set()
            for depth in range(1, max_depth + 1):
                next_frontier: List[str] = []
                for i, pid in enumerate(frontier, 1):
                    if pid in expanded:
                        continue
                    expanded.add(pid)
                    for d in directions:
                        api_dir = dir_map.get(d)
                        if not api_dir:
                            continue
                        tag = f"snowball:{d}" + (f"@{depth}" if depth > 1 else "")
                        for p in client.neighbors(pid, api_dir, neighbor_limit):
                            if consider(p, tag):
                                added += 1
                                if p.get("paperId"):
                                    next_frontier.append(p["paperId"])
                    if i % 10 == 0:
                        print(f"  depth {depth}: {i}/{len(frontier)} expanded, {added} included")
                frontier = next_frontier
        print(f"  snowball included {added}")

    # -----------------------------------------------------------------------
    # Seed recall check
    # -----------------------------------------------------------------------
    seed_report = []
    for phase, seed_list in (cfg.get("seeds") or {}).items():
        for s in seed_list:
            sys_row = systematic[s]
            row = sys_row or seed_status(corpus, {"seeds": {"x": [s]}})[s]
            seed_report.append({
                "phase": phase,
                "seed": s,
                "retrieved_systematic": sys_row is not None,
                "included_systematic": sys_row is not None and sys_row["decision"] == INCLUDE,
                "screen_decision": row["decision"] if row else "",
                "screen_reason": row["reason"] if row else "",
                "found_by": row["found_by"] if row else "",
                "venue": row["venue_matched"] if row else "",
            })
    n_sys = sum(s["included_systematic"] for s in seed_report)

    # -----------------------------------------------------------------------
    # Output
    # -----------------------------------------------------------------------
    outdir.mkdir(parents=True, exist_ok=True)
    rows = corpus.values()
    inc_rows = [r for r in rows if included(r)]
    atk_rows = [r for r in rows if not included(r) and r["decision"] == ATTACK_PAPER]
    exc_rows = [r for r in rows if not included(r) and r["decision"] != ATTACK_PAPER]

    with open(outdir / "corpus.json", "w", encoding="utf-8") as f:
        json.dump(inc_rows, f, indent=2)

    def origin(r: Dict[str, Any]) -> str:
        return {"bulk": "queries", "relevance": "queries"}.get(r["source"], r["source"])

    if pd is not None:
        def frame(rs: List[Dict[str, Any]]) -> "pd.DataFrame":
            df = pd.DataFrame(rs)
            if not df.empty:
                df = df.sort_values(["venue_group", "year", "citations"],
                                    ascending=[True, False, False], na_position="last")
            return df

        df = frame(inc_rows)
        df.to_csv(outdir / "corpus.csv", index=False)
        frame(atk_rows).to_csv(outdir / "attack_papers.csv", index=False)
        frame(exc_rows).to_csv(outdir / "excluded.csv", index=False)

        pd.DataFrame(stats).to_csv(outdir / "query_stats.csv", index=False)
        pd.DataFrame(seed_report).to_csv(outdir / "seed_recall.csv", index=False)

        # PRISMA-style counts: screening outcome per origin, plus snowball
        # neighbours rejected before they were recorded
        screen = [{"origin": origin(r), "decision": "include" if included(r) else r["decision"],
                   "reason": "seed" if r["seed"] and r["decision"] != INCLUDE else r["reason"]}
                  for r in rows]
        screen += [{"origin": "snowball", "decision": "exclude", "reason": k}
                   for k, n in snow_rejects.items() for _ in range(n)]
        pd.DataFrame(screen).groupby(["origin", "decision", "reason"]).size() \
            .reset_index(name="n").to_csv(outdir / "screening_stats.csv", index=False)

        by_venue = df.groupby(["venue_group", "venue_matched"]).size() \
                     .reset_index(name="n") if not df.empty else pd.DataFrame()
        by_venue.to_csv(outdir / "venue_counts.csv", index=False)

    # queries as retrieved, for the appendix
    with open(outdir / "queries.txt", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(f"[{q.id}] ({q.phase})\n{q.bulk}\n\n")

    failed = client.failed + (snow_client.failed if snow_client is not client else [])
    cfg_bytes = config_path.read_bytes() if config_path and config_path.exists() \
        else json.dumps(cfg, sort_keys=True).encode()
    run_meta = {
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_sha1": hashlib.sha1(cfg_bytes).hexdigest(),
        "git_commit": _git_commit(),
        "s2_api_key": bool(client.api_key),
        "s2_requests": client.n_requests,
        "s2_cached_responses": client.n_cached,
        "snowball_source": snow.get("source", "openalex") if snow.get("enabled") else "",
        "snowball_requests": snow_client.n_requests if snow_client is not client else 0,
        "snowball_failed_lookups": failed,
        "cache_dir": str(cache_dir) if cache_dir else "",
        "candidates_screened": len(rows),
        "included": len(inc_rows),
        "attack_papers": len(atk_rows),
        "excluded": len(exc_rows),
        "seen_before_venue_filter": len(seen_all),
    }
    with open(outdir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    print("\n" + "=" * 60)
    print(f"screened:      {len(rows)} venue-matched candidates")
    print(f"included:      {len(inc_rows)} papers  -> corpus.csv")
    print(f"attack papers: {len(atk_rows)}  -> attack_papers.csv")
    print(f"excluded:      {len(exc_rows)}  -> excluded.csv (with reason)")
    print(f"seeds:         {n_sys}/{len(seed_report)} retrieved and included by the systematic search")
    for s in seed_report:
        if not s["included_systematic"]:
            print(f"  {s['seed'][:70]}: {s['screen_decision'] or 'not found'} "
                  f"{s['screen_reason']} ({s['found_by']})")
    print(f"S2 requests:   {client.n_requests} live, {client.n_cached} from cache")
    if snow_client is not client:
        print(f"OpenAlex:      {snow_client.n_requests} live, {snow_client.n_cached} from cache")
    if failed:
        print(f"INCOMPLETE:    {len(failed)} snowball lookups failed (rate limiting); "
              f"rerun the same command to retry only those (listed in run_meta.json)")
    print(f"written to:    {outdir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config.yaml"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--dry-run", action="store_true",
                    help="print composed queries and exit, no API calls")
    ap.add_argument("--refresh", action="store_true",
                    help="ignore cached API responses and the cached DBLP parse")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run(cfg, args.out, dry_run=args.dry_run, refresh=args.refresh, config_path=args.config)


if __name__ == "__main__":
    main()
