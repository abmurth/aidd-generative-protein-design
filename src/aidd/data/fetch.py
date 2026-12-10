"""Fetch antibody-antigen structures from the RCSB PDB.

Two steps, cached separately so neither is repeated needlessly:

1. Ask the RCSB search API for candidate entries (a manifest of PDB IDs).
2. Download each entry's mmCIF.

The search is deliberately broad -- full-text "antibody" plus resolution and
size filters. It will return entries that are not antibody-antigen complexes at
all. Those are rejected later, in :mod:`aidd.data.antibody`, by actually looking
for a heavy-chain V domain and a contacting antigen. Filtering structurally
rather than by keyword is the only way to know what you have.
"""

from __future__ import annotations

import gzip
import json
import logging
import ssl
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import certifi

log = logging.getLogger(__name__)

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DOWNLOAD_URL = "https://files.rcsb.org/download/{pdb_id}.cif.gz"

# A generic client string. Deliberately impersonal: it should not carry
# anything about who is running it.
USER_AGENT = "aidd-generative-protein-design/0.1 (research; python-urllib)"

DEFAULT_MANIFEST = Path("data/manifest.json")


def _search_query(
    text: str, max_resolution: float, min_protein_entities: int, max_residues: int, rows: int
) -> dict:
    return {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "full_text",
                    "parameters": {"value": text},
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": max_resolution,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                        "operator": "greater_or_equal",
                        "value": min_protein_entities,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.deposited_polymer_monomer_count",
                        "operator": "less_or_equal",
                        "value": max_residues,
                    },
                },
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": rows},
            "results_content_type": ["experimental"],
            "sort": [
                {
                    "sort_by": "rcsb_entry_info.resolution_combined",
                    "direction": "asc",
                }
            ],
        },
    }


def _ssl_context() -> ssl.SSLContext:
    """TLS context backed by certifi's CA bundle.

    Standalone Python builds (``uv python``, pyenv, python.org) often ship
    without access to the system trust store, so the default context fails
    verification on perfectly valid certificates. Pointing at certifi fixes it
    everywhere; disabling verification would "fix" it too, and must not be the
    answer for code that downloads and then parses files.
    """
    return ssl.create_default_context(cafile=certifi.where())


def _get(url: str, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        return resp.read()


def search_entries(
    text: str = "antibody",
    max_resolution: float = 3.0,
    min_protein_entities: int = 2,
    max_residues: int = 1200,
    rows: int = 1500,
) -> list[str]:
    """Return candidate PDB IDs, best resolution first.

    ``min_protein_entities >= 2`` admits both conventional Fab-antigen
    complexes (heavy + light + antigen) and nanobody-antigen complexes (a
    single VHH domain + antigen), which have no light chain. Requiring 3 would
    silently drop every nanobody -- and nanobodies are explicitly part of the
    large-molecule design problem.
    """
    query = _search_query(text, max_resolution, min_protein_entities, max_residues, rows)
    url = SEARCH_URL + "?" + urllib.parse.urlencode({"json": json.dumps(query)})
    payload = json.loads(_get(url))
    ids = [hit["identifier"] for hit in payload.get("result_set", [])]
    log.info(
        "RCSB %r (entities>=%d): %d of %d matching entries",
        text, min_protein_entities, len(ids), payload.get("total_count", 0),
    )
    return ids


# Two targeted searches rather than one broad one. Measured yields on a
# sample: requiring three protein entities (heavy + light + antigen) finds a
# usable complex about a quarter of the time, where allowing two is dominated
# by unbound Fab crystals -- those have a heavy and a light chain and nothing
# to bind, so they are rejected after being downloaded. The second query buys
# back the nanobody complexes that the first one's entity count excludes, since
# a VHH-antigen complex legitimately has only two chains.
QUERY_SPECS: tuple[dict, ...] = (
    {"text": "antibody", "min_protein_entities": 3, "rows": 2600},
    {"text": "nanobody", "min_protein_entities": 2, "rows": 650},
)


def write_manifest(
    path: Path = DEFAULT_MANIFEST,
    specs: tuple[dict, ...] | None = None,
    max_resolution: float = 3.0,
    max_residues: int = 1200,
) -> list[str]:
    """Run every search and record the union, so later runs are reproducible.

    Duplicates across queries are dropped while preserving order, which keeps
    the better-resolution entries near the front: a truncated download then
    still gets the best structures rather than an arbitrary slice.
    """
    specs = specs or QUERY_SPECS
    seen: dict[str, None] = {}
    per_query = {}
    for spec in specs:
        ids = search_entries(
            text=spec["text"],
            max_resolution=max_resolution,
            min_protein_entities=spec["min_protein_entities"],
            max_residues=max_residues,
            rows=spec.get("rows", 1500),
        )
        per_query[spec["text"]] = len(ids)
        for pdb_id in ids:
            seen.setdefault(pdb_id, None)

    ids = list(seen)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "specs": list(specs),
                "max_resolution": max_resolution,
                "max_residues": max_residues,
                "per_query_counts": per_query,
                "n_unique": len(ids),
                "pdb_ids": ids,
            },
            indent=2,
        )
        + "\n"
    )
    log.info("manifest: %d unique entries from %d queries", len(ids), len(specs))
    return ids


def read_manifest(path: Path = DEFAULT_MANIFEST) -> list[str]:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"no manifest at {path}; run `aidd fetch` to create one"
        )
    return json.loads(Path(path).read_text())["pdb_ids"]


def download_entry(pdb_id: str, cache_dir: Path, timeout: float = 60.0) -> Path | None:
    """Download one mmCIF into ``cache_dir``. Returns ``None`` on failure.

    Failures are logged and skipped rather than raised: one withdrawn or
    unavailable entry should not kill a 400-entry fetch.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{pdb_id.upper()}.cif"
    if out.exists() and out.stat().st_size > 0:
        return out
    try:
        raw = _get(DOWNLOAD_URL.format(pdb_id=pdb_id.upper()), timeout=timeout)
        out.write_bytes(gzip.decompress(raw))
        return out
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, EOFError) as exc:
        log.warning("could not download %s: %s", pdb_id, exc)
        return None


def download_all(
    pdb_ids: list[str], cache_dir: Path, limit: int | None = None
) -> list[Path]:
    """Download many entries, skipping the ones that fail."""
    paths = []
    for i, pdb_id in enumerate(pdb_ids[:limit] if limit else pdb_ids):
        path = download_entry(pdb_id, cache_dir)
        if path is not None:
            paths.append(path)
        if (i + 1) % 25 == 0:
            log.info("downloaded %d/%d", len(paths), i + 1)
    return paths
