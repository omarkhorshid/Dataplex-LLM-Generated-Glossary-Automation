import json
import logging
import os
import re
import sys
import time
from typing import Dict, List

import requests
from google.cloud import bigquery
from google.cloud import dataplex_v1
from google.cloud.dataplex_v1.types import EntryLink
from google.api_core import exceptions as gcloud_exceptions

from google import genai
from google.genai import types as genai_types
from google.protobuf import struct_pb2
from google.protobuf.json_format import MessageToDict, ParseDict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Job / environment configuration (Cloud Run jobs style)
# ---------------------------------------------------------------------------

# Job-defined env vars (built-in for Cloud Run jobs)
# See "Build and create a Python job in Cloud Run" quickstart
TASK_INDEX = os.getenv("CLOUD_RUN_TASK_INDEX", "0")
TASK_ATTEMPT = os.getenv("CLOUD_RUN_TASK_ATTEMPT", "0")

# User-defined env vars
PROJECT_ID = os.environ["PROJECT_ID"]
REGION = os.environ.get("REGION", "europe-west1")
GLOSSARY_ID = os.environ["GLOSSARY_ID"]

# Optional: driving input for this job
# Set either DATASET (project.dataset) or TABLE (project.dataset.table)
DATASET = os.getenv("DATASET")
TABLE = os.getenv("TABLE")
START_INDEX_ENV = os.getenv("START_INDEX", "0")

# Model + GenAI config
GENAI_MODEL = os.environ.get("GENAI_MODEL", "gemini-3-pro-preview")

genai_client = None

def _get_genai_client() -> genai.Client:
    """
    Lazy-init a google.genai client configured for Vertex AI.
    Uses the job's service account for auth.
    """
    global genai_client
    if genai_client is None:
        logger.info(f"Initializing GenAI client for project {PROJECT_ID}")
        genai_client = genai.Client(
            vertexai=True,
            project=PROJECT_ID,
            location="global",
        )
        logger.info("GenAI client initialized successfully")
    return genai_client


bq_client = bigquery.Client()
bg_client = dataplex_v1.BusinessGlossaryServiceClient()
catalog_client = dataplex_v1.CatalogServiceClient()


def _profile_table(table: bigquery.Table, max_examples: int = 20) -> Dict:
    fq_table = f"{table.project}.{table.dataset_id}.{table.table_id}"
    logger.info(f"Profiling table: {fq_table}")

    query = f"""
        SELECT *
        FROM `{fq_table}`
        TABLESAMPLE SYSTEM (1 PERCENT)
        LIMIT 1000
    """
    logger.debug(f"Running profiling query: {query}")
    rows_iter = bq_client.query(query).result()
    rows = list(rows_iter)
    logger.info(f"Retrieved {len(rows)} sample rows for profiling")

    profile = {}
    if not rows:
        logger.warning(f"No rows returned for table {fq_table}")
        return profile

    col_names = [field.name for field in table.schema]
    col_values: Dict[str, List] = {c: [] for c in col_names}

    for row in rows:
        for c in col_names:
            if len(col_values[c]) < max_examples:
                col_values[c].append(row.get(c))

    for field in table.schema:
        name = field.name
        values = [v for v in col_values[name] if v is not None]
        distinct = list({repr(v) for v in values})[:max_examples]
        profile[name] = {
            "type": field.field_type,
            "mode": field.mode,
            "example_values": distinct,
            "null_fraction": (
                1.0 - (len(values) / max(1, len(col_values[name])))
            ),
        }

    logger.info(f"Profiled {len(profile)} columns for table {fq_table}")
    return profile


def _build_prompt(table: bigquery.Table, profile: Dict, existing_terms: List[Dict]) -> str:
    fq_table = f"{table.project}.{table.dataset_id}.{table.table_id}"

    schema_lines = []
    for field in table.schema:
        col_profile = profile.get(field.name, {})
        examples = col_profile.get("example_values", [])
        schema_lines.append(
            f"- {field.name} ({field.field_type}, {field.mode}), "
            f"examples: {examples[:3]}"
        )

    table_desc = table.description or ""

    # Format existing terms for the prompt
    existing_terms_section = ""
    if existing_terms:
        terms_list = []
        for term in existing_terms:
            terms_list.append(
                f"  - {term['term_id']} ({term['display_name']}): {term['description']}"
            )
        existing_terms_section = f"""

Existing Glossary Terms:
The following terms already exist in the glossary. REUSE these term IDs when applicable instead of creating new ones:
{chr(10).join(terms_list)}
"""

    prompt = f"""
You are a data governance expert. I will give you the schema and sample values
of a BigQuery table. Your job is to propose **business glossary terms** and
definitions for Dataplex Universal Catalog and map them to columns.

Table:
  Fully qualified name: {fq_table}
  Description: {table_desc}

Columns:
{chr(10).join(schema_lines)}
{existing_terms_section}

Output a JSON object with this exact structure:

{{
  "terms": [
    {{
      "business_term_id": "customer",        // machine-friendly ID (no spaces)
      "display_name": "Customer",            // human-readable name
      "short_description": "One sentence.",
      "long_description": "Longer description, can be multiple sentences.",
      "columns": ["customer_id", "customer_name"]  // columns this term applies to
    }},
    ...
  ]
}}

Rules:
- **IMPORTANT**: If an existing glossary term matches the concept, REUSE its term_id exactly as shown above.
- Only create NEW term IDs if no existing term matches the concept.
- Reuse a single term for multiple columns that represent the same concept.
- short_description <= 200 characters, long_description <= 2000 characters.
- Only include columns that appear in the schema above.
"""
    return prompt


def _call_gemini_for_terms(table: bigquery.Table, profile: Dict, existing_terms: List[Dict]) -> List[Dict]:
    """
    Call Gemini via google.genai to generate business terms.
    Uses JSON mode by setting response_mime_type='application/json'.
    """
    fq_table = f"{table.project}.{table.dataset_id}.{table.table_id}"
    logger.info(f"Calling Gemini to generate business terms for {fq_table}")
    logger.info(f"Providing context of {len(existing_terms)} existing glossary terms")
    client = _get_genai_client()
    prompt = _build_prompt(table, profile, existing_terms)
    logger.debug(f"Prompt length: {len(prompt)} characters")

    contents = [
        genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=prompt)],
        )
    ]

    generate_config = genai_types.GenerateContentConfig(
        temperature=0.2,
        response_mime_type="application/json",
    )

    logger.info(f"Sending request to Gemini model: {GENAI_MODEL}")
    response = client.models.generate_content(
        model=GENAI_MODEL,
        contents=contents,
        config=generate_config,
    )
    logger.info("Received response from Gemini")

    # Prefer response.text (SDK convenience)
    text = getattr(response, "text", None)

    # Fallback: pull from first candidate / part
    if not text and getattr(response, "candidates", None):
        first = response.candidates[0]
        if getattr(first, "content", None) and getattr(first.content, "parts", None):
            for part in first.content.parts:
                if getattr(part, "text", None):
                    text = part.text
                    break

    if not text:
        logger.error(f"Gemini response had no text: {response}")
        raise RuntimeError(f"Gemini response had no text: {response}")

    logger.debug(f"Gemini response text length: {len(text)} characters")
    try:
        payload = json.loads(text)
    except Exception as e:
        logger.error(f"Failed to parse Gemini JSON: {e}, raw={text[:500]}...")
        raise RuntimeError(f"Failed to parse Gemini JSON: {e}, raw={text}")

    terms = payload.get("terms", [])
    logger.info(f"Generated {len(terms)} business terms from Gemini")
    return terms


def _sanitize_id(term_id: str) -> str:
    term_id = term_id.strip().lower()
    term_id = re.sub(r"[^a-z0-9-]+", "-", term_id)
    term_id = term_id.strip("-")
    if not term_id:
        term_id = "term"
    return term_id[:63]


def _glossary_name() -> str:
    return bg_client.glossary_path(PROJECT_ID, REGION, GLOSSARY_ID)


def _get_existing_glossary_terms() -> List[Dict]:
    """
    Retrieve all existing terms from the glossary.
    Returns a list of term summaries with id, display_name, and description.
    """
    logger.info("Retrieving existing glossary terms")
    parent = _glossary_name()
    existing_terms = []

    try:
        terms_iter = bg_client.list_glossary_terms(parent=parent)
        for term in terms_iter:
            # Extract term_id from the full name
            term_id = term.name.split("/")[-1]
            existing_terms.append({
                "term_id": term_id,
                "display_name": term.display_name,
                "description": term.description[:200] if term.description else "",
            })
        logger.info(f"Found {len(existing_terms)} existing glossary terms")
    except Exception as e:
        logger.warning(f"Failed to retrieve existing terms: {e}")

    return existing_terms


def _ensure_glossary_term(term_def: Dict) -> str:
    term_id = _sanitize_id(term_def["business_term_id"])
    parent = _glossary_name()
    term_name = f"{parent}/terms/{term_id}"
    logger.debug(f"Ensuring glossary term exists: {term_id}")

    try:
        bg_client.get_glossary_term(name=term_name)
        logger.info(f"Glossary term already exists: {term_id}")
        return term_name
    except gcloud_exceptions.NotFound:
        logger.info(f"Glossary term not found, creating: {term_id}")
        pass

    # Combine short and long descriptions into the single description field
    short_desc = term_def.get("short_description", "")
    long_desc = term_def.get("long_description", "")
    combined_desc = f"{short_desc}\n\n{long_desc}" if long_desc else short_desc

    glossary_term = dataplex_v1.GlossaryTerm(
        parent=parent,
        display_name=term_def.get("display_name", term_id),
        description=combined_desc.strip(),
    )

    request = dataplex_v1.CreateGlossaryTermRequest(
        parent=parent,
        term=glossary_term,
        term_id=term_id,
    )

    created = bg_client.create_glossary_term(request=request)
    logger.info(f"Created glossary term: {term_id}")
    return created.name


def _find_bq_entry_name(table: bigquery.Table) -> str:
    fq_table = f"{table.project}.{table.dataset_id}.{table.table_id}"
    logger.info(f"Searching for Dataplex entry for table: {fq_table}")
    location_name = f"projects/{PROJECT_ID}/locations/{REGION}"

    request = dataplex_v1.SearchEntriesRequest(
        name=location_name,
        query=f'fully_qualified_name:"{fq_table}" OR name:"{fq_table}"',
        page_size=1,
    )
    resp = catalog_client.search_entries(request=request)

    if not resp.results:
        logger.error(f"No Dataplex entry found for table {fq_table}")
        raise RuntimeError(f"No Dataplex entry found for table {fq_table}")

    result = resp.results[0]
    # `dataplex_entry` can be either a string or an Entry message; normalize to the entry name string.
    entry_name = None
    if isinstance(result.dataplex_entry, str):
        entry_name = result.dataplex_entry
    elif hasattr(result.dataplex_entry, "name"):
        entry_name = result.dataplex_entry.name
    elif hasattr(result, "relative_resource_name"):
        entry_name = result.relative_resource_name

    if not entry_name:
        logger.error(f"Search result missing entry name for table {fq_table}: {result}")
        raise RuntimeError(f"No Dataplex entry name found for table {fq_table}")

    logger.info(f"Found Dataplex entry for table: {entry_name}")
    return entry_name


def _dataplex_term_entry_name(glossary_term_name: str, table_entry_name: str) -> str:
    """
    Build the Dataplex Entry resource name that represents a glossary term.

    The Entry must live in the same project/location and the @dataplex
    entry group as other Dataplex system entries. The entry_id is the
    full GlossaryTerm resource name, normalized to use the same
    {project_id_or_number} and {location_id} as the table Entry.
    """
    # Example table_entry_name:
    #   projects/930010604898/locations/me-central2/entryGroups/@bigquery/entries/...
    table_parts = table_entry_name.split("/")
    if len(table_parts) < 4 or table_parts[0] != "projects" or table_parts[2] != "locations":
        raise ValueError(f"Unexpected table entry name format: {table_entry_name}")

    project = table_parts[1]   # project_id_or_number (typically number)
    location = table_parts[3]

    # Example glossary_term_name:
    #   projects/930010604898/locations/me-central2/glossaries/{GLOSSARY_ID}/terms/{TERM_ID}
    term_parts = glossary_term_name.split("/")
    if len(term_parts) < 6 or term_parts[0] != "projects" or term_parts[2] != "locations":
        raise ValueError(f"Unexpected glossary term name format: {glossary_term_name}")

    # Suffix after 'locations/{location}/', e.g. 'glossaries/.../terms/...'
    term_suffix = "/".join(term_parts[4:])

    # Entry ID is the *full* normalized term resource name:
    #   projects/{project}/locations/{location}/glossaries/.../terms/...
    entry_id = f"projects/{project}/locations/{location}/{term_suffix}"

    # Full Entry resource name under the @dataplex system entry group
    return (
        f"projects/{project}/locations/{location}"
        f"/entryGroups/@dataplex/entries/{entry_id}"
    )


def _get_auth_headers() -> Dict[str, str]:
    import google.auth.transport.requests
    import google.auth

    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    auth_req = google.auth.transport.requests.Request()
    credentials.refresh(auth_req)
    return {"Authorization": f"Bearer {credentials.token}"}


def _entry_group_from_entry_name(entry_name: str) -> str:
    """
    Given an entry name like:
      projects/1234567890/locations/me-central2/entryGroups/@bigquery/entries/...
    return the parent entry group:
      projects/1234567890/locations/me-central2/entryGroups/@bigquery
    """
    parts = entry_name.split("/")
    if len(parts) < 8:
        raise ValueError(f"Unexpected entry name format: {entry_name}")
    return "/".join(parts[:6])  # projects/{p}/locations/{loc}/entryGroups/{group}


def _attach_term_to_columns(
    table_entry_name: str,
    term_entry_name: str,
    term_id: str,
    columns: List[str],
):
    """
    Attach a glossary term to a table (and its columns) using EntryLinks
    of type 'definition'.

    - SOURCE = data asset entry (@bigquery)
        * entry-level: no `path` field
        * column-level: path="Schema.{COLUMN_NAME}"
    - TARGET = term entry (@dataplex)
    """

    logger.info(
        "Attaching term '%s' to %d columns via EntryLinks: %s",
        term_id,
        len(columns),
        columns,
    )

    # Normalize table entry name
    if not isinstance(table_entry_name, str):
        table_entry_name = getattr(table_entry_name, "name", None)
    if not table_entry_name:
        logger.error("Missing Dataplex entry name; cannot attach terms")
        raise RuntimeError("Table entry name is required to attach terms")

    # Normalize term entry name
    if not isinstance(term_entry_name, str):
        term_entry_name = getattr(term_entry_name, "name", None)
    if not term_entry_name:
        logger.error("Missing glossary term entry name; cannot attach terms")
        raise RuntimeError("Term entry name is required to attach terms")

    # Parent entry group that owns the SOURCE entry (@bigquery)
    parent_entry_group = _entry_group_from_entry_name(table_entry_name)
    logger.debug("EntryLink parent entry group: %s", parent_entry_group)

    # Optional: preflight check that SOURCE and TARGET entries exist
    try:
        src_entry = catalog_client.get_entry(name=table_entry_name)
        logger.debug(
            "Verified SOURCE entry exists: %s",
            getattr(src_entry, "name", table_entry_name),
        )
    except Exception as e:
        logger.error(
            "Failed to get SOURCE entry '%s' before creating EntryLinks: %s",
            table_entry_name,
            e,
            exc_info=True,
        )

    try:
        tgt_entry = catalog_client.get_entry(name=term_entry_name)
        logger.debug(
            "Verified TARGET term entry exists: %s",
            getattr(tgt_entry, "name", term_entry_name),
        )
    except Exception as e:
        logger.error(
            "Failed to get TARGET term entry '%s' before creating EntryLinks: %s",
            term_entry_name,
            e,
            exc_info=True,
        )

    # Fixed definition entry link type, as per docs
    definition_link_type = (
        "projects/dataplex-types/locations/global/entryLinkTypes/definition"
    )

    # If no columns -> create a table-level link (no path)
    if not columns:
        columns = ["__TABLE__"]

    for col in columns:
        # Build SOURCE EntryReference
        if col == "__TABLE__":
            # Entry-level: DO NOT set `path` at all
            source_ref = EntryLink.EntryReference(
                name=table_entry_name,
                type=EntryLink.EntryReference.Type.SOURCE,
            )
            link_suffix = "asset"
            column_path_for_log = ""
        else:
            # Column-level: path must be "Schema.{column_name}"
            column_path = f"Schema.{col}"
            source_ref = EntryLink.EntryReference(
                name=table_entry_name,
                type=EntryLink.EntryReference.Type.SOURCE,
                path=column_path,
            )
            link_suffix = col
            column_path_for_log = column_path

        # TARGET EntryReference: glossary term entry
        target_ref = EntryLink.EntryReference(
            name=term_entry_name,
            type=EntryLink.EntryReference.Type.TARGET,
        )

        entry_link_id = _sanitize_id(f"{term_id}-{link_suffix}")

        logger.info(
            "Creating definition EntryLink '%s' between table '%s' (path='%s') "
            "and term '%s'",
            entry_link_id,
            table_entry_name,
            column_path_for_log,
            term_entry_name,
        )

        entry_link = EntryLink(
            entry_link_type=definition_link_type,
            entry_references=[source_ref, target_ref],
        )

        request = dataplex_v1.CreateEntryLinkRequest(
            parent=parent_entry_group,
            entry_link_id=entry_link_id,
            entry_link=entry_link,
        )

        logger.debug(
            "EntryLink request: parent=%s, id=%s, source=%s (path=%r), target=%s",
            parent_entry_group,
            entry_link_id,
            table_entry_name,
            column_path_for_log,
            term_entry_name,
        )

        # Retry loop for transient Dataplex errors
        max_attempts = 5
        for attempt in range(1, max_attempts + 1):
            try:
                catalog_client.create_entry_link(request=request)
                logger.info(
                    "Successfully created definition EntryLink '%s' for term '%s' on '%s' (attempt %d/%d)",
                    entry_link_id,
                    term_id,
                    "<TABLE>" if col == "__TABLE__" else col,
                    attempt,
                    max_attempts,
                )
                break

            except gcloud_exceptions.AlreadyExists:
                logger.info(
                    "EntryLink '%s' already exists for term '%s' on '%s', skipping",
                    entry_link_id,
                    term_id,
                    "<TABLE>" if col == "__TABLE__" else col,
                )
                break

            except gcloud_exceptions.InternalServerError as e:
                wait_time = min(2 ** (attempt - 1), 30)
                logger.warning(
                    "Dataplex InternalServerError creating EntryLink '%s' for term '%s' on '%s' "
                    "(attempt %d/%d): %s. Retrying in %d seconds...",
                    entry_link_id,
                    term_id,
                    "<TABLE>" if col == "__TABLE__" else col,
                    attempt,
                    max_attempts,
                    str(e),
                    wait_time,
                )
                if attempt == max_attempts:
                    logger.error(
                        "Giving up on EntryLink '%s' after %d attempts due to repeated InternalServerError. "
                        "Continuing with next column/term.",
                        entry_link_id,
                        max_attempts,
                    )
                    break
                time.sleep(wait_time)

            except gcloud_exceptions.InvalidArgument as e:
                logger.error(
                    "InvalidArgument creating EntryLink '%s' for term '%s' on '%s': %s",
                    entry_link_id,
                    term_id,
                    "<TABLE>" if col == "__TABLE__" else col,
                    e,
                    exc_info=True,
                )
                # No point retrying InvalidArgument; move on to next column/term.
                break

            except Exception as e:
                logger.error(
                    "Unexpected error creating EntryLink '%s' for term '%s' on '%s': %s",
                    entry_link_id,
                    term_id,
                    "<TABLE>" if col == "__TABLE__" else col,
                    e,
                    exc_info=True,
                )
                break


# ------------ Single-table processing ------------ #

def process_table(table: bigquery.Table) -> int:
    """
    Run the full pipeline for a single table.
    Returns the number of terms created / used for this table.
    """
    fq_table = f"{table.project}.{table.dataset_id}.{table.table_id}"
    logger.info(f"Starting processing for table: {fq_table}")

    # 1) Profile
    logger.info(f"Step 1/6: Profiling table {fq_table}")
    profile = _profile_table(table)

    # 2) Get existing glossary terms
    logger.info(f"Step 2/6: Retrieving existing glossary terms")
    existing_terms = _get_existing_glossary_terms()

    # 3) Ask Gemini for business terms
    logger.info(f"Step 3/6: Generating business terms with Gemini for {fq_table}")
    terms = _call_gemini_for_terms(table, profile, existing_terms)
    if not terms:
        logger.warning(f"No terms generated for table {fq_table}")
        return 0

    # 4) Ensure glossary terms exist in Dataplex
    logger.info(f"Step 4/6: Ensuring {len(terms)} glossary terms exist in Dataplex")
    created_term_names = {}
    for t in terms:
        term_name = _ensure_glossary_term(t)
        created_term_names[t["business_term_id"]] = term_name

    # 5) Find the Dataplex Entry for this BigQuery table
    logger.info(f"Step 5/6: Finding Dataplex entry for {fq_table}")
    table_entry_name = _find_bq_entry_name(table)

    # Build a set of valid column names from the BigQuery schema
    schema_cols = {field.name for field in table.schema}
    logger.info(f"Table {fq_table} has schema columns: {sorted(schema_cols)}")

    # 6) Create EntryLinks from table columns to term entries
    logger.info(f"Step 6/6: Creating entry links for {len(terms)} terms")
    for t in terms:
        raw_term_id = t["business_term_id"]
        term_id = _sanitize_id(raw_term_id)
        glossary_term_name = created_term_names[raw_term_id]

        # Use table_entry_name to normalize project/location for the term entry
        term_entry_name = _dataplex_term_entry_name(
            glossary_term_name=glossary_term_name,
            table_entry_name=table_entry_name,
        )

        # Columns suggested by Gemini
        raw_cols = t.get("columns", []) or []

        # Keep only columns that actually exist in the schema
        cols = [c for c in raw_cols if c in schema_cols]

        if raw_cols and not cols:
            logger.warning(
                "Term '%s' suggested only non-existent columns %s; "
                "valid columns are %s. Creating table-level EntryLink instead.",
                raw_term_id,
                raw_cols,
                sorted(schema_cols),
            )
        elif raw_cols and len(cols) < len(raw_cols):
            missing = [c for c in raw_cols if c not in schema_cols]
            logger.warning(
                "Term '%s' suggested some non-existent columns %s; "
                "attaching only to valid columns %s.",
                raw_term_id,
                missing,
                cols,
            )

        _attach_term_to_columns(
            table_entry_name=table_entry_name,
            term_entry_name=term_entry_name,
            term_id=term_id,
            columns=cols,
        )

    logger.info(f"Successfully processed table {fq_table} with {len(terms)} terms")
    return len(terms)


# ------------ Cloud Run job entrypoint (replaces HTTP function) ------------ #

def main() -> None:
    """
    Cloud Run job entrypoint.

    Driven by env vars:
      - DATASET = "project.dataset"  (dataset mode, all tables)
      - TABLE   = "project.dataset.table" (single-table mode)
      - START_INDEX (optional, dataset mode, 0-based table index to start from)
    """
    logger.info(
        "Cloud Run job task #%s, attempt #%s starting...",
        TASK_INDEX,
        TASK_ATTEMPT,
    )

    dataset_str = DATASET
    table_str = TABLE

    if not dataset_str and not table_str:
        msg = "Must set either DATASET or TABLE environment variable"
        logger.error(msg)
        raise RuntimeError(msg)

    summary = {
        "status": "ok",
        "task_index": TASK_INDEX,
        "task_attempt": TASK_ATTEMPT,
        "mode": None,
    }

    # --------- Dataset mode: iterate over all tables --------- #
    if dataset_str:
        logger.info(f"Processing in DATASET mode: {dataset_str}")
        try:
            project, dataset_id = dataset_str.split(".")
        except ValueError:
            msg = f"Dataset must be in form project.dataset, got: {dataset_str}"
            logger.error(msg)
            raise RuntimeError(msg)

        try:
            start_index = int(START_INDEX_ENV)
        except (TypeError, ValueError):
            start_index = 0
        if start_index < 0:
            start_index = 0

        logger.info(f"Starting from table index: {start_index}")

        tables_iter = bq_client.list_tables(f"{project}.{dataset_id}")
        results = {}
        total_terms = 0
        tables_processed = 0
        total_tables_seen = 0

        for idx, tbl_item in enumerate(tables_iter):
            total_tables_seen += 1

            if idx < start_index:
                continue

            table_ref = f"{tbl_item.project}.{tbl_item.dataset_id}.{tbl_item.table_id}"
            logger.info(f"Processing table {idx}: {table_ref}")
            try:
                table = bq_client.get_table(table_ref)
                num_terms = process_table(table)
                logger.info(
                    "Table %s processed successfully with %d terms",
                    table_ref,
                    num_terms,
                )
                results[table_ref] = {
                    "terms": num_terms,
                    "status": "ok",
                    "index": idx,
                }
                total_terms += num_terms
            except Exception as e:
                logger.error(
                    "Error processing table %s: %s",
                    table_ref,
                    str(e),
                    exc_info=True,
                )
                results[table_ref] = {
                    "terms": 0,
                    "status": f"error: {e}",
                    "index": idx,
                }

            tables_processed += 1

        logger.info(
            "Dataset processing complete. Tables seen: %d, processed: %d, total terms: %d",
            total_tables_seen,
            tables_processed,
            total_terms,
        )

        summary.update(
            {
                "mode": "dataset",
                "dataset": dataset_str,
                "start_index": start_index,
                "total_tables_seen": total_tables_seen,
                "tables_processed": tables_processed,
                "total_terms": total_terms,
                "tables": results,
            }
        )

    # --------- Single-table mode --------- #
    else:
        logger.info(f"Processing in TABLE mode: {table_str}")
        try:
            project, dataset_id, table_id = table_str.split(".")
        except ValueError:
            msg = f"Table must be in form project.dataset.table, got: {table_str}"
            logger.error(msg)
            raise RuntimeError(msg)

        table = bq_client.get_table(f"{project}.{dataset_id}.{table_id}")
        num_terms = process_table(table)
        logger.info("Table processing complete with %d terms", num_terms)

        summary.update(
            {
                "mode": "table",
                "table": table_str,
                "num_terms": num_terms,
            }
        )

    # For Cloud Run jobs, printing JSON to stdout is enough; logs go to Cloud Logging.
    print(json.dumps(summary))


# ------------ Script entry point (Cloud Run jobs pattern) ------------ #

if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        # Same pattern as Python job quickstart: log structured error and exit 1
        message = (
            f"Task #{TASK_INDEX}, Attempt #{TASK_ATTEMPT} failed: {str(err)}"
        )
        print(json.dumps({"message": message, "severity": "ERROR"}))
        sys.exit(1)
