"""
Helpers for BAW API interactions for agile modelling
"""
import concurrent.futures
import math
import logging
import random
from . import baw_api
import csv
import os
from pathlib import Path
import json
from typing import Any, Union

from baw_helpers.settings import baw_settings
from baw_helpers.utils import stable_hash



log = logging.getLogger(__name__)


def simple_filter(
    project_ids: int | list | None = None,
    region_ids: int | list | None = None,
    site_ids: int | list | None = None,
    arids: int | list | None = None,
    filter_params: dict | None = None):
    """Helper to create a simple filter for BAW API queries."""
    if filter_params is None:
        filter_params = {}

    def add_filter_param(param_name, param_value):
        if type(param_value) is int:
            filter_params[param_name] = {
                "eq": param_value
            }
        elif isinstance(param_value, (list, set, tuple)) and len(param_value) > 0:
            filter_params[param_name] = {
                "in": param_value
            }
            

    add_filter_param("projects.id", project_ids)
    add_filter_param("regions.id", region_ids)
    add_filter_param("sites.id", site_ids)
    add_filter_param("id", arids)
    if len(filter_params) == 0:
        raise ValueError("At least one filter parameter must be provided.")
    
    return {
        "filter": filter_params
    }

def wrap_filter(filter_params: dict) -> dict:
    """Accept bare dict or {'filter': {...}}; return full payload."""
    return filter_params if "filter" in filter_params else {"filter": filter_params}


def sample_filter_pages(
    api,                       
    model: str,
    filter_params: dict,
    save_path: str | Path,        
    page_size: int = 500,
    limit: int | None = None,
    use_cache: bool = True,
    workers: int = 4,
    *,
    pretty: bool = True,
) -> tuple[Any | None, Path]:
    """
    Fetch filtered results with per-page and full-result caching.

    When ``limit`` is provided and smaller than the total result count, this
    function fetches a bounded number of evenly spaced pages rather than every
    page. This keeps large result sets responsive while still sampling across
    the full filtered dataset.

    Returns:
            (data, path) where:
                - data is a list of items or None on failure
                - path is the full cache file path (even if not written due to failure)

    Notes:
        - Hash is computed over the full payload (filter, model, page_size, limit).
        - The first page is fetched to determine total pages.
        - Remaining pages are fetched concurrently when workers > 1.
        - Each page is cached under a page file; the combined result is cached too.
    """

    if page_size > 500:
        page_size = 500  # enforce max page size to prevent server error (baw server limits filter page to 500, I think)

    payload = wrap_filter(filter_params)
    basis = {"filter_payload": payload, "model": model, "page_size": page_size, "limit": limit}
    # 3 bytes = 6 hex chars for ~16m possible values. 
    h = stable_hash(basis, digest_size=3)  # deterministic across key order/types
    out_dir = Path(save_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{model}_{h}.json"
    pages_dir = out_dir / f"{model}_{h}_pages_{page_size}"
    pages_dir.mkdir(parents=True, exist_ok=True)


    if use_cache and out_file.exists():
        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
        except Exception:
            data = None  # corrupted cache; caller can decide what to do
        return data, out_file

    all_items = []
    cur_page = 1
    total_pages = None # unknown until we get the 1st page

    def load_or_fetch_page(page_num: int, fetch_index: int | None = None, fetch_total: int | None = None) -> dict | None:
        current_qsp = {"page": page_num, "items": page_size}
        of_str = f" of ~{total_pages}" if total_pages else ""
        fetch_str = f" [{fetch_index}/{fetch_total}]" if fetch_index is not None and fetch_total is not None else ""
        page_file = pages_dir / f"page_{page_num}.json"
        page_response = None

        if use_cache and page_file.exists():
            try:
                page_response = json.loads(page_file.read_text(encoding="utf-8"))
                log.info(
                    "Loaded cached page %s%s%s for model '%s' with filter hash %s...",
                    page_num,
                    of_str,
                    fetch_str,
                    model,
                    h,
                )
            except Exception:
                page_response = None

        if page_response is None:
            log.info("Fetching page %s%s%s for model '%s' with filter hash %s...", page_num, of_str, fetch_str, model, h)
            page_response = api.baw_filter(model, payload, qsp=current_qsp)
            if page_response is None:
                return None

            with page_file.open("w", encoding="utf-8") as f:
                if pretty:
                    json.dump(page_response, f, ensure_ascii=False, indent=2)
                else:
                    json.dump(page_response, f, ensure_ascii=False, separators=(",", ":"))

        return page_response

    first_page_response = load_or_fetch_page(cur_page)
    if first_page_response is None:
        return None, out_file

    # Figure out which pages to fetch to get a bounded sample while still
    # spreading out across the dataset.
    total_items = first_page_response["meta"]["paging"]["total"]
    total_pages = (total_items + page_size - 1) // page_size
    log.info("Page %s fetched: %s items (total %s)", cur_page, len(first_page_response.get("data", [])), total_items)

    new_items = first_page_response.get("data", [])
    all_items.extend(new_items)
    if len(new_items) < page_size:
        total_pages = cur_page

    # Generate the list of page numbers we will fetch. Page 1 is already loaded.
    if limit is None or total_items <= limit:
        page_numbers = list(range(cur_page + 1, total_pages + 1))
    else:
        target_pages = max(1, math.ceil(limit / page_size))
        if target_pages == 1:
            page_numbers = []
        else:
            sampled_pages = {
                int(round(1 + i * (total_pages - 1) / (target_pages - 1)))
                for i in range(target_pages)
            }
            sampled_pages.discard(cur_page)
            page_numbers = sorted(sampled_pages)

    page_results: dict[int, dict] = {}
    if page_numbers:
        if workers is None or workers < 1:
            workers = 1

        if workers == 1:
            for fetch_idx, page_num in enumerate(page_numbers, start=2):
                page_response = load_or_fetch_page(page_num, fetch_index=fetch_idx, fetch_total=len(page_numbers) + 1)
                if page_response is None:
                    return None, out_file
                page_results[page_num] = page_response
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                futures = {
                    executor.submit(load_or_fetch_page, page_num, fetch_idx, len(page_numbers) + 1): page_num
                    for fetch_idx, page_num in enumerate(page_numbers, start=2)
                }
                for future in concurrent.futures.as_completed(futures):
                    page_num = futures[future]
                    try:
                        page_response = future.result()
                    except Exception:
                        return None, out_file
                    if page_response is None:
                        return None, out_file
                    page_results[page_num] = page_response

    for page_num in sorted(page_results):
        new_items = page_results[page_num].get("data", [])
        all_items.extend(new_items)
        # if len(new_items) < page_size:
        #     break

    with out_file.open("w", encoding="utf-8") as f:
        if pretty:
            json.dump(all_items, f, ensure_ascii=False, indent=2)
        else:
            json.dump(all_items, f, ensure_ascii=False, separators=(",", ":"))

    return all_items, out_file


def get_random_audio_recordings(
    api,
    filter_params: dict,
    save_dir: str | Path,
    *,
    limit: int = 10,
    seed: int = 42,
    order_by: str = "created_at",
    order_direction: str = "desc",
    use_cache: bool = True,
) -> tuple[list[dict], Path]:
    """
    Fetch a cached sampled pool of recordings for the filter, then return a
    deterministic random subset.

    The sampled pool is built from evenly spaced filter pages rather than the
    entire result set when ``limit`` is smaller than the total number of
    recordings. We intentionally fetch more than ``limit`` candidates before
    subsetting so the final random sample is not constrained to a single page.
    """

    payload = wrap_filter(filter_params)

    if "projection" not in payload:
        payload["projection"] = {
            "include": [
                "id",
                "site_id",
                "canonical_file_name",
                "sites.name",
                "regions.name",
                "regions.id",
                "duration_seconds",
            ]
        }

    if "sorting" not in payload:
        payload["sorting"] = {
            "order_by": order_by,
            "direction": order_direction,
        }

    recordings, cache_path = sample_filter_pages(
        api=api,
        model="audio_recordings",
        filter_params=payload,
        save_path=save_dir,
        page_size=500,
        limit=limit * 5,  # fetch more than needed to allow for randomness while still being efficient
        use_cache=use_cache,
    )

    if not recordings:
        raise ValueError("No data found in response (or cached file) for audio_recordings filter")

    if not isinstance(recordings, list):
        raise ValueError("Unexpected response format: 'data' is not a list")

    # Deterministic shuffle preserving ordering
    n = len(recordings)
    if limit >= n or limit < 0:
        return recordings, cache_path
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(n), limit))
    out = [recordings[i] for i in idxs]

    return out, cache_path


def get_embeddings(
    baw_api,
    audio_recording_id: list,
    analysis_job_id: int,
    destination_file=None,
    analysis_name="perch-embeddings_4"
    ):
    """
    There might be a better way to do this but:
    requests metatadata about an audio recording id for an analysis job
    which returns the path to the actual emebddings file. 
    we then download the embeddings file. 
    """

    metadata_endpoint = lambda ajid, arid: f'/analysis_jobs/{ajid}/results/{arid}/{analysis_name}'

    aj_meta = baw_api.get(metadata_endpoint(analysis_job_id, audio_recording_id))

    try:
      path = aj_meta.get("data").get("children", [])[0]['path']
    except (AttributeError, IndexError):
        return None

    result = baw_api.download(path, destination_file)

    log.info(result)

    return result


def get_analysis_count(
    baw_api,
    filter_params: dict | bool,
    *,
    analysis_job_id: int,
    analysis_identifier: str,
) -> dict[str, int]:
    """Count recordings and successful analysis items for a recording filter."""
    if filter_params is False:
        recording_filter = {}
    else:
        filter_payload = wrap_filter(filter_params)
        recording_filter = filter_payload["filter"]

    recordings = baw_api.baw_filter(
        model="audio_recordings",
        filter_params={
            "filter": recording_filter,
            "projection": {"include": ["id"]},
        },
        qsp={"page": 1, "items": 1},
    )
    analyses = baw_api.baw_filter(
        model=f"analysis_jobs/{analysis_job_id}/items",
        filter_params={
            "filter": {
                **recording_filter,
                "scripts.analysis_identifier": {"eq": analysis_identifier},
                "status": {"eq": "finished"},
                "result": {"eq": "success"},
            },
            "projection": {"include": ["audio_recording_id"]},
        },
        qsp={"page": 1, "items": 1},
    )

    try:
        audio_recording_count = int(recordings["meta"]["paging"]["total"])
        analysis_count = int(analyses["meta"]["paging"]["total"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("BAW count response did not include paging totals.") from exc

    return {
        "audio_recording_count": audio_recording_count,
        "analysis_count": analysis_count,
    }


def get_embedding_counts(
    baw_api,
    filter_params: dict,
    analysis_job_id: int=3,
    analysis_name="perch-embeddings_4"):
    """
    For a particular filter (e.g., project, region, site), get counts of
    audio recordings and counts of embeddings.
    """
    recordings = baw_api.baw_filter(model="audio_recordings", filter_params=filter_params)
    results = baw_api.baw_filter(model=f"analysis_jobs/{analysis_job_id}/items", filter_params=filter_params)
    num_recordings = recordings['meta']['paging']['total']
    num_embeddings = results['meta']['paging']['total']
    return recordings, results

    # print(f"Found {len(recordings.get('data', []))} audio recordings.")
    # print(f" Found {len(results.get('data', []))} embeddings.")


def get_events_for_sites_old(baw_api, filter_params, tags=None):
    """Get any audio recordings that have events for a specific region.
    region_index is the index of the region in the regions list.
    @param num: maximum number of audio recordings to get.

    This we can only use site_ids, so we need to get those if project or region ids are provided.
    """
    
    # 
    site_id = filter_params.get("site_id")
    project_id = filter_params.get("project_id")
    region_id = filter_params.get("region_id")

    if site_id is None:
        site_filter = {}
        if project_id is not None:
            site_filter["projects.id"] = {"in": project_id}
        elif region_id is not None:
            site_filter["regions.id"] = {"in": region_id}
        else:
            raise ValueError("Either site_id, project_id or region_id must be provided.")
        sites = baw_api.post("/sites/filter?disable_paging=true", data={"filter": site_filter})
        site_id = [site["id"] for site in sites.get("data", [])]
        
    # this is too slow and times out for lots of sites
    ae_filter = {
        "audio_recordings.site_id": {"in": site_id}
    }

    if tags is not None:
        if isinstance(tags, str):
            tags = [tags]
        ae_filter['tags.text'] = { "in": tags }

    response = baw_api.post("/audio_events/filter?disable_paging=true", data={"filter": ae_filter})
    # maybe site by site? or if not then paging, but that is complicated


    return response.get("data", [])


def get_events_for_sites(baw_api, filter_params, tags=None):
    """
    Get audio_events for the filter_params provided.
    If tags is provided, only get events with those tags.
    Include verification summary. 
    If filter_params is False, no filter constraints are applied (fetch all events for the given tags).
    """
    
    # Special case: False means no filter constraints
    if filter_params is False:
        ae_filter = {}
    else:
        ae_filter = filter_params.copy()

        if "filter" in ae_filter:
            ae_filter = ae_filter["filter"]

    if tags is not None:
        if isinstance(tags, str):
            tags = [tags]
        ae_filter['tags.text'] = { "in": tags }

    data = {"filter": ae_filter, 
            "projection": {
            "only": [
                "id",
                "audio_recording_id",
                "start_time_seconds",
                "end_time_seconds",
                "provenance_id",
                "score",
                "taggings"
            ],
            "add": [
                "verification_summary"
            ]
        }
    }

    response = baw_api.post("/audio_events/filter?disable_paging=true", data=data)
    # maybe site by site? or if not then paging, but that is complicated

    events =  response.get("data", [])

    tag_ids = list(set([tagging['tag_id'] for event in events for tagging in event.get('taggings', [])]))

    tags = baw_api.tags.get_by_ids(tag_ids)

    for event in events:
        for tagging in event.get('taggings', []):
            tagging['tag'] = tags.get(tagging['tag_id'], None)

    return events




def get_verifications_for_sites(api, event_ids=None, filter_params=None):
    """Gets any audio recordings that have verifications so that we can exclude non-verified machine-generated events.
    """

    if event_ids is None:

        if filter_params is None:
            raise ValueError("Either event_ids or filter_params must be provided.")
        else:
            # first get all audio events for the target
            events = get_events_for_sites(api,filter_params)
            event_ids = [event["id"] for event in events]

    endpoint = f"/verifications/filter?disable_paging=true"
    filter_params = {
        "audio_event_id": {"in": event_ids}
    }
    response = api.post(endpoint, data={"filter": filter_params})

    return response.get("data", [])



def get_untagged_events(api, filter_params, save_path=None, domain=None):
    """
    For each event returned by the filter, check if it has any taggings. If not, add it to a list of untagged events.
    For each untagged event, add a link to the event on the website. Save the list of untagged events as a csv file with columns: id, audio_recording_id
    """
    if domain is None:
        domain = baw_settings.default_website

    events = get_events_for_sites(api, filter_params)

    # remove events that have no taggings
    events_without_taggings = [event for event in events if 'taggings' not in event or len(event['taggings']) == 0]

    # for each event dict in the events list of dicts, only keep the following keys: id, audio_recording_id, start_time_seconds, end_time_seconds
    events_without_taggings = [{key: event[key] for key in ['id', 'audio_recording_id', 'start_time_seconds', 'end_time_seconds']} for event in events_without_taggings]

    # for each item, add a link, which is https://www.ecosounds.org/listen/audio_recordings/{audio_recording_id}/events/{id}
    for event in events_without_taggings:
        # start is the start_time_seconds rounded down to the nearest 30 seconds
        start = int(event['start_time_seconds'] - (event['start_time_seconds'] % 30))
        end = start + 30
        event['link'] = f"{domain}/listen/{event['audio_recording_id']}?start={start}&end={end}"

    # save as csv file
    if save_path is not None:

        with open(save_path, 'w', newline='') as csvfile:
            fieldnames = ['id', 'audio_recording_id', 'start_time_seconds', 'end_time_seconds', 'link']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            for event in events_without_taggings:
                writer.writerow(event)
        log.info(f"Saved {len(events_without_taggings)} untagged events to {save_path}")
    
    return events_without_taggings


def canonical_file_name_to_source(file_name: str, base_url=None) -> str:
    """Convert a file name to a source URL."""
    if base_url is None:
        base_url = baw_settings.default_api
    # Assuming the file name is in the format 'file_id_offset.parquet'
    stem = Path(file_name).stem
    parts = stem.split('_')
    if len(parts) < 2:
        raise ValueError(f"Invalid file name format: {file_name}")
    arid = parts[-1]
    # no trailing slash!!
    return f"{base_url}/audio_recordings/{arid}/original"


def annotation_upload_csv(api, filepath_to_csv, provenance_id, import_name, commit='true'):

    event_import_endpoint = "/audio_event_imports"
    # check if they have a event_import we can use

    # todo sort by created_at desc
    existing_imports = api.baw_filter('audio_event_imports', filter_params={'name': {'eq': import_name}})
    existing_imports = existing_imports.get('data', [])
    if existing_imports and len(existing_imports) > 0:
        import_id = existing_imports[0]['id']
    else:
        # create a new import
        data = {
            "name": import_name,
            "description": "Import for recognizer workshop",
        }
        response = api.post(event_import_endpoint, data=data)
        if response and 'data' in response:
            import_id = response['data']['id']
        else:
            log.error("Failed to create a new audio_event_import record.")
            return

    event_file_upload_endpoint = f"/audio_event_imports/{import_id}/files"

    filepath_to_csv = Path(filepath_to_csv)  

    try:
        with open(filepath_to_csv, 'rb') as f:
            files_payload = {
                "audio_event_import_file[file]": (filepath_to_csv.name, f, 'text/csv')
            }
            params = {
                'provenance_id': provenance_id,
                'commit': commit
            }

            log.info(f"Uploading '{filepath_to_csv.name}' to the '{event_file_upload_endpoint}' endpoint...")
            
            try:
                response = api.post_files(
                    endpoint=event_file_upload_endpoint,
                    files=files_payload,
                    params=params
                )
            except Exception as e:
                log.error(f"An error occurred during the upload: {e}")
                return
        


            log.info("\n--- API Response ---")
            if response:
                api.print_response(response)
            else:
                log.error("Upload failed. Check the error messages above.")

            return response

    except FileNotFoundError:
        log.error(f"ERROR: The file was not found at the path: {filepath_to_csv}")
    except Exception as e:
        log.error(f"An unexpected error occurred: {e}")
