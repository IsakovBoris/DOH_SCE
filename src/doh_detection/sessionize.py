"""Optional time-gap session IDs for exploratory analysis.

The canonical dataset is flow-level. This helper assigns IDs without aggregating
or removing rows. The idle timeout is an explicit experiment choice, not a
property guaranteed by the source datasets.
"""

import hashlib
import json

import pandas as pd


SESSION_KEY = [
    "dataset",
    "_endpoint_a_ip",
    "_endpoint_a_port",
    "_endpoint_b_ip",
    "_endpoint_b_port",
]


def assign_session_ids(
    flows: pd.DataFrame,
    *,
    idle_timeout_seconds: int = 300,
    timestamp_format: str | None = None,
) -> pd.DataFrame:
    """Add deterministic bidirectional session IDs, splitting on idle gaps.

    Endpoint order is canonicalized, so reverse-direction records share a key.
    Rows are restored to their original order. A session starts after a gap
    greater than the timeout following the latest end time in that stream.
    """
    if idle_timeout_seconds <= 0:
        raise ValueError("idle_timeout_seconds must be positive")
    endpoint_columns = ["SourceIP", "DestinationIP", "SourcePort", "DestinationPort"]
    missing = [column for column in ["dataset", *endpoint_columns, "TimeStamp"] if column not in flows]
    if missing:
        raise ValueError(f"Missing columns required for sessionizing: {missing}")
    if "session_id" in flows.columns:
        raise ValueError("Input already contains session_id")

    result = flows.copy()
    timestamps = pd.to_datetime(
        result["TimeStamp"], format=timestamp_format, errors="coerce"
    )
    if timestamps.isna().any():
        raise ValueError(
            f"Could not parse {int(timestamps.isna().sum())} timestamps; "
            "supply timestamp_format if needed"
        )

    source_ip = result["SourceIP"].astype("string")
    destination_ip = result["DestinationIP"].astype("string")
    source_port = result["SourcePort"].astype("string")
    destination_port = result["DestinationPort"].astype("string")
    source_endpoint = list(zip(source_ip, source_port))
    destination_endpoint = list(zip(destination_ip, destination_port))
    swap = pd.Series(
        [destination < source for source, destination in zip(source_endpoint, destination_endpoint)],
        index=result.index,
    )

    work = result[["dataset"]].copy()
    work["_endpoint_a_ip"] = source_ip.where(~swap, destination_ip)
    work["_endpoint_a_port"] = source_port.where(~swap, destination_port)
    work["_endpoint_b_ip"] = destination_ip.where(~swap, source_ip)
    work["_endpoint_b_port"] = destination_port.where(~swap, source_port)
    work["_timestamp"] = timestamps
    work["_row"] = range(len(work))
    if "Duration" in result:
        duration = pd.to_numeric(result["Duration"], errors="coerce")
        if duration.isna().any() or duration.lt(0).any():
            raise ValueError("Duration must contain finite non-negative seconds")
        work["_flow_end"] = timestamps + pd.to_timedelta(duration, unit="s")
    else:
        work["_flow_end"] = timestamps
    work = work.sort_values(SESSION_KEY + ["_timestamp", "_row"], kind="stable")
    group_keys = [work[column] for column in SESSION_KEY]
    cumulative_end = work.groupby(SESSION_KEY, dropna=False, sort=False)["_flow_end"].cummax()
    previous_end = cumulative_end.groupby(group_keys, dropna=False, sort=False).shift()
    gaps = work["_timestamp"] - previous_end
    starts = gaps.isna() | (gaps.dt.total_seconds() > idle_timeout_seconds)
    work["_session_number"] = starts.groupby(group_keys, dropna=False, sort=False).cumsum().astype("int64")
    # Stable cryptographic IDs avoid Python's process-randomized built-in hash().
    keys = list(zip(*(work[column].astype("string").fillna("<NA>") for column in SESSION_KEY)))
    work["session_id"] = [
        hashlib.blake2b(
            json.dumps([*key, int(number)], ensure_ascii=False, separators=(",", ":")).encode(),
            digest_size=12,
        ).hexdigest()
        for key, number in zip(keys, work["_session_number"])
    ]
    result["session_id"] = work.set_index("_row")["session_id"].reindex(range(len(result))).to_numpy()
    return result
