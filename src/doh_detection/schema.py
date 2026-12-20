"""Canonical columns and labels for the DoH flow dataset."""

METADATA_COLUMNS = [
    "SourceIP",
    "DestinationIP",
    "SourcePort",
    "DestinationPort",
    "TimeStamp",
]

FEATURE_COLUMNS = [
    "Duration",
    "FlowBytesSent",
    "FlowSentRate",
    "FlowBytesReceived",
    "FlowReceivedRate",
    "PacketLengthVariance",
    "PacketLengthStandardDeviation",
    "PacketLengthMean",
    "PacketLengthMedian",
    "PacketLengthMode",
    "PacketLengthSkewFromMedian",
    "PacketLengthSkewFromMode",
    "PacketLengthCoefficientofVariation",
    "PacketTimeVariance",
    "PacketTimeStandardDeviation",
    "PacketTimeMean",
    "PacketTimeMedian",
    "PacketTimeMode",
    "PacketTimeSkewFromMedian",
    "PacketTimeSkewFromMode",
    "PacketTimeCoefficientofVariation",
    "ResponseTimeTimeVariance",
    "ResponseTimeTimeStandardDeviation",
    "ResponseTimeTimeMean",
    "ResponseTimeTimeMedian",
    "ResponseTimeTimeMode",
    "ResponseTimeTimeSkewFromMedian",
    "ResponseTimeTimeSkewFromMode",
    "ResponseTimeTimeCoefficientofVariation",
]

ANNOTATION_COLUMNS = ["family", "binary_label", "dataset", "attack_status"]
CANONICAL_COLUMNS = METADATA_COLUMNS + FEATURE_COLUMNS + ANNOTATION_COLUMNS
LABEL_COLUMN = "binary_label"
FAMILY_COLUMN = "family"
STATUS_COLUMN = "attack_status"
SPLIT_COLUMN = "split"

BENIGN_FAMILY = "normal"
BENIGN_STATUS = "benign"
KNOWN_FAMILIES = ("dns2tcp", "dnscat2", "iodine")
UNSEEN_FAMILIES = (
    "dnstt",
    "tcp-over-dns",
    "tuns",
    "PadCrypt",
    "Sisron",
    "Tinba",
    "Zloader",
)

EXPECTED_FAMILY_COUNTS = {
    "normal": 19807,
    "dns2tcp": 167486,
    "dnscat2": 35770,
    "iodine": 46580,
    "dnstt": 46080,
    "tcp-over-dns": 30040,
    "tuns": 29040,
    "PadCrypt": 840,
    "Sisron": 744,
    "Tinba": 1808,
    "Zloader": 820,
}

EXPECTED_ROWS = sum(EXPECTED_FAMILY_COUNTS.values())


def validate_columns(columns: list[str]) -> None:
    """Fail when a table does not match the canonical column order."""
    if columns != CANONICAL_COLUMNS:
        missing = [column for column in CANONICAL_COLUMNS if column not in columns]
        extra = [column for column in columns if column not in CANONICAL_COLUMNS]
        raise ValueError(
            "Canonical schema mismatch. "
            f"Missing: {missing}; extra: {extra}; order matches: {not missing and not extra}."
        )
