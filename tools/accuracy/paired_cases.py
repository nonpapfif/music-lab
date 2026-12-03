"""Frozen paired metrics shared by coverage adapters."""


def paired_metrics(off, on):
    if off.keys() != on.keys():
        raise ValueError("Paired metrics differ")
    return {
        **{f"on/{k}": v for k, v in on.items()},
        **{
            f"gain/{k}": None if v is None or off[k] is None else v - off[k]
            for k, v in on.items()
        },
    }


def note_metrics(row):
    return {f"{k}_f1": row[k]["f1"] for k in ("onset", "offset")}
