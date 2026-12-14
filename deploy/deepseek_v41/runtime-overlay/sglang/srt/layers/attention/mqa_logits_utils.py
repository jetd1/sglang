"""Memory budget for fp32 MQA logits; upstream #39095 (7b67a9664).

The dense-prefill adapter uses an explicit score budget. Adding this helper
alone does not enable the upstream paged planner or free-memory queries.
"""

from __future__ import annotations

from typing import Optional

from sglang.srt.utils.common import ceil_div

MQA_LOGITS_BYTES_PER_ELEM = 4
MQA_LOGITS_ROW_ALIGN_ELEMS = 256


def mqa_logits_row_bytes(num_cols: int) -> int:
    aligned_cols = (
        ceil_div(num_cols, MQA_LOGITS_ROW_ALIGN_ELEMS) * MQA_LOGITS_ROW_ALIGN_ELEMS
    )
    return aligned_cols * MQA_LOGITS_BYTES_PER_ELEM


def mqa_logits_rows_per_chunk(
    *, num_rows: int, row_bytes: int, budget_bytes: int
) -> Optional[int]:
    """Rows fitting the budget; None when the entire score matrix fits."""
    if num_rows * row_bytes <= budget_bytes:
        return None
    rows = max(budget_bytes // max(row_bytes, 1), 1)
    return int(rows) if rows < num_rows else None
