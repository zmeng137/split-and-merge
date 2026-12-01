# Sycamore Horizontal and Vertical Blocking

`partition_program.unit` in `sam.job.v2` supports `columns` (the original vertical blocking) and `rows` (horizontal blocking). `experiment`, QSIM, QASM and `circuit_ir_v2` still supply the same physical circuit; blocking does not change site numbering, gate parameters, random seeds or circuit layer order. Torus uses a separate contract, and this option does not apply to Torus.

## Horizontal input

Only the blocking part of the job JSON is listed below; the remaining circuit and submission fields follow the original contract:

```json
{
  "partition_program": {
    "schema": "sam.partition_program.v1",
    "unit": "rows",
    "candidate_layouts": [
      {"layout_id": "P", "group_sizes": [4, 2, 3]},
      {"layout_id": "Q", "group_sizes": [3, 2, 4]}
    ],
    "selection": "min-regroup-count"
  }
}
```

For the untrimmed Sycamore geometry `tall_column_height=5, width=12`, the rows here are the **9 physical rows** from top to bottom on the diagram, each with 6 sites: P's block sizes are `[24,12,18]` and Q's are `[18,12,24]`. P accommodates A/C, and Q accommodates B/D.

The layer order used for validation this round is **`ACBDACBDACBDACBDACBD`**, selecting a P/P/Q/Q cycle, with 9 regroupings and 18 split SVDs in total. This is the count for this test input, not a fixed count for all Sycamore circuits, nor the 28 recorded earlier when the user used a different cycle. The actual count is determined jointly by the job JSON's full layer order, effective gate positions and candidate blocks; when some gates are omitted, replanning is based on the actual non-identity two-site gates.

The program's internal geometric coordinates store staggered columns as different heights. Horizontal physical rows are ordered by `2*row + (column%2)`, and within a row sites are arranged left to right; `group_sizes` counts non-empty physical rows, not the internal `row` field. With odd width, bottom-right trimming or single-column geometry, rows may have different site counts; empty rows after trimming are not counted. Each candidate's group sizes must be positive integers whose sum covers all non-empty physical rows.

Direction and unfolding order are fixed at task start. P/Q switching only moves block boundaries along the same site order; there is no horizontal/vertical conversion during the run. Every effective two-site gate must be fully contained by at least one candidate, otherwise it is rejected at the planning stage; intermediate layers with only single-site gates inherit the previous layer's blocking.

## Original vertical input

Just keep `unit: "columns"`; `group_sizes` still means contiguous column counts, e.g. `[5,2,5]` and `[4,2,2,4]` for 12 columns. The serialized plan and fingerprint of the original column direction are unchanged.

The internal record of a horizontal plan uses `sam.dynamic_partition_schedule.v2`, explicitly saving `unit: "rows"` and `row_spans`; the user-supplied `sam.partition_program.v1` is unchanged. On restore the whole plan is rebuilt and checked; old binaries do not support horizontal records and must be recompiled before use.

Existing split, merge, SVD/GEMM, resource matching and memory admission continue to use the unfolded sites and block sizes. This feature does not adjust resource policy and provides no performance guarantee. Different blockings at the same χ may produce different truncation errors; small-scale checks without truncation are used to verify that both directions compute the same physical circuit.
