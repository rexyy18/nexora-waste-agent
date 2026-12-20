# Data directory

This directory holds documented project datasets.

## Dataset plan
- `sample_waste_cases.csv`: small development/sample cases only; clearly label any synthetic records.
- `data_datasheet.md`: dataset origin, construction, fields, labelling, review, access, limitations and intended use.
- A separate frozen evaluation set should be maintained once the development rules are stable.

## Data integrity
- Do not represent synthetic cases as observed Ghanaian household data.
- Record an evidence source for each expected classification or recommended action.
- Independently review labels before treating them as evaluation ground truth.
- If no reliable expected action can be established, label the case as requiring verification rather than guessing.
- Do not add personal, confidential or restricted data without appropriate approval and permission.
