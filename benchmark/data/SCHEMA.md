# Dataset schema

**Source:** Zenodo record [10.5281/zenodo.14427490](https://doi.org/10.5281/zenodo.14427490)
(B. Du, 2024-12-12, CC-BY-4.0). The files are the data of Di Guglielmo et al., IEEE TQE 6 (2025),
[doi:10.1109/TQE.2025.3604712](https://doi.org/10.1109/TQE.2025.3604712). They were recorded
on 2024-05-28 ("0528") on a QICK ZCU216 RFSoC reading out one superconducting transmon.

| File | dtype | shape | bytes | md5 (Zenodo) |
|---|---|---|---|---|
| `0528_X_train_0_770.npy` | float64 | (900000, 1540) | 11,088,000,128 | `44a2e9d9d28284f257e18578ac6c3af4` |
| `0528_y_train_0_770.npy` | float64 | (900000,) | 7,200,128 | `6e88a8afc3c75d45942f12a1350250eb` |
| `0528_X_test_0_770.npy` | float64 | (100000, 1540) | 1,232,000,128 | `1616ed987b5bbb279cbe25d23f0e4b09` |
| `0528_y_test_0_770.npy` | float64 | (100000,) | 800,128 | `74f5f7ddd92fa414ef518ee7dba4f1b6` |

`scripts/fetch_data.py` downloads the files, checks these md5s, and records the Zenodo
revision in `DATASET_REVISION.json`.

## Fields

### `X` (model input)

One row is a single readout shot. It holds **770 time samples of the down-converted ADC
signal, with I and Q interleaved**:

| column | meaning |
|---|---|
| `2t` | I(t), in-phase ADC value at time sample t, t = 0..769 |
| `2t+1` | Q(t), quadrature ADC value at time sample t |

- **Units:** raw ADC counts. The values are integers within ±4,500. The ZCU216 ADCs are
  14-bit, so int16 and float32 represent every value exactly.
- **Timing:** the upstream `data/README.md` describes the QICK data as "readout time 2000 ns
  with 2.6 ns sampling rate", so 770 samples is about 2 µs. The upstream notebooks call one
  sample a "clock cycle". The Zenodo record itself gives no sampling period. That matters
  only for latency arguments, not for scoring.
- **Preprocessing:** none beyond digital down-conversion on the board. The benchmark adds
  none: models see raw counts.

### `y` (ground truth)

- **Definition:** the state the qubit was **prepared** in before readout. 0 = ground |g⟩
  (no pulse), 1 = excited |e⟩ (π pulse). It is the label of the preparation, not a
  measured outcome.
- **Not a perfect target:** state-preparation and measurement errors are part of the data.
  Some |e⟩ shots relax to |g⟩ (T1 decay) during the readout window, and thermal population
  makes some |g⟩ shots start in |e⟩. A perfect discriminator therefore stays below F = 1.
  That is the physics this benchmark measures, and it explains why P(e|e) < P(g|g) for
  every model.
- **Coverage:** every sample has a label. Nothing is excluded or imputed, and every sample
  of a split is scored.

### Row order, and fields derived from it

The files carry no metadata columns. Row order is fixed and verified on data
(`tests/test_data.py::test_labels_follow_block_layout`): **blocks of 10,000 rows, each
5,000 |g⟩ shots followed by 5,000 |e⟩ shots**. The train file has 90 blocks and the test
file has 10. `qrbench.data.metadata()` derives these fields from the order:

| field | rule | example |
|---|---|---|
| `sample_id` | `<file>-<row:06d>`, row index in the Zenodo file; unique over the whole dataset | `test-000042`, `train-855000` |
| `block` | `<file>-b<row // 10000:02d>`, acquisition block; the per-group key for metrics | `test-b03` |
| `state` | `g` if `row % 10000 < 5000` else `e`; equals `y` | `e` |
| `shot` | `row % 5000` | `42` |

## Valid model inputs

**Only `X` is a valid input.** `y`, `state` and anything derived from row position are
labels. In this dataset row position alone gives the label away, so a model must not use
`sample_id`, `block`, `shot` or the row index. A submission's predictions must not depend
on sample order; reordering the rows must not change any label.

Participants may use any part of the 770-sample trace, so choosing the readout window is
part of a solution. The reference uses time samples [100, 500).

## Splits

| split | rows | shots | g / e | role |
|---|---|---|---|---|
| train | train file 0 … 854,999 | 855,000 | 430,000 / 425,000 | fitting |
| val | train file 855,000 … 899,999 | 45,000 | 20,000 / 25,000 | early stopping, model selection |
| test | test file 0 … 99,999 | 100,000 | 50,000 / 50,000 | scoring; 10 acquisition blocks |

- **Val** is the last 5% of the train file. That is exactly what upstream training holds
  out through Keras `validation_split=0.05`, so reproducing training needs no change.
- **Block `train-b85`** is split by state: its 5,000 |g⟩ shots are in train and its 5,000
  |e⟩ shots in val. The val metrics skip it for the per-block minimum because it has no
  |g⟩ shots.
- **Test** is a separate file of 10 acquisition blocks.
- **No overlap:** no trace appears twice within or across splits. All 1,000,000 rows were
  hashed (docs/VALIDATION.md §1).

## Bounded dataset

Submissions are trained on the train split, with val for model selection only. Test must
never be used for fitting, threshold tuning or window selection. Augmenting the train
split (noise, time shifts, and so on) is allowed if the submission report documents it.
Adding external data is not allowed.
