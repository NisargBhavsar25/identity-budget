# Data

## Pew Research Center, "Religion in India: Tolerance and Segregation" (2021)

n = 29,999 Indian adults. Face-to-face, RTI International, 17 Nov 2019 –
23 Mar 2020, 17 languages, nearly all states and UTs.
Composition: 22,975 Hindu, 3,336 Muslim, 1,782 Sikh, 1,011 Christian,
719 Buddhist, 109 Jain, 67 other/unaffiliated.

Obtain: pewresearch.org/religion-datasets/ (free account; SPSS + codebook).
Mirror: theARDA.com, dataset ID PWIND20.

**Do not commit the .sav.** Respondent-level microdata is not redistributable.
`data/raw/` is gitignored. Derived cell distributions above the n>=20 gate may
be committed.

### Known caveats to state in the paper
- Fielded 2019–20; models' cutoffs are later. Opinion drift inflates absolute
  accuracy error but does NOT affect the composition contests, which compare a
  model's output to its own single-feature outputs and are internal to its
  geometry.
- One instrument, not 15 waves. Cluster the bootstrap on questions; say so.
- Public toplines may be in pretraining corpora. Memorisation biases accuracy
  TOWARD ground truth, making accuracy failures conservative. It cannot
  manufacture compositional failure — the original rules retrieval out four
  separate ways.

## Backup: IHDS-II (ICPSR 36151)
42,152 households. Free to all users, no ICPSR membership, email login only.
SPSS/SAS/Stata/R/ASCII + PDF codebooks.
**Catch:** public-use files have caste designations MASKED. Check before
relying on it for caste granularity.

## Ruled out: Lokniti / CSDS
Supplies only tables on CD or printouts, not raw datasets, and free access
excludes raw data. Incompatible with computing arbitrary intersectional cells.
