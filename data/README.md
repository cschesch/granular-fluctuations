# Data

Each source folder holds the inputs, source information and any download scripts.
Preparation writes processed data to `code/.cache/`.

## Obtain separately

- [WRDS](README_WRDS.md) for Compustat, CRSP, mutual funds and SDC.
- [Forbes](forbes_billionaires/README.md) for billionaire wealth snapshots.
- [Herskovic et al.](herskovic2020/README.md) for licensed firm data and linkages.
- [Stella](stella2015/README.md) and [Welburn](welburn2020/README.md) for additional WRDS inputs.

## Additional software

| Application | Requirements |
| --- | --- |
| [Foerster, Sarte and Watson](foerster2011/README.md) | Octave and `gensys.m` |
| [Atalay](atalay2017/README.md) | Stata with `hprescott` and MATLAB with Statistics and Machine Learning Toolbox |
| [Herskovic et al.](herskovic2020/README.md) | MATLAB with Statistics and Machine Learning Toolbox |
| [Stella](stella2015/README.md) | Octave and `gensys.m`, plus Census X-12 or X-13 for seasonal adjustment |

Attribution is in the source folders. Third-party data and code retain their original terms.
