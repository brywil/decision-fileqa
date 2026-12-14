# decision-fileqa results

Rebuilt from results/ sidecars. Ground-truth marks (✓/✗) only exist for
bundled samples. `*0.87` = choice confidence, `(0.63)` = P(yes); the
control has no probabilities and prints bare answers.

## text

| file · question | tev1:0.8b |
| --- | --- |
| `greenhouse-notes.md` · topic | greenhouse-gardening*1.00 ✓ |
| `greenhouse-notes.md` · mentions_seed | yes (0.97) ✓ |
| `greenhouse-notes.md` · mentions_version | no (0.00) ✓ |
| `greenhouse-notes.md` · mentions_llm | no (0.02) ✓ |
| `greenhouse-notes.md` · formality | 1.0 (c0.84) ✓ |
| `changelog-1.4.2.txt` · topic | software-changelog*1.00 ✓ |
| `changelog-1.4.2.txt` · mentions_seed | no (0.01) ✓ |
| `changelog-1.4.2.txt` · mentions_version | yes (1.00) ✓ |
| `changelog-1.4.2.txt` · mentions_llm | no (0.01) ✓ |
| `changelog-1.4.2.txt` · formality | 1.77 (c0.43) ✓ |

### text — clock and token economy

| model | requests | warm median | first call | output tokens |
|---|---:|---:|---:|---:|
| tev1:0.8b | 2 | 78 ms | 43930 ms | 0 |

