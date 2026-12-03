# openraven

**Learning the rule, not the pattern.** An open-source replication of [meu Labs' thirty-puzzle demo](https://meu-labs.net/raven/). A rule learner built on **topos theory** learns Raven matrices from 30 puzzles. A small transformer learns from 3,000. Both then face 24 puzzles whose shapes change in a way training never showed. The rule learner solves them and states the rules it used in first-order logic.

meu keep their topos-theoretic construction private. openraven is an independent design, and **how it works is written out in full**: in [docs/how-it-works.md](docs/how-it-works.md), and in the demo's last chapter.

```
                                     transformer    rule learner
puzzles to learn from                      3,000              30
processor time to learn                    5.7 s          18 ms
energy to learn (10 W/core)                 57 J          0.2 J
new puzzles solved                       1 of 24        24 of 24
familiar puzzles solved                  6 of 24        24 of 24
what it keeps                      9,169 weights    78 formulas
```
<sub>`openraven --data <A-I-RAVEN type split> bench --seed 1`, on an Apple-silicon laptop.</sub>

## Quick start

```sh
uv sync --extra transformer      # or: pip install -e '.[transformer]'
uv run openraven serve           # the demo, at http://127.0.0.1:8000/
uv run openraven fit --seed 3    # the learned formulas, and one puzzle's rules in logic
uv run openraven bench --seed 3  # the comparison above
uv run openraven eval            # the rule learner over 20 draws of 30, on 1,800 + 1,800 puzzles
uv run openraven show distribute_four/12/test --out puzzle.png
uv run pytest
```

Every command uses puzzles openraven **generates** by default, so no download is needed. To use the real dataset, download an archive from [A-I-RAVEN on Hugging Face](https://huggingface.co/datasets/mikmal/attributeless-i-raven), for example `I-RAVEN-attributeless-type.tar.gz` (1.5 GB packed, about 30 GB unpacked). Extract it, then pass `--data DIR` or set `OPENRAVEN_DATA=DIR`.

## The demo

The page, served by `openraven serve`, follows the original in five chapters:

1. **Puzzles to learn from.** One puzzle, its eight candidates, then the answer in place.
2. **Learning.** The transformer trains live on the server, one training at a time with a queue, with its progress, processor time and energy. The rule learner learns from 30 puzzles. Its bar is slowed down so it can be seen at all. Then come one row of a puzzle read in the learner's terms, and the formulas it kept.
3. **New puzzles.** Both models' answers on 24 new puzzles, side by side, with the bill for each: puzzles, processor time, energy, new and familiar puzzles solved, and what it keeps. The ablations follow.
4. **The extra credit.** The rules of a solved puzzle in first-order logic.
5. **How it works.** The site, the sorts and their constructions, the theory and its models, truth values as sieves (live for the puzzle shown), and learning.

The header's mark counts the seconds in Roman numerals. Hovered, it spells Ω. Pressed, it opens a small picture of a sheaf: a section over the nine cells of a grid that obeys a rule along each row.

## How it works, in short

* **A topos.** The regions of a grid (cells, rows, pairs of rows, the grid) form a site, and the learner works in its presheaf topos. A puzzle read through a term is a sheaf there. A rule is a subobject, and its truth value is a **sieve** in Ω, the set of regions where it holds. A rule is *in force* when it holds everywhere the eight known cells allow, which is the sieve *K*. The answer is the panel that extends the known section so that the rules in force become ⊤.
* **Generated sorts.** Where the shapes are, how many there are, which value sits where, and the multiset of values are built by the power object, cardinality, exponential and quotient-by-symmetry constructions from the layout's base objects. Nothing is written per attribute.
* **One theory, many models.** Rules are formulas of one theory *T* (+, −, a step *s*), generated from its signature: 131 of them. Each sort is a model of *T* and interprets the symbols its own way (numbers add; places take unions, and *s* is the cyclic shift σ). A formula learned on sizes is therefore tested on kinds of shape, and that transfer is what the new puzzles demand.
* **Learning.** From each training grid the learner keeps, per term, the formula of shortest description that is ⊤, together with its atoms. The theory it learns is everything those atoms build with ∧, and how often each formula was confirmed is a prior. When answering, each term votes with its best in-force formulas (Occam's razor with the prior), and terms that factor through an already-constrained term abstain.

## Results

The rule learner over 20 random draws of 30 training puzzles, tested on 1,800 new and 1,800 familiar puzzles (`openraven eval`):

| mode | new: real A-I-RAVEN | new: generated | familiar: real | familiar: generated |
|---|---|---|---|---|
| `learned` (default) | **99.87%** (worst draw 99.44) | **99.98%** (99.78) | 99.87% (99.56) | 99.80% (99.67) |
| `perattr`: rules kept per attribute | 58.2% | 53.7% | 93.8% | 96.3% |
| `self`: no training, all 131 formulas | 98.6% | 98.5% | 98.4% | 98.6% |

* **Transfer comes from rules being formulas.** Kept per attribute (`perattr`), the same learner can't carry a rule from sizes to kinds and fails the new puzzles.
* **Training does work.** With nothing learned (`self`), coincidental formulas cost answers. The 30 puzzles select about 70 of the 131 formulas and give them priors.
* **The transformer** (1 layer, 4 heads, width 32, 9,169 weights, 900 steps on 3,000 puzzles, CPU, 4 threads) scores about **30%** on familiar puzzles and about **10%** on new ones. That's at or below chance (12.5%): it learns that the kind of shape stays the same, which the new puzzles break. Those figures are measured over 900 puzzles of each kind, on real and on generated data.

For comparison, the original demo reports 23 of 24 new puzzles for meu, 11 of 24 for its per-attribute version, and 23 of 24 for a version with no training.

## Read this before quoting the numbers

* **Both learners read structured panels, not pixels**: the scene description in A-I-RAVEN's XML, or the generator's own record. That keeps the comparison about reasoning rather than perception, and both get the same input. A pixel front end would be the next step; the renders are clean (connected components, vertex counts, areas and grey levels). The original demo doesn't say what its models read.
* **The formula space has a fixed shape**: row equations of bounded depth, plus the rotation across rows. Within it the learner discovers which formulas hold, including some outside RAVEN's four rule families (e.g. "the third is the first plus 1"). A rule outside the space can't be learned.
* **The transformer is small on purpose**, as in the original. A larger, tuned model would do better on familiar puzzles. Published models on this split reach roughly 40–50% from pixels.
* **Energy is an estimate**: processor seconds × 10 W per core, as on the original page.
* The demo uses six layouts and leaves out `center_single`, as the original does.

## Layout

```
src/openraven/
  topos/site.py       the site of a grid, sieves, Ω as a Heyting algebra, the known part K
  topos/objects.py    models of T built by constructions; the generated vocabulary of terms
  topos/theory.py     the theory T: syntax, the 131 generated formulas, truth, logic and words
  learner.py          fit (atoms, ∧-closure, prior), solve (in force, Occam, factoring), articulate
  model.py            panels, components, entities, puzzles
  data/airaven.py     loader for RAVEN-format directories (RAVEN, I-RAVEN, A-I-RAVEN)
  data/generate.py    clean-room puzzle generator in the A-I-RAVEN style (deterministic per id)
  render.py           RAVEN-style drawings
  transformer.py      the baseline; `python -m openraven.transformer` is the server's training job
  demo.py             one seed's 30 / 24 / 24 puzzles, and what the page shows about them
  server.py           standard-library HTTP server, API, a one-at-a-time training queue
  web/                the page: plain HTML, CSS and JavaScript, no build step
docs/how-it-works.md  the method, in full
tests/                pytest; set OPENRAVEN_DATA to also test on real data
```

## Credits and licence

Code: MIT. The puzzle format and splits follow A-I-RAVEN (M. Małkiński and J. Mańdziuk, [IJCAI 2025](https://arxiv.org/abs/2406.11061); [data](https://huggingface.co/datasets/mikmal/attributeless-i-raven), Creative Commons), built on [RAVEN](https://github.com/WellyZhang/RAVEN) and [I-RAVEN](https://github.com/husheng12345/SRAN). No dataset files are included. The generator is an independent implementation. The demo's story and structure follow meu Labs' page; the code and the method are written from scratch.
