# VC Deal NNUE Engine

A learning project: train an NNUE-style neural network, like the one in the
Stockfish chess engine, to estimate how much a VC deal pays out.

**Status:** Phase 4 of 5. The networks are trained and fast updates work. The
test-set results and the speed comparison are still to come.

This project is separate from
[vc-deal-engine](https://github.com/4zr19/vc-deal-engine). `PLAN.md` holds the
full plan and every decision so far.

## How the simulator works

A deal has 8 inputs with 10 settings each, which makes 100 million possible
deals. The settings are listed in `deal.py`. For each deal, the simulator splits
10,000 fixed exits (company sale prices) and averages what each group receives.

For each exit:

1. **Later investors** are paid what they are owed first, up to the whole exit.
2. **The investor** picks whichever pays more:
   - **Keep the preference:** investment x (preference + dividend x years), then
     their ownership share of what is left, up to the extra participation cap.
   - **Convert:** give up the preference and dividends, and take their ownership
     share of everything left after step 1.
3. **Everyone else** splits the rest in proportion to their shares.

### The cap is different from the one in vc-deal-engine

Here, the **extra participation cap** limits only the money the investor takes
*on top of* the preference. In vc-deal-engine, the cap limits the investor's
*total* payout, including the preference. The two caps aren't directly
comparable, so a 2x cap here is not the same deal as a 2x cap there.

## The data

`build_data.py` scores two kinds of deals with the simulator:

| Set | Deals | Used for |
|---|---|---|
| Random training | 400,000 | What the network learns from |
| Random validation | 50,000 | Choosing the best version |
| Random test | 50,000 | Locked until Phase 5 |
| Typical validation | 2,000 | Checking typical deals during training |
| Typical test | 2,000 | Locked until Phase 5 |

**Random deals** use every setting equally often, so a 4x preference is as common
as a 1x. They describe the whole grid of deals, not real ones.

**Hidden twins** are different deals that always pay the same. For example, a
1.25x preference pays the same as a 1x preference plus a 5% dividend for 5 years.
No deal or hidden twin appears in more than one set. Otherwise, the network could
be tested on answers it had already seen.

### Typical 2024-25 seed deals

The typical sets are a mix of terms for US seed and first priced rounds, at
roughly 2024-25 prices. `PLAN.md` has every percentage and source.

- **Recent deals are often larger than our settings allow.** Carta's Q3 2026
  seed medians are about $27.2M pre-money and $6.1M raised, as
  [reported by SaaStr](https://www.saastr.com/5-interesting-learnings-from-cartas-q3-2026-data-100b-raised-in-six-months-21-fewer-deals-and-1-in-3-series-a-rounds-is-a-bridge/).
  Our largest investment is $5M and our largest pre-money is $30M.
- **Real seed deals are very alike**, so repeats are allowed and common deals
  count more. The 2,000 validation deals contain 454 truly different ones, and
  the 2,000 test deals contain 457. In each set, the 10 most common make up about
  31%.
- **52% and 27% measure different things.** In our mix, 52% of deals have *no
  later round of any kind*. The published 27% counts only seed companies that go
  on to raise a *Series A*. The other 21% raise something smaller, such as a
  bridge or an extension of the seed round.
- **The sources cover different groups of deals.** Some cover one law firm's
  clients, some cover all stages, and one is Canadian.

These parts of the mix are **our assumptions**, not published numbers:

- the spread of investments and pre-money around their published medians, and
  keeping only deals where the investor owns 8% to 30%
- the split between 1.5x and 2x preferences (1% each)
- the split between 1x and 2x extra participation caps (0.5% and 1.5%)
- the split between 6% and 8% dividends (1% and 3%)
- the exact curve for years to exit
- the 52% with no later round, and all the later dilution percentages. The
  shares reaching a Series A (27%) and a Series B (about 12%) follow published
  data, but the dilution per round does not come from a source we could open.
- using 29% for "later investors are paid first" in early rounds (the published
  number is for Series B and later), and the dollar amounts owed

## The models

All three use the same 80 on/off inputs, one per setting. A deal switches on
exactly 8 of them. Each model estimates the average investor and founder payouts,
and later investors get the rest of the average exit.

| Model | Layers | Weights |
|---|---|---|
| Linear | 80 -> 2 | 162 |
| Small normal network | 80 -> 64 -> 64 -> 2 | 9,474 |
| NNUE-style network | 80 -> 256 -> 32 -> 32 -> 2 | 30,082 |

Unlike Stockfish, the NNUE-style network has one first layer instead of one per
player, and it uses decimals instead of whole numbers.

### Validation results

These are **not the final results**. The validation set was used to choose the
best version of each network, so it flatters them a little. The test sets are
still locked until Phase 5.

Average error in $ thousands, investor / founders:

| Model | Random deals | Typical, counting repeats | Typical, each deal once |
|---|---|---|---|
| Linear | 581.1 / 761.6 | 518.1 / 987.5 | 530.5 / 791.5 |
| Small network, run 1 | 18.3 / 22.6 | 20.4 / 25.8 | 20.3 / 24.0 |
| **Small network, run 2 (best)** | 16.7 / 20.4 | 16.9 / 19.2 | 16.3 / 19.0 |
| Small network, run 3 | 19.3 / 23.6 | 20.2 / 21.9 | 20.8 / 23.7 |
| **NNUE-style, run 1 (best)** | 14.1 / 18.8 | 17.8 / 21.9 | 16.7 / 21.0 |
| NNUE-style, run 2 | 14.2 / 18.8 | 16.5 / 19.8 | 15.7 / 20.0 |
| NNUE-style, run 3 | 15.1 / 20.1 | 21.9 / 24.5 | 18.0 / 23.0 |

"Best" means the lowest error on random validation deals, a rule set before
training.

- **On random deals, the NNUE-style network was more accurate.** All three of its
  runs beat all three small-network runs. It also has about three times as many
  weights, so this doesn't show that the NNUE design is the reason.
- **On typical deals, there is no clear winner.** The best small network beat the
  best NNUE-style network.
- **Typical deals are not "clearly worse"** for the chosen NNUE-style network: its
  worst typical error is 1.26 times its random error, under our limit of 1.5. Run
  3 came close, at 1.46.
- **The NNUE-style network's few largest misses are bigger.** Its worst investor
  miss on a random validation deal was $609K, against $218K for the best small
  network. The largest misses are mostly extreme deals, such as a $5M investment
  with a 4x preference.

## Fast updates

This is the main NNUE idea. The first layer adds up one row of 256 numbers for
each of the 8 settings that are on. When one term changes, only two rows matter:

> new total = old total - old row + new row

`fast_network.py` does this and matches a full recalculation within $10. Each
update adds a tiny rounding error, so the total is recalculated from scratch
after every 1,000 changes.

**It saves less here than in chess.** The first layer needs 512 calculations
instead of 2,304, but the later layers need another 9,280 either way. In an early
check, a whole estimate was only about 1.3 times faster. Stockfish gains far more
because its first layer is much bigger and a chessboard has more pieces than a
deal has terms. Phase 5 has the proper speed comparison.

## Main limitations

- **Terms never change the company's future (A5).** Every deal uses the same
  exits. Raising more money, or agreeing to harsh terms, doesn't make the company
  do better or worse. In real life it might.
- **Time has no cost (A6).** A dollar in year 10 counts the same as a dollar
  today. Waiting longer never hurts the investor here, and it helps them if there
  is a dividend.
- **Dilution is partly counted twice (A7).** Exits follow the "normal" scenario
  from vc-deal-engine: 64% of companies sell for under $2M, and the largest
  possible exit is $5B. The data behind it already includes some real dilution,
  and this project then applies its own dilution input as well.

## Other assumptions

- **A1:** Dividends are simple (not compounded), paid only at exit, and lost if
  the investor converts.
- **A2:** The cap limits only the extra money on top of the preference.
- **A3:** Money owed to later investors works like a loan. It is separate from
  their ownership and never converts.
- **A4:** "Founders" means every other shareholder, including employees and
  earlier investors.
- **A8:** There are no taxes, fees or option pool.
- The 10 settings for each input are our own choice, not market data.

The results come from a simple model. They are not facts about the market.

## Setup (Windows, PowerShell)

The GPU version of PyTorch is a download of about 2.3 GB.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run it

```powershell
.venv\Scripts\python.exe check_gpu.py   # does PyTorch work with the GPU?
.venv\Scripts\python.exe simulator.py   # average payouts for a few example deals
.venv\Scripts\python.exe build_data.py  # make the data (a few minutes; Ctrl+C to stop, run again to resume)
.venv\Scripts\python.exe train.py       # train the models (Ctrl+C to stop, run again to resume)
.venv\Scripts\python.exe fast_network.py  # a small demo of a fast update
.venv\Scripts\python.exe -m pytest -v   # all tests (needs the data)
```

## Files

| File | What it does |
|---|---|
| `deal.py` | The 8 inputs and their settings |
| `payout.py` | Splits one exit; written to be easy to read |
| `exits.py` | The 10,000 fixed exits |
| `simulator.py` | The fast version, and the averages |
| `check_gpu.py` | Checks that PyTorch works with the GPU |
| `twins.py` | Finds hidden twins |
| `typical_deals.py` | The typical 2024-25 seed deal percentages |
| `build_data.py` | Picks, splits and scores all the deals |
| `dataset.py` | Loads a set, and keeps the test sets locked |
| `models.py` | The linear model and both networks |
| `scoring.py` | Measures errors in dollars |
| `train.py` | Trains the models, with stop and resume |
| `fast_network.py` | The NNUE-style network with fast updates |
| `models/` | The trained models and their validation results |
| `test_*.py` | The tests |
