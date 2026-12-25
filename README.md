# VC Deal NNUE Engine

A learning project: train an NNUE-style neural network, like the one in the
Stockfish chess engine, to estimate how much a VC deal pays out.

**Status:** Phase 2 of 5. The exact simulator works and the data is ready. There
is no network yet.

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
| `test_payout.py`, `test_simulator.py`, `test_data.py` | The tests |
