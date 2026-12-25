# VC Deal NNUE Engine

A learning project: train an NNUE-style neural network, like the one in the
Stockfish chess engine, to estimate how much a VC deal pays out.

**Status:** Phase 1 of 5. The exact simulator works. There is no network yet.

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
.venv\Scripts\python.exe -m pytest -v   # all tests
```

## Files

| File | What it does |
|---|---|
| `deal.py` | The 8 inputs and their settings |
| `payout.py` | Splits one exit; written to be easy to read |
| `exits.py` | The 10,000 fixed exits |
| `simulator.py` | The fast version, and the averages |
| `check_gpu.py` | Checks that PyTorch works with the GPU |
| `test_payout.py`, `test_simulator.py` | The tests |
