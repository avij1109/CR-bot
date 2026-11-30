# RoyaleSim smoke test

Python 3.12, CPU only. This pins the simulator version used for this milestone.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python smoke_royalesim.py
```

The script runs two seeded, headless matches with the same eight-card deck. It checks the loaded form of every card, including Hero Ice Wizard, Evo Furnace, and Evo Skeletons. It submits a legal Knight at tick 100, verifies the command delay and the Knight's separate 20-tick deployment, then runs each match to completion.
