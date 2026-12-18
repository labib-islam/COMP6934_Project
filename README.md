# COMP6934 Project, Team 20: Citi Bike members and casual riders

This folder has the code that makes every figure in the report.

## 1. Install the packages (one time)

You need Python 3.11 or newer. From this folder, run:

```
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r code/requirements.txt
```

This creates a private Python environment in `.venv` and installs pandas,
numpy and matplotlib at the versions we used. Run `source .venv/bin/activate`
again each time you open a new terminal.

## 2. Get the data

Download these four files from https://s3.amazonaws.com/tripdata/index.html
(linked from https://citibikenyc.com/system-data) and put them, still zipped,
in `data/raw/`:

- `202601-citibike-tripdata.zip`
- `202604-citibike-tripdata.zip`
- `202606-citibike-tripdata.zip`
- `202609-citibike-tripdata.zip`

Together they are about 2.5 GB. You do not need to unzip them.

## 3. Run the code

All the code is in one notebook, `code/citibike_analysis.ipynb`. Open it and
run all cells from top to bottom:

```
jupyter notebook code/citibike_analysis.ipynb
```

It loads and cleans the raw data once (about 1 minute, about 3 GB of memory),
then prepares the data for each figure and draws it. Each figure is shown
under its code and saved in `figures/` as PDF and PNG. The last section
prints the other numbers quoted in the report.

## 4. Build the report

```
cd report
latexmk -pdf main.tex
```
