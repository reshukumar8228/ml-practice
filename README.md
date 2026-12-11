# ML-Archiever

A personal Machine Learning & Data Science practice repository containing daily exercises, data exploration scripts, data cleaning workflows, and experiments.

## Repository Structure

```text
ML-Archiever/
├── Day_3/
│   ├── Messy_Employee_dataset.csv   # Sample employee dataset (1,020 rows, 12 columns)
│   ├── practice_1.py                # DataFrame indexing, slicing (iloc/loc), and boolean filtering
│   ├── practice_2.py                # Missing value imputation (mean) and groupby aggregations
│   ├── practice_3.py                # Employee DataFrame slicing, filtering, imputation, and grouping
│   └── practical_4_dataset.py       # Exploratory analysis & median imputation on messy CSV data
├── .gitignore                       # Ignores virtual environments, caches, logs, and OS/IDE files
├── LICENSE                          # MIT License
├── README.md                        # Project documentation
└── requirements.txt                 # Python dependencies
```

## Current Practice Modules

### `Day_3/` — Pandas & Data Cleaning Practice
- **`practice_1.py`**: Creating a DataFrame and practicing `iloc`, `loc`, single-condition filtering, and multi-condition boolean filtering.
- **`practice_2.py`**: Checking missing values (`isna().sum()`), filling missing marks with the column mean, and computing department-wise mean and max values using `groupby`.
- **`practice_3.py`**: Combining row/column selection, age filtering, salary mean imputation, and department-wise average salary and employee counts.
- **`practical_4_dataset.py`**: Loading `Messy_Employee_dataset.csv`, inspecting schema and summary statistics (`info()`, `describe()`), imputing missing `Salary` and `Age` values using medians, and performing `Department_Region` aggregations (`count`, `mean`, `median`, `min`, `max`).

## Tech Stack

- **Python** 3.13
- **pandas** — Data manipulation and analysis
- **NumPy** — Numerical computing
- **Matplotlib** — Data visualization

## Getting Started

### 1. Clone the repository

```bash
git clone <your-github-repo-url>
cd ML-Archiever
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run practice scripts

Scripts that read local datasets with relative paths (such as `practical_4_dataset.py`) should be run from inside their folder:

```bash
cd Day_3
python practical_4_dataset.py
```

## Pushing to GitHub

If this repository is not yet linked to a remote GitHub repository:

```bash
git remote add origin https://github.com/<your-username>/ML-Archiever.git
git branch -M main
git push -u origin main
```

## License

This project is licensed under the [MIT License](LICENSE).
