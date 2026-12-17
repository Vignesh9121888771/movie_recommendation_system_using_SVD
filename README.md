# SVD Movie Recommender
Predicts movie ratings with Singular Value Decomposition (Python, NumPy, Streamlit).

## Data
Download MovieLens 100K from grouplens.org, extract it, and place the `ml-100k`
folder next to `app.py`. Without it, the app uses synthetic demo data.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Test and measure
    python -m pytest
    python run_experiments.py
