# F1 Pit Strategy Lab

CMSE 830 — Final Project

This project extends my midterm F1 analysis into an interactive Streamlit application for fans and race strategy analysts. It examines how tire compound, tire age, and race progression relate to lap time and compares one-stop pit strategies.

## Data and Methods

- Data: [OpenF1](https://openf1.org/docs/), Italian Grand Prix (2023–2025).
- Dataset: 2,724 eligible driver laps and 74 pit stops.
- Models: compound mean, linear ridge, quadratic ridge, and random forest.
- Validation: train on 2023, validate on 2024, refit on 2023–2024, and test on 2025.

## How to Run

Open a terminal in the project folder and run:


python -m pip install -r requirements.txt
python data_pipeline.py
python -m streamlit run app.py


Skip data collection if the processed CSV files are already in `data/`. Open `http://localhost:8501` in your browser.

The app includes historical race analysis, data quality, model validation, and an interactive pit-stop simulator.

Run the synthetic tests with `python test_project.py`.

## Limitations

The selected model did not outperform the baseline on the test race. Traffic, weather, fuel load, and safety-car conditions are not explicitly modeled. Pit lap 28 is the best supported candidate for this scenario, not a guaranteed real-world optimum.

## AI Use

ChatGPT (GPT-6.2) assisted with coding, debugging, notebook and Streamlit development, documentation, and presentation preparation. See the separate AI-use disclosure for verification and independent contributions.
