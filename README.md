# FreshSense AI | Grocery Sales Forecasting

Forecast 16 days of daily sales for each store and product family. The original Colab run used 3,000,888 training records and exported 28,512 verified predictions for 16–31 August 2017.

## Approach

LightGBM predicts log-transformed sales from store, family, promotion count, weekday, day of month, month and year. A second forecast averages the previous four matching weekdays for each store and family. The final prediction averages the two forecasts on the log1p scale and converts the result back to sales.

## Validation

Each historical forecast uses only sales observed before its first day. The model is retrained for each window. Lower RMSLE is better.

| 2017 validation window | Four-week baseline | LightGBM | Equal-weight blend |
|---|---:|---:|---:|
| 15–30 July | 0.4427 | 0.4370 | **0.4091** |
| 31 July–15 August | 0.5311 | 0.4502 | **0.4496** |

These scores come from the original Colab experiments. The blend won both windows, with only a small advantage over LightGBM in the second. On that second window, school and office supplies had a baseline RMSLE of 1.7993 and a LightGBM RMSLE of 0.7391. Forecasts are at product-family level. Inventory optimization and measured waste savings are outside the completed experiment.

## Run in Google Colab

Open FreshSense_AI.ipynb in Colab. Put train.csv, test.csv and sample_submission.csv in My Drive/food_data. Run the cells in order. The notebook includes the forecasting code and writes submission.csv and validation.csv under food_data/freshsense_outputs.

## Run locally

Use Python 3.10 or later. Download the three inputs from the [Kaggle competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) and put them in a data folder. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python forecast.py --data-dir data --output-dir outputs
```

The script checks prediction coverage, ID order and the saved sales values. The reported_validation.csv file preserves the original scores rounded to four decimals. Local outputs depend on the data and package versions.
