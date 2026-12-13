# Stock Price Prediction Using Simple RNN and LSTM

A comparative deep learning project that trains and evaluates a **Simple
Recurrent Neural Network (RNN)** and a **Long Short-Term Memory (LSTM)**
network on the same historical stock-market time-series dataset.

The objective is to investigate how the two recurrent architectures
perform on a next-session stock-price prediction task and compare their
predictive errors and training time.

> **Experimental finding:** In the reported experiment, the Simple RNN
> achieved lower MAE, MSE, and RMSE, a higher R² score, and a shorter
> training time than the LSTM. This is a result for this dataset and
> configuration, not a claim that Simple RNNs are always better than
> LSTMs.

## Project objectives

-   Prepare historical stock-market data for time-series modelling.
-   Create input sequences from previous trading sessions.
-   Train a Simple RNN and an LSTM using the same dataset and evaluation
    setup.
-   Evaluate both models on a chronological test set.
-   Compare prediction accuracy and training time.
-   Visualize actual versus predicted values and training/validation
    loss.

## Dataset

The dataset is a historical stock-market dataset containing fields such
as:

  -----------------------------------------------------------------------
  Column                              Description
  ----------------------------------- -----------------------------------
  `mic`                               Market identifier code

  `symbol`                            Stock symbol

  `isin`                              International Securities
                                      Identification Number

  `date`                              Trading date

  `open_value`                        Opening value

  `high_value`                        Highest value

  `low_value`                         Lowest value

  `last_value`                        Last traded value

  `change_prev_close_percentage`      Percentage change relative to the
                                      previous close

  `turnover`                          Trading turnover
  -----------------------------------------------------------------------

The experiment selects one stock symbol at a time. The sample
configuration used `CBX`; update the symbol in the notebook if that
symbol is not present in your copy of the dataset.

The target is the next trading session's `last_value`. The input window
uses the previous **30 trading sessions** and the following features:

-   `open_value`
-   `high_value`
-   `low_value`
-   `last_value`
-   `change_prev_close_percentage`
-   `turnover`

**Dataset note:** `last_value` is described as the last traded value in
the supplied data. It should not be called the official closing price
unless the dataset provider explicitly defines it that way.

### Dataset availability

The original dataset is not included in this repository by default. Add
it only if its licence and redistribution terms permit sharing.
Otherwise, provide the original download source and instructions for
obtaining it.

## Methodology

1.  Load the CSV dataset.
2.  Select one stock symbol.
3.  Parse dates and numeric columns, handle missing values and duplicate
    dates, and sort observations from oldest to newest.
4.  Explore the selected time series and feature distributions.
5.  Split the observations chronologically into training (70%),
    validation (15%), and test (15%) portions.
6.  Fit feature and target scalers using training data only.
7.  Build rolling sequences using a 30-session look-back window. Each
    target is the next session's `last_value`.
8.  Train both models using the same training and validation sequences.
9.  Generate predictions on the same held-out test sequences and
    inverse-transform predictions to the original target scale.
10. Compare evaluation metrics and visualize results.

The chronological split is important for time-series data. Randomly
shuffling observations can allow future information to influence
training and produce misleading evaluation results.

## Models

### Simple RNN

The notebook's Simple RNN model uses:

-   SimpleRNN layer with 64 units
-   Dropout of 0.2
-   Dense layer with 32 units
-   Output Dense layer with 1 unit

### LSTM

The notebook's LSTM model uses:

-   LSTM layer with 64 units
-   Dropout of 0.2
-   Dense layer with 32 units
-   Output Dense layer with 1 unit

Both models use the same prepared sequences and validation data. The
notebook uses the Adam optimizer, mean squared error loss, and mean
absolute error as a training metric. Training is configured for up to 50
epochs with early stopping; the exact run details are available in the
experiment configuration and notebook.

## Evaluation metrics

-   **MAE (Mean Absolute Error):** Average absolute difference between
    actual and predicted values. Lower is better.
-   **MSE (Mean Squared Error):** Average squared prediction error.
    Lower is better.
-   **RMSE (Root Mean Squared Error):** Square root of MSE, expressed in
    the target's original units. Lower is better.
-   **R² (Coefficient of Determination):** Measures how much variation
    in the target is explained by the model relative to a baseline.
    Higher is generally better.
-   **Training time:** Time taken to train the model in the recorded
    run. Lower is faster for that run.

## Experimental results

The following are the reported results from the experiment:

  --------------------------------------------------------------------------------------
  Model                MAE             MSE           RMSE             R²   Training time
                                                                               (seconds)
  --------- -------------- --------------- -------------- -------------- ---------------
  Simple      **6.876694**   **80.642970**   **8.980143**   **0.936815**   **21.869510**
  RNN                                                                    

  LSTM            8.782029      133.621500      11.559480       0.895306       36.644570
  --------------------------------------------------------------------------------------

### Discussion

For this run, the Simple RNN achieved lower MAE, MSE, and RMSE than the
LSTM. Its R² score was also higher, and its recorded training time was
shorter.

This indicates that the Simple RNN performed better under the dataset,
preprocessing, architecture, and training configuration used in this
experiment. Although LSTM networks are designed to model sequential
dependencies using gating mechanisms, their additional complexity did
not produce better test metrics in this particular run.

These results should be interpreted as an empirical comparison for this
experiment. They do not establish that Simple RNN is generally superior
to LSTM. Results may change with a different stock symbol, dataset
period, feature set, look-back window, model configuration, or random
seed.

## Repository structure

A suggested repository layout is:

``` text
rnn-lstm-stock-price-prediction/
├── notebooks/
│   └── RNN_LSTM_Stock_Price_Prediction.ipynb
├── results/
│   ├── model_comparison_metrics.csv
│   ├── test_predictions.csv
│   ├── experiment_config.json
│   ├── actual_vs_predicted.png
│   └── training_loss_comparison.png
├── models/
│   ├── simple_rnn_model.keras
│   └── lstm_model.keras
├── report/
│   └── project_report.pdf
├── README.md
├── requirements.txt
└── .gitignore
```

Use the exact filenames generated by your notebook. If your exported
files have different names or extensions, update this structure
accordingly. Include scaler files (`feature_scaler.joblib` and
`target_scaler.joblib`) if you intend to demonstrate inference using the
saved models.

## How to run the project

### Option 1: Google Colab

1.  Open the notebook in `notebooks/` using Google Colab.
2.  Run the notebook cells in order.
3.  Upload the original stock-market CSV when prompted.
4.  Check the available stock symbols and set the `SYMBOL` variable to a
    symbol present in the dataset.
5.  Run the preprocessing, training, evaluation, and export cells.
6.  Review the generated metrics, prediction files, and plots.

The notebook expects the dataset columns listed in the Dataset section.
If your CSV uses different column names, update the notebook's column
references accordingly.

### Option 2: Run locally

Create and activate a Python virtual environment, install the
dependencies, and run the notebook with Jupyter.

``` bash
python -m venv .venv
```

On Windows:

``` bash
.venv\Scripts\activate
```

On macOS/Linux:

``` bash
source .venv/bin/activate
```

Install dependencies:

``` bash
pip install -r requirements.txt
```

Then launch Jupyter:

``` bash
jupyter notebook
```

### Example `requirements.txt`

Create a `requirements.txt` containing the packages used by the
notebook:

``` text
pandas
numpy
matplotlib
seaborn
scikit-learn
tensorflow
joblib
jupyter
```

For reproducible results, record the Python and package versions used
for the final experiment. TensorFlow installation requirements can vary
by operating system and Python version.

## Results and visualizations

The `results/` directory should contain the exported evaluation table,
test predictions, experiment configuration, and plots, where available.

-   **Actual vs. predicted plot:** Compare the actual target values with
    Simple RNN and LSTM predictions over the test period.
-   **Training loss comparison:** Inspect training and validation loss
    across epochs to assess learning behaviour and possible overfitting.
-   **Model comparison metrics:** Review numerical test-set performance.
-   **Test predictions:** Inspect individual actual and predicted
    values.

Add the generated plots to the `results/` directory and ensure the
filenames in the repository match the files referenced above.

## Limitations

-   The experiment uses one selected stock symbol at a time.
-   Model performance is dependent on the selected data period and
    experimental configuration.
-   Historical price patterns do not guarantee future movements.
-   The comparison reports predictive error on a held-out test set; it
    is not a trading strategy or a measure of investment profitability.
-   The recorded training times depend on the hardware and runtime
    environment.
-   The results do not establish general superiority of one architecture
    over the other.

## Future improvements

-   Repeat the experiment across multiple stock symbols.
-   Test different look-back window sizes.
-   Compare additional features and normalization strategies.
-   Run multiple random seeds and report mean and standard deviation.
-   Tune model hyperparameters using validation data only.
-   Compare with baseline methods such as persistence (predicting the
    next value as the latest observed value).
-   Evaluate performance across different market periods.

## Assignment deliverables

This project is prepared for **Deep Learning 6A & 6B --- Assignment 3,
Project Part (B)**, which asks for a Simple RNN and an LSTM trained on
the same sequence dataset and a comparison of their performance.

Complete and add the following deliverables before submission:

-   [ ] Public or instructor-accessible GitHub repository.
-   [ ] Google Colab notebook / live demonstration link.
-   [ ] Project report (PDF).
-   [ ] Presentation video link.
-   [ ] LinkedIn project post link.

**Live demo:** \[Add your Google Colab link here\]\
**Presentation video:** \[Add your video link here\]\
**LinkedIn post:** \[Add your LinkedIn post link here\]

## Acknowledgement

This project was completed as an academic deep learning assignment to
practise recurrent neural networks, time-series preprocessing, model
training, and comparative evaluation.

## Disclaimer

This project is for educational and research purposes only. It does not
provide financial advice, investment recommendations, or guaranteed
stock-price forecasts.
