# Divvy hourly departure forecasts

How much can nearby cells and common trip routes tell us about the next hour of bike departures? This project forecasts recorded Divvy departures in 3 km by 3 km grid cells in Chicago. For a forecast at 9 a.m., the model reads the previous 24 hours and predicts how many rides will start between 9 and 10 a.m.

## What the model compares

The same temporal convolutional network (TCN) is trained four times. Every run uses the cell's own departure history, local calendar features, and information about the cell. The runs differ in which neighbors' departure histories they can see.

| Run | Additional history |
| --- | --- |
| A | None |
| B | Up to three cells with the nearest geographic centers |
| C | Up to three cells that sent the most trips into the target cell during training |
| D | Both sets of neighbors |

All four runs use the same training settings and evaluation rows. A seasonal baseline predicts the count recorded in the same cell 24 elapsed hours earlier. Training uses 2022 and 2023, validation uses 2024, and the final test uses 2025.

## Read the code

- See how the network reads past hours, combines them with calendar and cell features, and outputs a count. [TCN model](src/models/tcn_model.py)
- See how each input window ends before its target hour and which inputs A through D receive. [Feature construction](src/features.py)
- Follow how incoming trips define neighbors and how the separate baseline looks up an earlier count. [Neighbor selection](src/spatial.py) · [Seasonal baseline](src/models/seasonal.py)
- Follow one experiment from raw ride records through training and evaluation. [Experiment workflow](src/experiment.py) · [Default settings](configs/experiment.json)

## Run the experiment

1. From the repository root, use a Python 3.10 environment and install the dependencies. The default experiment runs on the CPU.

   ```sh
   python -m pip install -r requirements.txt
   ```

2. Create `data/raw/` and place the 48 monthly trip ZIPs from January 2022 through December 2025 there. Keep the archives zipped and use names such as `202201-divvy-tripdata.zip`. [Divvy trip data](https://divvybikes.com/system-data)

3. Check the configuration and file names, then run the experiment.

   ```sh
   python run_experiment.py --check
   python run_experiment.py
   ```

Each run writes a new folder under `outputs/`. Open `test/metrics.csv` in that folder for the final mean absolute error (MAE) and root mean squared error (RMSE), or `loss_curves.png` for the training and validation curves.
