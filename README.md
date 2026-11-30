# Divvy departure forecasts with TCN and TCN-OD

Do departures in the areas that send riders into a neighborhood help predict how many riders will leave it next hour? This project compares two temporal convolutional networks on recorded Divvy departures in 3 km by 3 km grid cells in Chicago. For a forecast at 9 a.m., both models read the previous 24 hours to predict how many rides will start between 9 and 10 a.m.

## The two models

Both models use the same network architecture. They differ in which departure histories they can see.

| Model | Inputs |
| --- | --- |
| TCN | The cell's own hourly departures, local calendar features, and cell information |
| TCN-OD | All TCN inputs plus the hourly mean departures of up to three origin cells that sent the most trips into the target cell during training, with indicators for neighbor availability |

OD stands for origin–destination. For example, if many training rides start in cell X and end in cell Y, X can be selected as a neighbor when forecasting Y. The two models share training settings and are scored on the same grid-hours. Training uses 2022 and 2023, validation uses 2024, and the final test uses 2025.

## Read the code

- See how the network reads past hours, combines them with calendar and cell features, and outputs a count. [TCN model](src/models/tcn_model.py)
- See how each 24-hour input window ends before the forecast hour and how TCN-OD adds the neighbor history. [Feature construction](src/features.py)
- Follow how completed training trips determine the incoming neighbors for each cell. [OD neighbor selection](src/spatial.py)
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
