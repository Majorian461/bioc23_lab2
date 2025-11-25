import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from pathlib import Path

def read_pico_plate(path):

    tree = ET.parse(path)
    root = tree.getroot()
    ns = {'ss': 'urn:schemas-microsoft-com:office:spreadsheet'}

    rows = root.findall(".//ss:Row", ns)
    well_rows = []

    for r in rows:
        first_text = None
        cells = r.findall("ss:Cell/ss:Data", ns)

        for c in cells:
            if c.text and c.text.strip():
                first_text = c.text.strip()
                break

        if first_text in list("ABCDEFGH"):
            well_rows.append(r)

    df = np.full((8, 12), np.nan)

    for i, r in enumerate(well_rows):

        for cell in r.findall("ss:Cell", ns):
            val = cell.find("ss:Data", ns)
            j = int(cell.get("{urn:schemas-microsoft-com:office:spreadsheet}Index", 1))

            if j > 2:
                try:
                    df[i, j-3] = float(val.text)
                except (TypeError, ValueError):
                    pass

    df_plate = pd.DataFrame(df, index=list("ABCDEFGH"), columns=np.arange(1,13))

    df_plate.index.name = "Row"
    df_plate.columns.name = "Column"

    return df_plate

ngml = np.array([250, 25, 2.5, 0.25, 0.025, 0]) # default concs

def pico_estimate(plate, std_wells, sample_wells, std_ngml=ngml):
    
    y = []

    for well in std_wells:
        row = well[0]
        col = well[1:]
        y.append(plate.loc[row, int(col)])

    y = np.array(y)

    X = np.array(std_ngml).reshape(-1, 1)

    model = LinearRegression().fit(X, y)

    y_fit = model.predict(X)
    
    plt.figure()
    plt.scatter(X, y)
    plt.plot(X, y_fit)
    plt.xlabel("dsDNA (ng/mL)")
    plt.ylabel("Fluorescence (RFU)")
    plt.title('Calibration curve')
    plt.show()
    
    r2 = model.score(X, y)
    print(f"R² = {r2:.4f}")

    upper = (np.max(y_fit) - model.intercept_) / model.coef_[0]
    lower = (np.min(y_fit) - model.intercept_) / model.coef_[0]

    print(f"Interpolation range: {lower:.2f} – {upper:.2f} ng/mL")

    x_pred_values = []

    for well in sample_wells:
        row = well[0]
        col = well[1:]
        y_val = plate.loc[row, int(col)]
        x_val = (y_val - model.intercept_) / model.coef_[0]
        x_pred_values.append(x_val)
        print(f"{well}: {x_val:.4f} ng/mL")
    
    return np.array(x_pred_values), model