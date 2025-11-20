# Smart Agriculture AI + IoT Simulation

This mini app covers Task 2 of the assignment: design and simulate an AI-driven smart agriculture pipeline that highlights the sensor suite, yield-prediction model, and end-to-end data flow.

## Requirements

- Python 3.9+
- `pip install -r requirements.txt` (or install `pandas`, `scikit-learn`, `numpy`)

## How to Run

```bash
python smart_agri_sim.py
```

You will see:

1. The list of virtual sensors and what they measure.
2. Synthetic multivariate time-series data generation.
3. Training + evaluation of a Gradient Boosting Regressor predicting crop yield in kg/ha.
4. An ASCII data-flow diagram showing how sensor data flows from the field through edge and cloud layers.

## Sensors in the Simulation

- Soil moisture (top/deep)
- Soil temperature
- Air temperature & humidity
- PAR / light intensity
- CO₂ concentration
- Leaf wetness
- Wind speed
- Rainfall
- Soil pH
- NDVI/multispectral imagery (captured conceptually)

## AI Model

A Gradient Boosting Regressor (via scikit-learn) ingests the engineered sensor features and learns non-linear relationships between environmental conditions and expected yield. The choice balances interpretability, robustness to small datasets, and support for edge deployment after distillation/quantization if required.

## Data Flow Sketch

```
Sensors → Microcontrollers → LoRaWAN → Edge Gateway (feature engineering + inference) → Cloud (storage, retraining, dashboards) → OTA model updates → Actuators (valves/pumps)
```

This captures the round-trip loop where real-time control lives at the edge while the cloud handles heavy analytics and retraining.

