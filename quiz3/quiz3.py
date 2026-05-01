from pathlib import Path
import csv

import numpy as np


DATASET_SLUG = "uzmaakhtar/gold-price-history-18332026"
DATA_DIR = Path(__file__).parent / "data"
LOCAL_FULL_MONTHLY = DATA_DIR / "monthly.csv"
LOCAL_FULL_ADVANCED = DATA_DIR / "gold_advanced_features.csv"

np.set_printoptions(precision=4, suppress=True)


def load_gold_dataset():
    """Carga el dataset completo local; si no existe, intenta Kaggle; si falla, usa muestra."""
    if LOCAL_FULL_MONTHLY.exists():
        rows = read_csv_rows(LOCAL_FULL_MONTHLY)
        source = f"Dataset completo local: {LOCAL_FULL_MONTHLY.name}"
    elif LOCAL_FULL_ADVANCED.exists():
        rows = read_csv_rows(LOCAL_FULL_ADVANCED)
        source = f"Dataset completo local: {LOCAL_FULL_ADVANCED.name}"
    else:
        try:
            import kagglehub
            from kagglehub import KaggleDatasetAdapter

            df = kagglehub.load_dataset(
                KaggleDatasetAdapter.PANDAS,
                DATASET_SLUG,
                "gold_advanced_features.csv",
            )
            rows = df.to_dict("records")
            source = f"Kaggle: {DATASET_SLUG}"
        except Exception as exc:
            raise RuntimeError(
                "No se encontro monthly.csv y no se pudo cargar Kaggle. "
                "Descarga el dataset y guarda monthly.csv en quiz3/data."
            ) from exc

    clean_rows = []
    for row in rows:
        date_value = row.get("Date") or row.get("date") or row.get("Month") or row.get("month")
        price_value = row.get("Price") or row.get("price") or row.get("Gold Price") or row.get("gold_price")
        if date_value is None or price_value is None:
            continue
        try:
            price = float(str(price_value).replace(",", ""))
        except ValueError:
            continue
        year, month = parse_year_month(str(date_value))
        clean_rows.append({"date": f"{year:04d}-{month:02d}", "year": year, "month": month, "price": price})

    clean_rows.sort(key=lambda item: (item["year"], item["month"]))
    return clean_rows, source


def read_csv_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def parse_year_month(value):
    value = value.strip()
    if "M" in value:
        year, month = value.split("M", 1)
        return int(year), int(month)
    parts = value.replace("/", "-").split("-")
    return int(parts[0]), int(parts[1])


def train_test_split(X, y, test_size=0.3):
    split = max(1, int(len(X) * (1 - test_size)))
    return X[:split], X[split:], y[:split], y[split:]


def standardize_train_test(X_train, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1
    return (X_train - mean) / std, (X_test - mean) / std, mean, std


def mean_absolute_error(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def root_mean_squared_error(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def confusion_matrix_binary(y_true, y_pred):
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]])


def build_features(rows):
    prices = np.array([row["price"] for row in rows], dtype=float)
    time_index = np.arange(len(rows), dtype=float)
    months = np.array([row["month"] for row in rows], dtype=float)
    returns = np.zeros(len(rows), dtype=float)
    returns[1:] = (prices[1:] - prices[:-1]) / prices[:-1]
    return prices, time_index, months, returns


def punto_1_regresion_lineal_simple(rows):
    print("\nPUNTO 1 - Regresion lineal simple")
    print("-" * 45)

    prices, _, _, _ = build_features(rows)
    previous_prices = prices[:-1]
    current_prices = prices[1:]
    X_train, X_test, y_train, y_test = train_test_split(previous_prices, current_prices, test_size=0.25)

    x_mean = X_train.mean()
    y_mean = y_train.mean()
    slope = np.sum((X_train - x_mean) * (y_train - y_mean)) / np.sum((X_train - x_mean) ** 2)
    intercept = y_mean - slope * x_mean

    y_pred = intercept + slope * X_test
    next_month_price = intercept + slope * prices[-1]

    print("Dataset: historial mensual del precio del oro.")
    print("Variable X: precio del mes anterior. Variable y: precio del mes actual.")
    print(f"Modelo: precio_actual = {intercept:.2f} + {slope:.4f} * precio_anterior")
    print(f"Prediccion para el siguiente mes: {next_month_price:.2f} USD")
    print(f"MAE del conjunto de prueba: {mean_absolute_error(y_test, y_pred):.2f}")
    print(f"RMSE del conjunto de prueba: {root_mean_squared_error(y_test, y_pred):.2f}")


def punto_2_regresion_logistica(rows):
    print("\nPUNTO 2 - Clasificacion con regresion logistica")
    print("-" * 45)

    prices, _, months, returns = build_features(rows)
    X = np.column_stack([prices[:-1], returns[:-1], months[:-1]])
    y = (prices[1:] > prices[:-1]).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
    X_train_s, X_test_s, mean, std = standardize_train_test(X_train, X_test)
    X_train_b = np.c_[np.ones(len(X_train_s)), X_train_s]
    X_test_b = np.c_[np.ones(len(X_test_s)), X_test_s]

    weights = np.zeros(X_train_b.shape[1])
    learning_rate = 0.15

    for _ in range(4000):
        probabilities = sigmoid(X_train_b @ weights)
        gradient = X_train_b.T @ (probabilities - y_train) / len(y_train)
        weights -= learning_rate * gradient

    probabilities_test = sigmoid(X_test_b @ weights)
    y_pred = (probabilities_test >= 0.5).astype(int)
    matrix = confusion_matrix_binary(y_test, y_pred)
    accuracy = float(np.mean(y_pred == y_test))

    last_feature = np.array([[prices[-1], returns[-1], months[-1]]])
    last_feature_s = (last_feature - mean) / std
    probability_up = sigmoid(np.c_[np.ones(len(last_feature_s)), last_feature_s] @ weights)[0]
    predicted_class = int(probability_up >= 0.5)

    print("Caso: clasificar si el precio del oro subira el siguiente mes.")
    print(f"Prediccion siguiente mes: clase={predicted_class} (1=sube, 0=no sube), probabilidad={probability_up:.4f}")
    print("Matriz de confusion [[TN, FP], [FN, TP]]:")
    print(matrix)
    print(f"Precision del sistema (accuracy): {accuracy:.4f}")


class RedNeuronalRegresion:
    def __init__(self, input_size, hidden_size=8, learning_rate=0.03, seed=5):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 0.3, size=(input_size, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.W2 = rng.normal(0, 0.3, size=(hidden_size, 1))
        self.b2 = np.zeros(1)
        self.learning_rate = learning_rate

    def _forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        y_hat = a1 @ self.W2 + self.b2
        return z1, a1, y_hat

    def fit(self, X, y, epochs=5000):
        y = y.reshape(-1, 1)
        n = len(X)
        for _ in range(epochs):
            z1, a1, y_hat = self._forward(X)
            error = y_hat - y
            d_y_hat = 2 * error / n
            dW2 = a1.T @ d_y_hat
            db2 = d_y_hat.sum(axis=0)
            da1 = d_y_hat @ self.W2.T
            dz1 = da1 * (z1 > 0)
            dW1 = X.T @ dz1
            db1 = dz1.sum(axis=0)
            self.W2 -= self.learning_rate * dW2
            self.b2 -= self.learning_rate * db2
            self.W1 -= self.learning_rate * dW1
            self.b1 -= self.learning_rate * db1

    def predict(self, X):
        return self._forward(X)[2].ravel()


def punto_3_red_neuronal(rows):
    print("\nPUNTO 3 - Regresion con red neuronal")
    print("-" * 45)

    prices, time_index, months, returns = build_features(rows)
    X = np.column_stack([time_index[1:], months[1:], prices[:-1], returns[1:]])
    y = prices[1:]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
    X_train_s, X_test_s, mean_x, std_x = standardize_train_test(X_train, X_test)
    y_mean = y_train.mean()
    y_std = y_train.std() or 1
    y_train_s = (y_train - y_mean) / y_std

    model = RedNeuronalRegresion(input_size=X.shape[1], hidden_size=8, learning_rate=0.03, seed=9)

    print("Inicio de entrenamiento...")
    model.fit(X_train_s, y_train_s, epochs=5000)
    print("Modelo entrenado!")

    pred_s = model.predict(X_test_s)
    pred = pred_s * y_std + y_mean
    mae = mean_absolute_error(y_test, pred)
    rmse = root_mean_squared_error(y_test, pred)

    next_feature = np.array([[len(rows), (rows[-1]["month"] % 12) + 1, prices[-1], returns[-1]]], dtype=float)
    next_feature_s = (next_feature - mean_x) / std_x
    next_price = model.predict(next_feature_s)[0] * y_std + y_mean

    print("Caso: red neuronal para predecir el precio del oro del siguiente mes.")
    print(f"Prediccion siguiente mes: {next_price:.2f} USD")
    print(f"Error MAE en prueba: {mae:.2f}")
    print(f"Error RMSE en prueba: {rmse:.2f}")
    print("Primeras predicciones de prueba [real, predicho]:")
    print(np.c_[y_test[:5], pred[:5]])


if __name__ == "__main__":
    rows, source = load_gold_dataset()
    print(f"Fuente de datos: {source}")
    print(f"Registros cargados: {len(rows)}")
    print(f"Primeros 5 registros: {rows[:5]}")

    if len(rows) < 12:
        raise SystemExit("Se necesitan al menos 12 registros mensuales para entrenar los modelos.")

    punto_1_regresion_lineal_simple(rows)
    punto_2_regresion_logistica(rows)
    punto_3_red_neuronal(rows)
