# SCOUTIUM - NEW PLAYER PREDICTION

import joblib
import pandas as pd

# Load the saved model and preprocessing objects
bundle = joblib.load("scoutium_model.joblib")

model = bundle["model"]
scaler = bundle["scaler"]
encoder = bundle["encoder"]
num_cols = bundle["num_cols"]
feature_names = bundle["feature_names"]
le = bundle["label_encoder"]


def predict_player(player_data):

    player = pd.DataFrame([player_data])

    # Standardize numerical features
    player[num_cols] = scaler.transform(player[num_cols])

    # Encode player position
    encoded = encoder.transform(player[["position_id"]])

    for i, col in enumerate(
        encoder.get_feature_names_out(["position_id"])
    ):
        player[col] = encoded[:, i]

    player = player.drop(columns="position_id")
    player = player[feature_names]

    # Predict player potential
    prediction = model.predict(player)
    probability = model.predict_proba(player)[0, 1]

    return le.inverse_transform(prediction)[0], probability


# Create a hypothetical new player
new_player = {col: 78.0 for col in num_cols}
new_player["position_id"] = 10

# Predict the new player's potential
label, probability = predict_player(new_player)

print("Predicted Potential:", label)
print(f"Highlighted Probability: {probability:.2%}")