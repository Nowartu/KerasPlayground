import keras.saving
from keras import Sequential
from keras.layers import LSTM, Dropout, Dense, Input
from keras.optimizers import Adam


def get_model(cd):

    # load model from memory if exists
    try:
        model = keras.saving.load_model(f"models/{cd.name}.keras")
        return model
    except Exception:
        model = Sequential([
            Input(shape=(cd.lookback, len(cd.cols), )),
            LSTM(128, return_sequences=True),
            Dropout(0.2),
            LSTM(64),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1, activation="linear")
        ])

        model.compile(optimizer=Adam(learning_rate=3e-4), loss="mse", metrics=["mae"])
        #model.summary()

    return model



