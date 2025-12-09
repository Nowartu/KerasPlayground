import keras.saving
from keras import Sequential, Model, Variable, random
from keras.layers import LSTM, Dropout, Input,  Dense, Lambda, Multiply, MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D, Add, Softmax
from keras.optimizers import Adam
import tensorflow as tf

def get_lstm_model(cd):
    """
    Returns ML model with LSTM layer
    :param cd:
    :return:
    """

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


def transformer_block(x, head_size, num_heads, ff_dim, dropout=0.1):
    attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=head_size)(x, x)
    attn_output = Dropout(dropout)(attn_output)
    out1 = Add()([x, attn_output])
    out1 = LayerNormalization(epsilon=1e-6)(out1)

    ff_output = Dense(ff_dim, activation="relu")(out1)
    ff_output = Dense(x.shape[-1])(ff_output)
    ff_output = Dropout(dropout)(ff_output)
    out2 = Add()([out1, ff_output])
    out2 = LayerNormalization(epsilon=1e-6)(out2)
    return out2

def attention_pooling(x):
    scores = Dense(1)(x)
    scores = Softmax(axis=1)(scores)
    weighted = Multiply()([x, scores])
    out = Lambda(lambda t: tf.reduce_sum(t, axis=1))(weighted)
    return out

def get_transformer_model(cd):
    inputs = Input(shape=(cd.lookback, len(cd.cols), ))
    x = Dense(64, activation='relu')(inputs)
    x = LayerNormalization()(x)
    pos_emb = Variable(
        random.normal([1, cd.lookback, 64]),
        trainable=True,
        name="pos_emb"
    )
    x = x + pos_emb
    for _ in range(2):
        x = transformer_block(x, head_size=16, num_heads=4, ff_dim=128, dropout=0.1)
    #x = GlobalAveragePooling1D()(x)
    x = attention_pooling(x)
    x = Dense(32, activation="relu")(x)
    outputs = Dense(1, activation="linear")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model