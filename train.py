import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

def train_model(cd, callbacks):
    """
    Trains model
    :param cd: company data
    :param model: model to be trained
    :param callbacks: callback functions used during training
    :return: None
    """
    train_scaled = cd.train_scaled
    val_scaled = cd.val_scaled

    #create tensor for training
    X_train, y_train = cd.create_sequences(train_scaled, cd.prediction)

    #create tensors for validation (they must contain data from previous days - tensors from training)
    X_val, y_val = cd.create_sequences(np.vstack([train_scaled[-cd.lookback:], val_scaled]), cd.prediction)


    cd.model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=cd.epochs,
        batch_size=cd.batch_size,
        callbacks=callbacks,
        verbose=2,
        shuffle=False
    )


def evaluate_model(cd):
    """
    Check accuracy of a model on test data
    :param cd: company data
    :param model: model to use for prediction
    :return:
    """

    #create tensors for test
    X_test, y_test = cd.create_sequences(np.vstack([cd.val_scaled[-cd.lookback:], cd.test_scaled]), horizon=cd.prediction)

    #predict value using model
    y_pred_scaled = cd.model.predict(X_test).squeeze()

    #invert data to common format
    y_pred = cd.invert_scale(y_pred_scaled)
    y_true = cd.invert_scale(y_test)

    #calculate error
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    return mae, rmse