import numpy as np

def predict_next_day(cd):
    """
    Predicts future value for one day.
    :param cd: company data
    :param model: model to use for prediction
    :return: predicted value
    """
    X = cd.latest_scaled.reshape(1, cd.lookback, len(cd.cols))
    y_scaled = cd.model.predict(X).squeeze()
    return cd.invert_scale(np.array([y_scaled]))