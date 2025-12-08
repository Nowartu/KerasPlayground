import pandas as pd
import numpy as np
from sqlite3 import connect

from callbacks import get_callbacks
from config import DATABASE, SQL_QUERY
from sklearn.preprocessing import StandardScaler
from predict import predict_next_day
from train import train_model, evaluate_model


class CompanyModelData(object):
    def __init__(
            self,
            company_name: str,
            name: str,
            model_func,
            predict_value: str = "Close",
            lookback: int = 30,
            val_size: int = 0.1,
            test_size = 0.1,
            epochs: int = 100,
            batch_size: int = 32,
            prediction: int = 1
    ):
        self.name = name
        self.company_name = company_name
        self.lookback = lookback
        self.val_size = val_size
        self.test_size = test_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.prediction = prediction

        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        self.train_scaled = None
        self.val_scaled = None
        self.test_scaled = None
        self.latest_scaled = None

        data = get_data(company_name, predict_value)
        data.to_csv("data.csv")

        self.cols = data.columns.values.tolist()
        self.predict_value = predict_value
        self.split_data(data)
        self.model = model_func(self)

    def get_predicted_index(self):
        return self.cols.index(self.predict_value)

    def split_data(self, data):
        """
        Splits data to three tensors: train, validation and test.
        :param data: dataframe with company data
        :return: None
        """
        #calculate number of rows for train, validate and test
        n_total = len(data)
        n_test = int(np.ceil(n_total * self.test_size))
        n_val = int(np.ceil((n_total - n_test) * self.val_size))
        n_train = n_total - n_val - n_test

        #split data to this three groups
        train_df = data.iloc[:n_train]
        val_df = data.iloc[n_train:n_train + n_val]
        test_df = data.iloc[n_train + n_val:]
        latest_df = data.iloc[-self.lookback:]

        #scale data to range [0, 1] fit it to train data
        self.feature_scaler.fit(train_df)

        self.train_scaled = self.feature_scaler.transform(train_df)
        self.val_scaled = self.feature_scaler.transform(val_df)
        self.test_scaled = self.feature_scaler.transform(test_df)
        self.latest_scaled = self.feature_scaler.transform(latest_df)

    def invert_scale(self, vector):
        """
        Inverts data to readable format
        :param vector: predicted value returned by the model
        :return: value in human format
        """
        filler = np.zeros((len(vector), len(self.cols)))
        filler[:, self.get_predicted_index()] = vector
        inverted = self.feature_scaler.inverse_transform(filler)[:, self.get_predicted_index()]
        return inverted

    def create_sequences(self, array, horizon=1):
        """
        Creates tensors to be put through model.
        :param array:
        :param horizon: prediction horizon
        :return:
        """
        X, y = [], []
        for i in range(len(array) - self.lookback - horizon + 1):
            X.append(array[i:i + self.lookback])
            y.append(array[i + self.lookback + horizon - 1, self.get_predicted_index()])
        return np.array(X), np.array(y)

    def train(self):
        train_model(self, get_callbacks(self.name))

    def evaluate(self):
        return evaluate_model(self)

    def predict(self):
        return predict_next_day(self)


def get_data(company_name: str, predict_value: str):
    """
    Get data from database for selected company name and put it to pandas df
    :param company_name: name of a company in database
    :param predict_value: parameter to predict
    :return: dataframe
    """

    with connect(DATABASE) as con:
        df = pd.read_sql(SQL_QUERY.format(company_name), con)

        # change in TARGET price in % in comparison to prev day
        df["return"] = np.log(df["Close"] / df["Close"].shift(1)).shift(1)

        # change in market during the day
        df["hl_spread"] = (df["Max"] - df["Min"]) / df["Open"]

        # change between Open and Close price
        df["oc_spread"] = (df["Close"] - df["Open"]) / df["Open"]

        # calculate moving averages for 5, 10, 20 and 50 days
        for w in [5, 10, 20, 50]:
            df[f"ma_{w}"] = df[predict_value].rolling(w).mean().shift(1)

        df["ma_ratio_5_20"] = df["ma_5"] / df["ma_20"]

        df = df.dropna().reset_index(drop=True)

        feature_cols = ["Open", "Max", "Min", "Close", "hl_spread", "oc_spread",
                        "ma_5", "ma_10", "ma_20", "ma_50", "ma_ratio_5_20", "return"]
        return df[feature_cols].copy()


