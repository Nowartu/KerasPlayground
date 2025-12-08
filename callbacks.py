from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

def get_callbacks(model_name):
    callbacks = [
        #monitors learning rate, ends training if for 12 epochs there is no improvements
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        #saves model if val_loss is better
        ModelCheckpoint(f"models/{model_name}.keras", monitor="val_loss", save_best_only=True),
        #if val_loss is not improving for 6 epochs change learning rate
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6)
    ]
    return callbacks