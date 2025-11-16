from tensorflow import keras

import keras_tuner as kt

class RandomSearchTuner(kt.RandomSearch):

    def run_trial(self, trial, *args, **kwargs):
        hp = trial.hyperparameters
        batch_size = hp.Choice("batch_size", values=[64, 128, 256, 512])
        kwargs["batch_size"] = batch_size
        return super().run_trial(trial, *args, **kwargs)
