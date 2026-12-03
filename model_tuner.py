import torch
import torch.nn as nn
import numpy as np


from data_handlers import *
import argparse

from pytorch_RNN import RNNModel
from pytorch_LSTM import LSTMModel
from model_driver import *


if __name__ == "__main__":



    parser = argparse.ArgumentParser(description='Language Prediction')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-epochs', type=int, default=50)
    parser.add_argument('--embed-size', type=int, default=400)
    parser.add_argument('--hidden-size', type=int, default=400)
    parser.add_argument('--grad-clipping', type=int, default=2)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--early-stopping-delta', type=int, default=0.01)
    parser.add_argument('--accuracy', type=int, default=0)
    # parser.add_argument('--resume', action='store_true', default=False)
    # parser.add_argument('--test', action='store_true', default=False)
    parser.add_argument('--save-model', type=str, default=None)
    parser.add_argument('--load-model', type=str, default=None)
    parser.add_argument('--evalsPerEpoch', type=int, default=2)
    parser.add_argument('--scheduler-step-size', type=int, default=5)
    parser.add_argument('--scheduler-gamma', type=int, default=0.3)

    parser.add_argument('--RNN', type=bool, default=True)
    parser.add_argument('--LSTM', type=bool, default=True)
    parser.add_argument('--sliding-window-RNN', type=bool, default=False)

    args = parser.parse_args()


    # CHANGE VALUES HERE TO CHANGE WHAT IT TUNED

    param_values = [50, 100, 200, 300, 400]
    data_filename_modifier = "embed_size"       #Make sure it's a valid string as part of a file path

    for tune_param in param_values:

        args.embed_size = tune_param
        args.save_model = f"{data_filename_modifier}_{tune_param}"
        print(f"Tuning at: {args.save_model}")



        print("Loading Data...")
        train, val, test, vocab = raw_load_all_data(train_batch_size=args.batch_size)
        print("Data Loaded")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = []
        if(args.load_model):
            #  TODO Fix...
            model_loaded = torch.load(args.load_model)
            models.append(model_loaded)
        else:
            if(args.RNN):
                models.append(RNNModel(len(vocab[0]), args.embed_size, args.hidden_size, device).to(device))
            if(args.LSTM):
                models.append(LSTMModel(len(vocab[0]), args.embed_size, args.hidden_size, device).to(device))
            if(args.sliding_window_RNN):
                raise NotImplementedError("Sliding window argument handling not implemented")
                # models.append(RNN_Model(len(vocab[0]), args.embed_size, args.hidden_size, device).to(device))


            train_results =[
                train_model(args, model, train, val) for model in models
            ]

    
