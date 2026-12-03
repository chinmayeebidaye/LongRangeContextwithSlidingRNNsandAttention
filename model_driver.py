import torch
import torch.nn as nn
import numpy as np

import time
import math
from torch.nn.utils import clip_grad_norm_

import torch.nn.functional as F
from data_handlers import *
import argparse

from pytorch_RNN import RNNModel
from pytorch_LSTM import LSTMModel



def train_model(args, model: nn.Module, train_data_loader, dev_data_loader):
    # From DAN Homework
    """
    Train the model
    Keyword arguments:
    args: arguments 
    model: model to be trained
    train_data_loader: pytorch build-in data loader output for training examples
    dev_data_loader: pytorch build-in data loader output for dev examples
    accuracy: previous best accuracy
    device: cpu of gpu
    """
    epochs = args.num_epochs
    modelName = f"{type(model).__name__}_{args.save_model}" if args.save_model else type(model).__name__

    print("\n----------------------")
    print(f"Training: {modelName}")

    model.train()
    optimizer = torch.optim.Adamax(model.parameters())
    criterion = nn.CrossEntropyLoss(reduction="sum", ignore_index=PAD_IDX)
    learning_rate_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.scheduler_step_size, gamma=args.scheduler_gamma)

    # Initializations for Eval checks
    num_evals_per_epoch = args.evalsPerEpoch
    eval_steps = sorted(set(np.linspace(0, len(train_data_loader) - 1, num_evals_per_epoch + 1, dtype=int)[1:]))

    # Initializations for Early Stopping
    patience = args.patience
    min_delta = args.early_stopping_delta
    previous_val = np.inf
    last_update = 0

    def calc_lm_loss(sents):
        inputs, targets = sents[0].to(model.device), sents[1].to(model.device)
        outputs, _ = model(inputs)

        pad_mask = (targets != PAD_IDX)
        num_predicted = pad_mask.sum().item()
        # Gets the last output and compares it to the expected result
        predictions = torch.argmax(outputs, dim=-1)
        correct_tensor = ((predictions == targets) & pad_mask)
        correct = correct_tensor.sum().item()
        # Count times in top 5
        top5Idx = torch.topk(outputs, k=5, dim=-1).indices
        top5Correct = ((top5Idx == targets.unsqueeze(-1)).any(dim=-1) & pad_mask).sum().item()

        times_predicted_index = pad_mask.sum(dim=0)
        correct_predicted_index = correct_tensor.sum(dim=0)


        loss = criterion(outputs.transpose(1, 2), targets)
        return loss, num_predicted, correct, top5Correct, times_predicted_index, correct_predicted_index

    # Array to hold eval_stats at each eval and save to file.
    eval_stats = np.zeros((epochs*num_evals_per_epoch, 6)) 
    epoch_stats = np.zeros((epochs, 6)) 

    start_time = time.time()
    best_accuracy = args.accuracy

    # Train Loop
    for epoch in range(epochs):
        epoch_start_time = time.time()
        print(f"epoch {epoch}:")
        this_tokens = this_loss = tok_correct = top5_correct = total_tokens = epoch_grad_norm = 0
        times_predicted_index = torch.tensor([0])
        correct_predicted_index = torch.tensor([0])
        for idx, sents in enumerate(train_data_loader):

            # Calculate loss and backpropagate
            optimizer.zero_grad()
            loss, toks, toks_corr, top5, tpi, cpi = calc_lm_loss(sents)
            loss.backward()
            grad_norm = clip_grad_norm_(model.parameters(), args.grad_clipping) 
            optimizer.step()

            # Unpacking and saving values
            this_loss += loss.item()
            this_tokens += toks
            tok_correct += toks_corr
            top5_correct += top5
            times_predicted_index = pad_sequence([times_predicted_index, tpi]).sum(dim=1)
            correct_predicted_index = pad_sequence([correct_predicted_index, cpi]).sum(dim=1)

            epoch_grad_norm += grad_norm.item()
            total_tokens += toks


            # Evaluation / Data collection
            if idx in eval_steps:
                print(f" train_loss={this_loss / this_tokens:.4f}, ", end="")
                dev_accuracy, dev_top5_accuracy, perplexity, test_loss, test_tokens, dev_accuracy_by_index = evaluate(dev_data_loader, model, calc_lm_loss)

                total_tokens += test_tokens
                # [Epoch index, Train Loss, Dev Loss, Perplexity, Dev Accuracy, Dev Top5 Accuracy] 
                eval_stats[epoch * num_evals_per_epoch + eval_steps.index(idx)] = [round(epoch + (1/num_evals_per_epoch), 2), round(this_loss / this_tokens, 4), round(test_loss, 4), perplexity, round(dev_accuracy, 4), round(dev_top5_accuracy, 4)] 
                np.save(f"eval_performance_stats_{modelName}", eval_stats)

                if(previous_val - (test_loss)  >= min_delta):
                    last_update = epoch
                    previous_val = (test_loss)
                    best_accuracy = dev_accuracy
                    torch.save(model, f'model_{modelName}.pt')
                model.train()

        epoch_time_elapsed = time.time() - epoch_start_time
        print(f"Epoch took {(epoch_time_elapsed)//60}m {(epoch_time_elapsed)%60}s")

        if torch.cuda.is_available():
            peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2) # in MB's
            torch.cuda.reset_peak_memory_stats()
        else:
            peak_memory = -1

        train_accuracy_by_index = correct_predicted_index / times_predicted_index
        print("Train Accuracy by index: ")
        print(train_accuracy_by_index)

        # [Epoch time Elapsed, Tokens/s, Train Accuracy, Train top5 Accuracy, Total Accumulated Gradient_norm, Epoch Peak Memory Allocation] 
        epoch_stats[epoch] = [epoch_time_elapsed, round((total_tokens/epoch_time_elapsed), 4), round((tok_correct/this_tokens), 4), round((top5_correct/this_tokens), 4), epoch_grad_norm, peak_memory]
        np.save(f"epoch_performance_stats_{modelName}", epoch_stats)


        learning_rate_scheduler.step()
        if((last_update + patience) <= epoch or epoch == epochs-1):
            np.save(f"final_accuracy_by_position_{modelName}", train_accuracy_by_index.numpy())
        if((last_update + patience) <= epoch):
            print("Stopping Early...\n")
            break

    total_time_elapsed = time.time() - start_time
    print(f"Training took {(total_time_elapsed)//60}m {round((total_time_elapsed)%60, 4)}s")
    return best_accuracy



def evaluate(data_loader, model, loss_function):
    """
    evaluate the current model, get the accuracy for dev/test set
    Keyword arguments:
    data_loader: pytorch build-in data loader output
    model: model to be evaluated
    device: cpu of gpu
    """
    with torch.no_grad():
        model.eval()
        test_loss = test_tokens = tokens_correct = top5_correct = 0
        times_predicted_index = torch.tensor([0])
        correct_predicted_index = torch.tensor([0])
        for idx, sents in enumerate(data_loader):
            loss, toks, toks_corr, top5, tpi, cpi = loss_function(sents)
            # Unpacking and saving values
            test_loss += loss.item()
            test_tokens += toks
            tokens_correct += toks_corr
            top5_correct += top5
            times_predicted_index = pad_sequence([times_predicted_index, tpi]).sum(dim=1)
            correct_predicted_index = pad_sequence([correct_predicted_index, cpi]).sum(dim=1)

        print(f"test_loss={test_loss / test_tokens:.4f}, dev_perplexity={math.exp(test_loss / test_tokens):.4f}, dev_words={test_tokens}, accuracy={(tokens_correct/test_tokens):.4f}, top5 accuracy={(top5_correct/test_tokens):.4f}")  
        perplexity = math.exp(test_loss / test_tokens)

        accuracy_by_index = correct_predicted_index / times_predicted_index

        model.train()
        return (tokens_correct/test_tokens), (top5_correct/test_tokens), perplexity, (test_loss / test_tokens), test_tokens, accuracy_by_index

def test_model(data_loader, model):
    """
    Run the model on the test data
    """

    print("Testing Model...")
    criterion = nn.CrossEntropyLoss(reduction="sum", ignore_index=PAD_IDX)

    def calculate_stats(sents):
        inputs, targets = sents[0].to(model.device), sents[1].to(model.device)
        outputs, _ = model(inputs)

        pad_mask = (targets != PAD_IDX)
        num_predicted = pad_mask.sum().item()
        # Gets the last output and compares it to the expected result
        predictions = torch.argmax(outputs, dim=-1)
        correct_tensor = ((predictions == targets) & pad_mask)
        correct = correct_tensor.sum().item()
        # Count times in top 5
        top5Idx = torch.topk(outputs, k=5, dim=-1).indices
        top5Correct = ((top5Idx == targets.unsqueeze(-1)).any(dim=-1) & pad_mask).sum().item()

        times_predicted_index = pad_mask.sum(dim=0)
        correct_predicted_index = correct_tensor.sum(dim=0)
        loss = criterion(outputs.transpose(1, 2), targets)

        return loss, num_predicted, correct, top5Correct, times_predicted_index, correct_predicted_index
    
    with torch.no_grad():
        model.eval()
        
        test_loss = test_tokens = tokens_correct = top5_correct = 0
        times_predicted_index = torch.tensor([0], device=model.device)
        correct_predicted_index = torch.tensor([0], device=model.device)
        for idx, sents in enumerate(data_loader):
            loss, toks, toks_corr, top5, tpi, cpi = calculate_stats(sents)
            # Unpacking and saving values
            test_loss += loss.item()
            test_tokens += toks
            tokens_correct += toks_corr
            top5_correct += top5
            times_predicted_index = pad_sequence([times_predicted_index, tpi]).sum(dim=1)
            correct_predicted_index = pad_sequence([correct_predicted_index, cpi]).sum(dim=1)

        print(f"test_loss={test_loss / test_tokens:.4f}, test_perplexity={math.exp(test_loss / test_tokens):.4f}, test_words={test_tokens}, accuracy={(tokens_correct/test_tokens):.4f}, top5 accuracy={(top5_correct/test_tokens):.4f}")  
        perplexity = math.exp(test_loss / test_tokens)

        test_accuracy_by_index = correct_predicted_index / times_predicted_index

        test_stats = [round(test_loss / test_tokens, 4), round(test_loss, 4), perplexity, round((tokens_correct/test_tokens), 4), round((top5_correct/test_tokens), 4)] 
        np.save(f"test_stats_{type(model).__name__}", test_stats)

        print("Test Accuracy by index: ")
        print(test_accuracy_by_index)
        np.save(f"test_accuracy_by_position_{type(model).__name__}", test_accuracy_by_index.numpy())


        model.train()
        return (tokens_correct/test_tokens), (top5_correct/test_tokens), perplexity, (test_loss / test_tokens), test_tokens, test_accuracy_by_index



def Load_model_stats(model_value):
    """
    Loads arrays from files eval_performance_stats_{model_value}.npy and epoch_performance_stats_{model_value}.npy

    Eval_Array in format: [Epoch index, Train Loss, Dev Loss, Perplexity, Dev Accuracy, Dev Top5 Accuracy]

    Epoch_Array in format: [Epoch time Elapsed, Tokens/s, Train Accuracy, Train top5 Accuracy, Total Accumulated Gradient_norm, Epoch Peak Memory Allocation]

    Returns (Eval_Array, Epoch_Array)
    """
    eval = np.load(f"eval_performance_stats_{model_value}.npy")
    epoch = np.load(f"epoch_performance_stats_{model_value}.npy")
    return eval, epoch



if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Language Prediction')
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--test-batch-size', type=int, default=16)
    parser.add_argument('--num-epochs', type=int, default=50)
    parser.add_argument('--embed-size', type=int, default=400)
    parser.add_argument('--hidden-size', type=int, default=400)
    parser.add_argument('--grad-clipping', type=int, default=2)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--early-stopping-delta', type=float, default=0.01)
    parser.add_argument('--accuracy', type=int, default=0)
    parser.add_argument('--vocab-size', type=int, default=20000)
    # parser.add_argument('--resume', action='store_true', default=False)
    # parser.add_argument('--test', action='store_true', default=False)
    parser.add_argument('--save-model', type=str, default=None)
    parser.add_argument('--test-model', type=str, default=None)
    parser.add_argument('--evalsPerEpoch', type=int, default=2)
    parser.add_argument('--scheduler-step-size', type=int, default=5)
    parser.add_argument('--scheduler-gamma', type=int, default=0.3)

    parser.add_argument('--RNN', action='store_true', default=True)
    parser.add_argument('--LSTM', action='store_true', default=True)
    parser.add_argument('--sliding-window-RNN', action='store_true', default=False)

    args = parser.parse_args()

    if(args.test_model):
        model_loaded = torch.load(args.test_model, weights_only=False)
        args.vocab_size = model_loaded.nwords

    print("Loading Data...")
    train, val, test, vocab = raw_load_all_data(train_batch_size=args.batch_size, test_batch_size=args.test_batch_size, max_vocab=args.vocab_size)
    print("Data Loaded")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if(args.test_model):
        test_model(test, model_loaded)
    else:
        if(args.RNN):
            model = RNNModel(len(vocab[0]), args.embed_size, args.hidden_size, device).to(device)
            train_model(args, model, train, val)
            # Free RNN from GPU before creating the LSTM
            del model
            torch.cuda.empty_cache()

        if(args.LSTM):
            model = LSTMModel(len(vocab[0]), args.embed_size, args.hidden_size, device).to(device)
            train_model(args, model, train, val)
            del model
            torch.cuda.empty_cache()

        if(args.sliding_window_RNN):
            raise NotImplementedError("Sliding window argument handling not implemented")
            # models.append(RNN_Model(len(vocab[0]), args.embed_size, args.hidden_size, device).to(device))


    
