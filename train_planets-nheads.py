#!/usr/bin/env python3

# Copyright (c) Meta Platforms, Inc. and affiliates.
# See file LICENSE.txt in the main directory.

import math
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import matplotlib.pyplot as plt
import tqdm
import argparse
import json
import os

from planets import PlanetsDataset
from model import ContextMemory
from argparse import Namespace
plt.style.use('bmh')

def save_model_and_config(model, config, filepath):
    """Save model parameters and configuration to file."""
    print(f"Saving model to {filepath}...")
    
    # Get model parameters using MLX tree utils
    model_dict = {}
    
    # Use the model's state which gives us a nested dictionary
    from mlx.utils import tree_flatten
    flat_params = tree_flatten(model.parameters())
    
    # Create a simple flat dictionary for saving
    for i, (key, param) in enumerate(flat_params):
        model_dict[key] = param
    
    # Also save the configuration
    config_dict = {
        'input_dim': config.input_dim,
        'n_head': config.n_head,
        'h_dim': config.h_dim,
        'bias': config.bias,
        'block_size': config.block_size,
        "batch_size": config.batch_size,
        "min_periods_in_block_size": config.min_periods_in_block_size,
        'v_shift': config.v_shift,
        'v_ban': config.v_ban,
        'complex': config.complex,
        'norm_keys': config.norm_keys,
        'scale_keys': config.scale_keys,
        'norm_vals': config.norm_vals,
        'attn_scale': config.attn_scale,
        'out_proj': config.out_proj,
        'out_sum': config.out_sum,
        'emb': config.emb,
        "eval_batch_size": config.eval_batch_size,
    }
    
    # Save using MLX's built-in save function
    mx.save_safetensors(filepath, model_dict)
    
    # Save config as JSON file
    config_filepath = filepath.replace('.safetensors', '_config.json')
    with open(config_filepath, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    print(f"Model saved to {filepath}")
    print(f"Config saved to {config_filepath}")

def load_model_and_config(filepath):
    """Load model parameters and configuration from file."""
    print(f"Loading model from {filepath}...")
    
    # Load configuration
    config_filepath = filepath.replace('.safetensors', '_config.json')
    if not os.path.exists(config_filepath):
        raise FileNotFoundError(f"Configuration file not found: {config_filepath}")
    
    with open(config_filepath, 'r') as f:
        config_dict = json.load(f)
    
    # Create config object
    config = Namespace(**config_dict)
    
    # Create model with loaded config
    model = ContextMemory(config)
    
    # Load model parameters
    model_dict = mx.load(filepath)
    
    # Update model parameters using tree_unflatten
    from mlx.utils import tree_unflatten
    params = tree_unflatten(list(model_dict.items()))
    model.update(params)
    mx.eval(model.parameters())
    
    print(f"Model loaded from {filepath}")
    print(f"Config loaded from {config_filepath}")
    
    return model, config

def parse_args():
    parser = argparse.ArgumentParser(description='Train planets model with arbitrary number of planets/heads')
    parser.add_argument('--num_planets', type=int, default=3, help='Number of planets (default: 3)')
    parser.add_argument('--num_heads', type=int, default=None, help='Number of attention heads (default: same as num_planets)')
    parser.add_argument('--block_size', type=int, default=800, help='Block size (default: 800)')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size (default: 64)')
    parser.add_argument('--total_iters', type=int, default=500, help='Total training iterations (default: 500)')
    parser.add_argument('--learning_rate', type=float, default=1e-2, help='Initial learning rate (default: 1e-2)')
    parser.add_argument('--seed', type=int, default=100, help='Random seed (default: 100)')
    parser.add_argument('--device', type=str, default='gpu', choices=['gpu', 'cpu'], help='Device to use (default: gpu)')
    parser.add_argument('--observer', type=str, default='sun', choices=['sun', 'planet'], help='Observer type (default: sun)')
    
    # Model saving/loading arguments
    parser.add_argument('--save_model', type=str, default=None, help='Path to save the trained model (e.g., model.safetensors)')
    parser.add_argument('--load_model', type=str, default=None, help='Path to load a pre-trained model (e.g., model.safetensors)')
    parser.add_argument('--skip_training', action='store_true', help='Skip training and only run evaluation/plotting')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Set defaults
    num_planets = args.num_planets
    num_heads = args.num_heads if args.num_heads is not None else num_planets
    
    print(f"Training with {num_planets} planets and {num_heads} attention heads")
    
    # Set device and seed
    np.random.seed(args.seed)
    mx.random.seed(args.seed)
    if args.device == 'gpu':
        mx.set_default_device(mx.gpu)
    else:
        mx.set_default_device(mx.cpu)

    # Check if we should load a pre-trained model
    if args.load_model:
        model, config = load_model_and_config(args.load_model)
        # Update dynamic values that might differ from saved config
        loaded_num_planets = config.input_dim // 2
        loaded_num_heads = config.n_head
        
        if loaded_num_planets != num_planets:
            print(f"Warning: Loaded model was trained with {loaded_num_planets} planets, but you specified {num_planets}")
            print(f"Using loaded model configuration: {loaded_num_planets} planets")
            num_planets = loaded_num_planets
            
        if loaded_num_heads != num_heads:
            print(f"Warning: Loaded model was trained with {loaded_num_heads} heads, but you specified {num_heads}")
            print(f"Using loaded model configuration: {loaded_num_heads} heads")
            num_heads = loaded_num_heads
    else:
        # Create dynamic configuration
        config = Namespace(
            input_dim=num_planets * 2,  # 2 components (sine, cosine) per planet
            n_head=num_heads,
            h_dim=2,
            bias=False,
            block_size=args.block_size,
            batch_size=args.batch_size,
            min_periods_in_block_size = 3,
            v_shift=1,
            v_ban=0,
            complex = True,
            norm_keys = False,
            scale_keys= False,
            norm_vals = False,
            attn_scale = 50,
            out_proj=True,
            out_sum=False,
            emb=False,
            eval_batch_size=5, # set eval_batch_size to 1 to speed up plotting
        )

        model = ContextMemory(config)
        mx.eval(model.parameters())

    scheduler = optim.linear_schedule(args.learning_rate, 5e-6, args.total_iters)
    optimizer = optim.AdamW(learning_rate=scheduler, betas=(.9,.999), weight_decay=0)

    train_dataset = PlanetsDataset(block_size=config.block_size, split="train", y_addition=0,
                                   min_periods_in_block_size=config.min_periods_in_block_size,
                                   observer=args.observer, numMoons=num_planets)

    val_dataset = PlanetsDataset(block_size=config.block_size, split="val", y_addition=0,
                                 min_periods_in_block_size=config.min_periods_in_block_size,
                                 observer=args.observer, numMoons=num_planets)

    def batch_iterate(batchsize, dataset):
        while True:
            ix = range(batchsize) # indices do not matter
            xy = [ dataset[i][0:2] for i in ix ]
            yield list(map(mx.stack, zip(*xy)))

    train_loader = batch_iterate(config.batch_size, train_dataset)
    val_loader = batch_iterate(1, val_dataset)
    
    # plot data
    if False:
        x, y, period, periods = train_dataset.get(0)
        # Dynamically plot each planet's trajectory
        for planet_idx in range(num_planets):
            sine_col = planet_idx * 2
            cosine_col = planet_idx * 2 + 1
            color = plt.cm.tab10(planet_idx)  # Use different colors for each planet
            plt.plot(x[:, sine_col], x[:, cosine_col], ".-", alpha=0.5, color=color, 
                    label=f'Planet {planet_idx + 1}')
        plt.legend()
    plt.show()

    # Train model (unless we're skipping training)
    if not args.skip_training and not args.load_model:
        print("Starting training...")
        model.train()

        def check_nan(x):
            if type(x) == dict:
                for y in x.values():
                    check_nan(y)
            elif type(x) == list:
                for y in x:
                    check_nan(y)
            elif mx.any(mx.isnan(x)):
                assert False
            
        def loss_fn(model, x, y):
            yhat,_,_ = model(x)
            check_nan(yhat)
            #---
            diff = mx.clip(yhat - y, a_min=-.5, a_max=.5)

            return diff.square().mean()
            #----
            #diff = yhat - y
            #diff = diff * mx.clip(diff, a_min=-.25, a_max=+.25)
            #return diff.abs().mean()
            #---
            #return nn.losses.mse_loss(yhat, y, reduction='mean')
            #---
            #return nn.losses.mse_loss(yhat[...,100:,:], y[...,100:,:], reduction='mean')

        loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
        losses = []

        for idx in (bar := tqdm.trange(args.total_iters)):
            x, y = next(iter(train_loader))
            loss, grads = loss_and_grad_fn(model, x, y)  # what about gradient clipping?
            losses.append(loss.item())
            check_nan(grads)
            optimizer.update(model, grads)
            mx.eval(model.parameters())
            # scheduler.step()
            bar.set_description(f"loss: {loss.item():.4f}")

        print("Training completed!")
        plt.plot(np.arange(args.total_iters), losses)
        plt.show()
        
        # Save model if requested
        if args.save_model:
            save_model_and_config(model, config, args.save_model)
    else:
        print("Skipping training")

    model.eval()

    # %%
    # generate and plot once
    def plotgen():
        plt.subplots(2, 1, figsize=(9, 6))
        for i, ds in enumerate([train_dataset, val_dataset]):
            plt.subplot(2, 1, i + 1)
            # Use safe indexing - pick a random index if not enough combinations
            idx = min(5 - 5*i, len(ds.all_periods) - 1) if len(ds.all_periods) > 0 else 0
            x, y, period, periods = ds.get(idx)
            out,*_ = model(x[None,...])
            thresh = config.block_size // 2
            gend = model.generate(x[None, :thresh, :], config.block_size - thresh)
            # crosses and lines (g.-)
            plt.title("train dataset" if i == 0 else "val dataset")
            plt.plot(y.mean(-1), "bx-", label="real", alpha=0.5)
            plt.plot(out[0].mean(-1), "g.-", label="teacherforced", alpha=0.5)
            plt.plot(
                range(thresh, thresh * 2),
                gend[0].mean(-1)[thresh:],
                "r.-",
                label="generated",
                alpha=0.5,
            )
            plt.ylim(-1, 1)
            for p in periods:
                plt.axvline(p, color="grey", alpha=1)
            plt.axvline(period, color="r")
            plt.legend(loc="upper right")
        plt.show()
    plotgen()
        
    # plot the generation error over n_gen_steps steps vs. context length
    def plotctx(n_gen_steps=20):
        np.random.seed(args.seed)
        fig, _ = plt.subplots(1, 2, figsize=(9, 6), sharey=True)
        
        fig.suptitle(f"generation error over {n_gen_steps} steps vs. context length")
        #fig.supylabel(f"mean(abs(generated - truth)) over {n_gen_steps} steps")
        #fig.supylabel(f"mean(abs(generated - truth))")
        
        for i, ds in enumerate([train_dataset, val_dataset]):
            plt.subplot(1, 2, i + 1)
            plt.ylim(-.05, 1)
            plt.title("train dataset" if i == 0 else "val dataset", fontsize=12)
            #x, y, period, periods = ds.get(5 - 5*i)
            # Use safe indexing for batch generation too
            idx = min(5 - 5*i, len(ds.all_periods) - 1) if len(ds.all_periods) > 0 else 0
            x, y, period, periods = ds.get_batch_with_shifted_startpoint(idx, batchsize=config.eval_batch_size)

            diffs = []
            for thresh in tqdm.tqdm(range(1, config.block_size - n_gen_steps)):
                #gend = model.generate(x[:, :thresh], n_gen_steps)[0]
                gend = model.generate(x[:, :thresh], n_gen_steps)
                diff = np.array((y[:, thresh-1:n_gen_steps+thresh-1] - gend[:, thresh:n_gen_steps+thresh]).abs()).mean()
                diffs.append(diff)

            plt.plot(diffs, "b-", label="real - generated", alpha=0.5)
            for p in periods:
                plt.axvline(p-1, color="grey", alpha=1)
                plt.text(p, 0.75, "period", rotation=90, verticalalignment="center")
            plt.axvline(period-1, color="r")
            plt.text(period, 0.75, "total period", rotation=90, verticalalignment="center", color="r")
            #if i == 1:
            #    plt.xlabel("context length for generation")
            if i==0:
                plt.ylabel(f"mean(abs(generated - truth))")
            plt.xlabel("context length for generation")
            

        plt.tight_layout()
        plt.show()
    plotctx(25)

    # %%
    # plot the attentions
    def plotatt():
        x, y, period, periods = val_dataset.get(0)
        out,_,att = model(x[None])
        for i in range(model.n_head):
            plt.figure(figsize=(8, 6))
            plt.imshow(np.array(att[0, i][:int(period)+100, :int(period)+100]))
            for p in periods:
                plt.axhline(p-1, color="grey")
            plt.axhline(period-1, color="red")
            plt.title(f'Attention Head {i+1}')
            plt.colorbar()
            plt.show()
    plotatt()

    # share the cmap
    def cmap(w):
        if config.complex:
            w = w.reshape(w.shape[0]//2, 2, w.shape[1]//2, 2) * 0.5
            return w.square().sum(axis=(1,3)).sqrt()
        else:
            return w.abs()
    def plotcmap():
        nplots = 3 if config.out_proj else 2
        plt.subplots(1, nplots, figsize=(3 + 3 * nplots, 4))
        plt.subplot(1, nplots, 1)
        plt.imshow(np.array(cmap(model.k_lin.weight)), cmap="viridis")
        plt.colorbar()
        plt.title("$W_{\\varphi}$")
        plt.axis('off')
        plt.subplot(1, nplots, 2)
        plt.imshow(np.array(cmap(model.v_lin.weight)), cmap="viridis")
        plt.colorbar()
        plt.title("$W_{\\psi}$")
        plt.axis('off')
        if config.out_proj:
            plt.subplot(1, nplots, 3)
            plt.imshow(np.array(cmap(model.out_proj.weight)), cmap="viridis")
            plt.colorbar()
            plt.title("$W_{z}$")
            plt.axis('off')
        plt.show()
    plotcmap()

if __name__ == "__main__":
    main()

