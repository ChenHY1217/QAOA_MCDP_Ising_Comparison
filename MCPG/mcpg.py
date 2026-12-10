"""
Copyright (c) 2024 Cheng Chen, Ruitao Chen, Tianyou Li, Zaiwen Wen
All rights reserved.
Redistribution and use in source and binary forms, with or without modification, are permitted provided that
the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the
   following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions
   and the following disclaimer in the documentation and/or other materials provided with the distribution.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED
WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
import torch
import yaml
import argparse
import time
import csv
import json
from pathlib import Path

from dataloader import dataloader_select
from model import simple
from sampling import sampler_select, sample_initializer


def mcpg_solver(nvar, config, data, verbose=False, history=None, elapsed_history=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    solver_start = time.perf_counter()
    sampler = sampler_select(config["problem_type"])
    change_times = int(nvar/10)  # transition times for metropolis sampling

    net = simple(nvar)
    net.to(device).reset_parameters()
    optimizer = torch.optim.Adam(net.parameters(), lr=config['lr_init'])

    start_samples = None
    for epoch in range(config['max_epoch_num']):

        if epoch % config['reset_epoch_num'] == 0:
            net.to(device).reset_parameters()
            regular = config['regular_init']

        net.train()
        if epoch <= 0:
            retdict = net(regular, None, None)
        else:
            retdict = net(regular, start_samples, value)

        retdict["loss"][0].backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        optimizer.step()

        # get start samples
        if epoch == 0:
            probs = (torch.zeros(nvar)+0.5).to(device)
            tensor_probs = sample_initializer(
                config["problem_type"], probs, config, data=data)
            temp_min, temp_min_info, temp_start_samples, value = sampler(
                data, tensor_probs, probs, config['num_ls'], 0, config['total_mcmc_num'])
            now_min_res = temp_min
            now_min_info = temp_min_info
            tensor_probs = temp_min_info.clone()
            tensor_probs = tensor_probs.repeat(1, config['repeat_times'])
            start_samples = temp_start_samples.t().to(device)

        # get samples
        if epoch % config['sample_epoch_num'] == 0 and epoch > 0:
            probs = retdict["output"][0]
            probs = probs.detach()
            temp_min, temp_min_info, start_samples_temp, value = sampler(
                data, tensor_probs, probs, config['num_ls'], change_times, config['total_mcmc_num'])
            # update now_max
            for i0 in range(config['total_mcmc_num']):
                if temp_min[i0] < now_min_res[i0]:
                    now_min_res[i0] = temp_min[i0]
                    now_min_info[:, i0] = temp_min_info[:, i0]

            # update if min is too small
            now_min = min(now_min_res).item()
            now_min_index = torch.argmax(now_min_res)
            now_max = max(now_min_res).item()
            now_max_index = torch.argmin(now_min_res)
            now_min_res[now_min_index] = now_min
            now_min_info[:, now_max_index] = now_min_info[:, now_min_index]
            temp_min_info[:, now_max_index] = now_min_info[:, now_min_index]

            # select best samples
            tensor_probs = temp_min_info.clone()
            tensor_probs = tensor_probs.repeat(1, config['repeat_times'])
            # construct the start point for next iteration
            start_samples = start_samples_temp.t()
            if verbose:
                print("o {:.3f}".format((min(now_min_res).item())))
        # Record best-so-far energy at every training epoch.
        if history is not None:
            history.append(min(now_min_res).item())
        del (retdict)
        if elapsed_history is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed_history.append(time.perf_counter() - solver_start)

    total_min = now_min_res
    best_sort = torch.argsort(now_min_res, descending=False)
    total_best_info = torch.squeeze(now_min_info[:, best_sort[0]])

    return min(total_min).item(), total_best_info, now_min_res, now_min_info

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str,
                        help="input the configuration file for the mcpg solver")
    parser.add_argument("problem_instance", type=str,
                        help="input the data file for the problem instance")

    parser.add_argument("--output-dir", default="results", help="Directory for convergence CSV and metadata")
    args = parser.parse_args()
    with open(args.config_file) as f:
        config = yaml.safe_load(f)

    path = args.problem_instance
    start_time = time.perf_counter()
    dataloader = dataloader_select(config["problem_type"])
    data, nvar = dataloader(path)
    dataloader_t = time.perf_counter()
    history = []
    elapsed_history = []
    res, solutions, _, _ = mcpg_solver(
        nvar, config, data, verbose=False, history=history,
        elapsed_history=elapsed_history
    )
    mcpg_t = time.perf_counter()


    print("OUTPUT: {:f}".format(res))
    print("DATA LOADING TIME: {:.4f}".format(dataloader_t - start_time))
    print("MCPG RUNNING TIME: {:.4f}".format(mcpg_t - dataloader_t))

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "mcpg_convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "elapsed_time", "min_f"])
        for epoch, (elapsed, energy) in enumerate(zip(elapsed_history, history)):
            writer.writerow([epoch, elapsed, energy])

    metadata = {
        "dataset": str(path),
        "config_file": args.config_file,
        "config": config,
        "nvar": nvar,
        "device": str(device),
        "data_loading_time": dataloader_t - start_time,
        "solver_wall_time": mcpg_t - dataloader_t,
        "best_energy": res,
        "epochs_recorded": len(history),
    }
    with (output / "mcpg_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Convergence CSV: {csv_path}")
    print(f"Metadata: {output / 'mcpg_metadata.json'}")
