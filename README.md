# Meta-Learning-Based Approximate Optimal Control for Morphing Aircraft

This repository provides the MATLAB implementation of a meta-learning-based approximate optimal control framework for morphing aircraft. It includes data collection, offline meta-learning, online dynamics estimation, and online adaptive dynamic programming control.

## Repository Structure

- `MLAOC/01-Data Collection`: Data collection under different morphing configurations.
- `MLAOC/02-Offline Meta-learning`: Offline domain-adversarial invariant meta-learning.
- `MLAOC/03-Online estimation`: Online dynamics and parameter estimation.
- `MLAOC/04-Online ADP`: Online approximate optimal control based on adaptive dynamic programming.

## Requirements

- MATLAB
- Deep Learning Toolbox or Neural Network Toolbox

## Usage

Run the folders in numerical order. The main scripts are:

1. `data_collection*.m`
2. `DAIML.m`
3. `realtime_time_estimation.m`
4. `CL_ADP_new.m`

Set the corresponding folder as the current MATLAB working directory before running each script.

## Citation

Please cite the associated paper if this code is useful for your research.
