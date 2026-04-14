# AI-Powered Predictive Maintenance System for IoT Devices

## Overview

This project builds a machine learning system that predicts industrial machine failures using simulated IoT sensor data.

## Problem

Unexpected machine failures cause production downtime and financial losses in industries such as manufacturing, aviation, and power plants.

## Solution

A predictive maintenance model analyzes sensor data to detect early warning signs of machine failure.

## Dataset

AI4I 2020 Predictive Maintenance Dataset

Sensors used:

* Air temperature
* Process temperature
* Rotational speed
* Torque
* Tool wear

Target:

* Machine failure (0 = normal, 1 = failure)

## Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

## Machine Learning Model

Random Forest Classifier

## Results

Model accuracy ≈ 90-99%

## Visualizations

* Confusion Matrix
* Failure Distribution
* Sensor Correlation Heatmap
* Feature Importance
* Sensor Trend Analysis

## Installation

Install dependencies:

pip install -r requirements.txt

## Run Project

python main.py

## Output

The system generates:

* failure predictions
* evaluation metrics
* visualization graphs

## Future Improvements

* real-time IoT data simulation
* anomaly detection
* dashboard interface
