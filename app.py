import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Constants and Parameters
def initialize_parameters():
    st.sidebar.header('Parameters')
    k = st.sidebar.slider('Mean-reversion speed (k)', 0.1, 5.0, 2.0)
    sigma = st.sidebar.slider('Volatility (σ)', 0.1, 2.0, 1.0)
    gamma = st.sidebar.slider('Risk aversion (γ)', -5.0, 0.9, -2.0)
    W0 = st.sidebar.slider('Initial wealth (W₀)', 0.1, 10.0, 1.0)
    T = st.sidebar.slider('Time horizon (T)', 0.1, 10.0, 1.0)
    X0 = st.sidebar.slider('Initial spread (X₀)', -5.0, 5.0, 0.0)
    return k, sigma, gamma, W0, T, X0

# Mathematical Functions
def C_tau(tau, gamma):
    nu = 1 / np.sqrt(1 - gamma)
    return np.cosh(nu * tau) + nu * np.sinh(nu * tau)

def D_tau(tau, gamma):
    nu = 1 / np.sqrt(1 - gamma)
    C_tau_val = C_tau(tau, gamma)
    return (nu * np.cosh(nu * tau) + nu**2 * np.sinh(nu * tau)) / C_tau_val

def optimal_position(x, tau, gamma):
    return -x * D_tau(tau, gamma)

def value_function(x, tau, gamma):
    return np.exp(-gamma * (x**2 / (2 * tau)))

# Simulation Functions
def simulate_ou_process(k, sigma, T, X0, steps=1000):
    dt = T / steps
    x = np.zeros(steps + 1)
    x[0] = X0
    for t in range(1, steps + 1):
        x[t] = x[t-1] + k * (0 - x[t-1]) * dt + sigma * np.sqrt(dt) * np.random.normal(0, 1)
    return x

def simulate_wealth(W0, x, tau, gamma):
    wealth = np.zeros_like(x)
    wealth[0] = W0
    for t in range(1, len(x)):
        alpha = optimal_position(x[t-1], tau, gamma)
        wealth[t] = wealth[t-1] + alpha * (x[t] - x[t-1])
    return wealth

# Plotting Functions
def plot_optimal_position(x, tau, gamma):
    fig = px.line(x=x, y=optimal_position(x, tau, gamma), labels={'x': 'Spread (Xₜ)', 'y': 'Optimal Position (αₜ)'}, title='Optimal Position vs. Spread')
    fig.update_layout(template='plotly_dark')
    return fig

def plot_value_function(x, tau, gamma):
    fig = px.line(x=x, y=value_function(x, tau, gamma), labels={'x': 'Spread (Xₜ)', 'y': 'Value Function (J)'}, title='Value Function vs. Spread')
    fig.update_layout(template='plotly_dark')
    return fig

def plot_time_value(tau, gamma):
    B_tau = C_tau(tau, gamma)
    fig = px.line(x=tau, y=B_tau, labels={'x': 'Time Left (τ)', 'y': 'Time Value (B(τ))'}, title='Time Value vs. Remaining Time')
    fig.update_layout(template='plotly_dark')
    return fig

def plot_threshold(tau, gamma):
    D_tau_val = D_tau(tau, gamma)
    threshold = 1 / D_tau_val
    fig = px.line(x=tau, y=threshold, labels={'x': 'Time Left (τ)', 'y': 'Threshold (1/D(τ))'}, title='Threshold for Position Cutting vs. Time')
    fig.update_layout(template='plotly_dark')
    return fig

# Main App
def main():
    st.title('Arbitrage under Power')
    k, sigma, gamma, W0, T, X0 = initialize_parameters()
    tau = np.linspace(0, T, 100)
    x = np.linspace(-5, 5, 100)
    
    # Simulate OU Process
    x_sim = simulate_ou_process(k, sigma, T, X0)
    wealth = simulate_wealth(W0, x_sim, tau, gamma)
    
    # Plots
    st.plotly_chart(plot_optimal_position(x, tau[-1], gamma))
    st.plotly_chart(plot_value_function(x, tau[-1], gamma))
    st.plotly_chart(plot_time_value(tau, gamma))
    st.plotly_chart(plot_threshold(tau, gamma))

if __name__ == '__main__':
    main()