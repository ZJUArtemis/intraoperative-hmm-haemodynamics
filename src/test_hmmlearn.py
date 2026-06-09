#!/home/lxk/anaconda3/envs/ana/bin/python
# -*- coding: utf-8 -*-
"""Test hmmlearn installation"""
from hmmlearn import hmm
import numpy as np

# Quick test: 3-state Gaussian HMM
model = hmm.GaussianHMM(n_components=3, covariance_type="full", n_iter=100)
X = np.random.randn(1000, 3)
model.fit(X)
print(f"hmmlearn OK. Converged: {model.monitor_.converged}")
print(f"Log-likelihood: {model.score(X):.2f}")
