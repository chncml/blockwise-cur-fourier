# Blockwise CUR Fourier Approximation

Deterministic simultaneous row/column frequency-block enrichment
(blockwise CUR) for bivariate periodic Fourier coefficient matrices,
together with a complete reproducibility package for the Section 6
experiments (Tables 6.1–6.6, Figures 6.1–6.8).

> **Everything you need is in this file.** The full contents of
> `requirements.txt`, `.gitignore`, and `LICENSE` are reproduced verbatim
> in the [Appendices](#appendix-a-requirementstxt) so this README is
> self-contained.

---

## Table of contents

1. [Overview](#1-overview)
2. [Mathematical background](#2-mathematical-background)
3. [Algorithm](#3-algorithm)
4. [Repository layout](#4-repository-layout)
5. [Installation](#5-installation)
6. [Quick start](#6-quick-start)
7. [Running individual experiments](#7-running-individual-experiments)
8. [Running everything](#8-running-everything)
9. [Test functions](#9-test-functions)
10. [Experimental parameters](#10-experimental-parameters)
11. [Outputs and file naming](#11-outputs-and-file-naming)
12. [Reproducibility notes](#12-reproducibility-notes)
13. [Troubleshooting](#13-troubleshooting)
14. [Citation](#14-citation)
15. [License](#15-license)
16. [Appendix A — `requirements.txt`](#appendix-a-requirementstxt)
17. [Appendix B — `.gitignore`](#appendix-b-gitignore)
18. [Appendix C — `LICENSE`](#appendix-c-license)

---

## 1. Overview

This repository contains:

- A **deterministic blockwise CUR algorithm** that constructs a low-rank
  approximation of a bivariate periodic Fourier coefficient matrix by
  simultaneously enriching row and column frequency sets in blocks of
  size `(b1, b2)`.
- A **cached quadrature oracle** (`FourierCoefficientOracle`) that
  evaluates bivariate Fourier coefficients via separable
  Clenshaw–Curtis quadrature, minimizing the number of scalar integrals
  actually computed.
- A **reproducibility package** for all tables and figures in Section 6
  of the associated paper, including comparison baselines
  (Truncated SVD, QR-pivoted CUR, ACA), validation metrics, and error
  component decompositions.

The implementation is pure Python + NumPy/SciPy and requires no
compilation step.

---

## 2. Mathematical background

For a bivariate `2π`-periodic function `f : [-π, π]² → ℝ`, the Fourier
coefficients are
