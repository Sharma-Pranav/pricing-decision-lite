
---

# **Pricing Decision Lite — Robust Price Under Uncertainty**

A reproducible decision sandbox for selecting a **deployable product price under uncertainty**, using **profit distributions**, **downside risk governance**, and **explicit decision rules**.

Designed to output **one defensible price decision** — not exploratory elasticity estimates.

---

## **Primary Narrative**

The executive-level conclusions of this repository are presented in:

* **Executive_Brief.md**

Supporting materials:

* **Technical_Brief.md** — modeling logic and governance rules
* **Appendix.md** — methodological clarifications and scope boundaries

All figures and conclusions are reproducible from the Streamlit app.

---

## **Dataset Modes**

This sandbox supports two data modes.

### **1. Synthetic Demand–Price Data (Default)**

Used to demonstrate **controlled price elasticity behavior**.

**Properties:**

* explicit elasticity parameter
* additive demand noise
* known cost structure
* fully reproducible

This mode illustrates *what optimal pricing should look like* under clean assumptions.

---

### **2. Observational Retail Data — UCI Online Retail (Local Only)**

Used to demonstrate **real-world pricing governance under uncertainty**.

**Properties:**

* transactional retail data
* time-varying prices
* observational (non-randomized) price movements
* aggregated to per-period SKU demand

No raw dataset files are redistributed.  
Users must obtain the dataset independently.

> Elasticity estimates in this mode are **observational, not causal**.

---

## **What This Repository Provides**

This repository implements:

* log–log demand specification
* bootstrap-based parameter uncertainty
* profit distributions across feasible prices
* downside risk quantiles (q10 / q5)
* governance thresholds for price deployment
* a **three-state pricing decision engine**:
  * OPTIMIZE
  * HOLD
  * NO-GO

This is not a pricing experiment framework.  
It is a **pricing decision governance system**.

---

## **Decision Principle**

The system evaluates candidate prices using:

```text
Median Profit  +  Downside Risk  →  Deploy / Hold / Reject
````

Naïve profit maximization is rejected if downside exposure violates governance thresholds.

---

## **Key Findings (Lite v0.1)**

### **1. Profit-optimal prices are often fragile.**

Prices that maximize expected profit frequently expose unacceptable downside risk.

---

### **2. Risk-aware pricing shifts or blocks deployment.**

In many cases, the system recommends:

* a safer price than the naïve optimum, or
* HOLD when leverage is insufficient, or
* NO-GO when no feasible price exists

---

### **3. Pricing decisions are regime-conditional.**

Observed behavior differs sharply between:

* controlled synthetic elasticity
* noisy observational retail data

Governance logic is therefore essential.

---

## **Repository Structure**

```text
/app.py                → Streamlit decision UI
/pricing_engine/       → demand, profit, optimization logic
/data/                 → empty (no raw data committed)
README.md
Executive_Brief.md
Technical_Brief.md
Appendix.md
requirements.txt
```

---

## **How to Run**

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## **What This Is Not**

* not a causal elasticity estimator
* not a promotion optimization system
* not a multi-SKU pricing engine
* not a reinforcement learning setup

Those belong to later integration phases.

---

## **Summary**

This repository delivers:

1. a **single deployable price recommendation**
2. explicit downside-aware pricing governance
3. a transparent decision audit trail
4. a reproducible Streamlit-based decision interface

> **When pricing decisions must be justified under uncertainty,
> a robust, governance-driven price is preferable to a naïve optimum.**

---

## **Version**

**Pricing Decision Lite — v0.1 (December 2025)**

---
