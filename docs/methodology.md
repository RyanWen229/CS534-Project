# Methodology: Hierarchical Dual-Graph Spatio-Temporal Network for Flight-Delay Prediction

## 1. Problem Formulation (Spotlight Specification)

We study **short-horizon arrival-delay regression** on the U.S. National Airspace System (NAS) using the **Aeolus** dataset [Xu et al., 2025]:

- **Target:** Continuous arrival delay $y_f = \text{ARR\_DELAY}_f \in \mathbb{R}$ (in minutes) for each scheduled flight $f = (c_f, o_f, d_f, t^{\text{dep}}_f)$, where $c_f \in \mathcal{C}$ is the operating carrier (`OP_CARRIER`), $o_f, d_f \in \mathcal{A}$ are the origin and destination airports (`ORIGIN`, `DEST`), and $t^{\text{dep}}_f$ is the scheduled departure timestamp in UTC.
- **Prediction Cutoff:** Strictly **60 minutes prior to scheduled departure**:
  $$t^{\text{cut}}_f = t^{\text{dep}}_f - 60\text{ min}.$$
  Only information **causally observable at or before $t^{\text{cut}}_f$** may enter the model (no actual departure/taxi/wheels-off/arrival times for $f$, and no future outcomes of other flights).
- **Chronological Evaluation:**
  - **Train:** 2022
  - **Validation / Development:** 2023
  - **Held-out Test:** 2024 (all available dates)
- **Primary Metrics:** Mean Absolute Error ($\text{MAE}$, in minutes) and Root Mean Squared Error ($\text{RMSE}$, in minutes), evaluated overall and across controlled structural ablations (*Airport-only*, *Airline-only*, *Flat Cell GNN*, and *Full Hierarchical Dual-Graph*).

---

## 2. Addressing the Advisor's Critique: Preserving Airport–Airline Hierarchy

> **Advisor feedback:** *"You're using nodes and GNNs, but seems to lose some of the hierarchical information as it was posed with airport and airline relations. It's not clear that GNN covers that."*

### Why a Flat GNN Loses Hierarchical Structure

In the initial spotlight sketch, each operational unit is a **carrier–airport cell** $v = (c, a)$ (e.g., *Delta at ATL*, *United at ATL*, *Delta at ORD*), connected by two types of flat pairwise edges:
1. `same_airport`: $(c, a) \leftrightarrow (c', a)$ for $c' \neq c$,
2. `same_airline`: $(c, a) \leftrightarrow (c, a')$ for $a' \neq a$.

Treating this as a flat graph over $(c, a)$ nodes has three structural flaws:
1. **Collapsed part-of hierarchy:** Every carrier at airport $a$ is connected in an unweighted clique, and every airport served by airline $c$ is connected in an unweighted clique. There are **no explicit Airport-level or Airline-level representations** ($s_a(t), s_c(t)$) that separate *airport-wide infrastructure state* (runways, ATC ground stops, local weather) and *airline-wide operational state* (crew/IT/hub disruptions) from *local carrier–airport terminal state* $z_{c,a}(t)$.
2. **Missing inter-airport spatial topology (Graph 1):** Connecting only carriers *within* the same airport ignores **neighboring airports** $a' \in \mathcal{N}_{\text{apt}}(a)$—yet runway congestion, convective weather fronts, and airspace bottlenecks propagate *between* nearby and heavily connected airports [Wu et al., 2024; Sun et al., 2022].
3. **Missing directed airline flow topology (Graph 2):** An unweighted `same_airline` clique treats Delta's tiny spoke station identically to Delta's primary inbound hub feeding ATL. In reality, airline-internal delay propagation follows **directed carrier flight flows** $(c, a') \to (c, a)$ weighted by how many of carrier $c$'s flights flow from $a'$ into $a$ (reflecting aircraft turnaround and crew rotation intensity) [Xu et al., 2025; Guo et al., 2020].

### Our Solution: 3-Level Hierarchical Dual-Graph GNN (`HierDualFlightNet`)

Grounded in **heterogeneous/hierarchical message passing** (R-GCN [Schlichtkrull et al., 2018], HGT [Hu et al., 2020], bipartite/hypergraph incidence pooling [Feng et al., 2019; Chien et al., 2022]) and **multi-graph spatiotemporal flight delay networks** (STPN [Wu et al., 2024], DST-GAT [Sun et al., 2022], SGDAN [Guo et al., 2020]), we explicitly preserve a **3-level operational hierarchy** coupled with **two domain-grounded graphs**:

```
Level 2 (Macro Entities & Dual Graphs)
  [Airport Supernodes s_a(t)] <--- Graph 1: Airport Neighbor Graph G_apt (routes + geo distance)
  [Airline Supernodes s_c(t)] <--- Graph 2: Airline Flow Graph G_flow (directed carrier flows)
         ▲  bottom-up pooling                 │  top-down broadcast
         │  (traffic-weighted attn)           ▼  (gated residual fusion)
Level 1 (Meso Carrier–Airport Cells)
  [Cell states z_{c,a}(t)  -->  h_{c,a}(t)]   (shared temporal encoder over K lookback bins)
                                              │  endpoint readout (origin + dest)
                                              ▼
Level 0 (Micro Target Flight)
  [Flight f = (c, o, d, t_dep) + Attributes T_f]  -->  MLP  -->  Predicted ARR_DELAY (min)
```

---

## 3. Mathematical Formulation

Let time be discretized into uniform bins of width $\Delta$ (default $\Delta = 60\text{ min}$, configurable to $30\text{ min}$). All flights whose cutoff $t^{\text{cut}}_f$ falls in bin $b$ share the causal snapshot at time $b$.

### Stage 1: Shared Temporal Encoder (Level 1 — Carrier–Airport Cells)

For each active carrier–airport cell $v = (c, a) \in \mathcal{V}_{\text{cell}}$, we construct a lookback window of $K$ recent bins (default $K = 6$ hours: $[b-K+1, \dots, b]$). Each bin $k$ contains strictly cutoff-observable features $\mathbf{x}_{c,a,k} \in \mathbb{R}^{F_{\text{cell}}}$:
- Observed arrival delay mean & std (flights with `actual_arr_utc <= t_cut`)
- Observed departure delay mean & std (flights with `actual_dep_utc <= t_cut`)
- Completed departure count & arrival count (log-scaled)
- Scheduled departure volume in bin $k$ (log-scaled)
- **Overdue departure count & mean overdue minutes** (flights with `sched_dep_utc <= t_cut` and `actual_dep_utc > t_cut` or missing—a high-signal, leakage-free indicator of active ground congestion)
- **Observation masks** $m^{\text{arr}}_{c,a,k}, m^{\text{dep}}_{c,a,k}, m^{\text{ovd}}_{c,a,k} \in \{0, 1\}$ so the encoder distinguishes *"zero delay"* from *"no flights observed in this bin"*.

A shared temporal encoder (GRU + temporal attention pooling, or 1D-CNN) maps the sequence $\{\mathbf{x}_{c,a,k}\}_{k=1}^K$ plus static cell/airport/carrier embeddings to the local cell state:
$$\mathbf{z}_{c,a}(b) = \text{TempEnc}\!\left(\{\mathbf{x}_{c,a,k}\}_{k=1}^K,\; \mathbf{e}_c,\; \mathbf{e}_a\right) \in \mathbb{R}^d.$$

### Stage 2: Bottom-Up Hierarchical Pooling (Level 1 $\to$ Level 2)

Cells aggregate bottom-up into two distinct macro supernode sets via **traffic- and attention-weighted pooling** (with activity masks so inactive cells contribute zero):

1. **Airport Supernodes** $\mathbf{s}_a(b) \in \mathbb{R}^d$ for $a \in \mathcal{A}$:
   $$\alpha^{\text{apt}}_{c \to a} = \text{softmax}_{c \in \mathcal{C}(a)}\!\left(\mathbf{q}_{\text{apt}}^\top \tanh(\mathbf{W}_{\text{apt}} \mathbf{z}_{c,a}(b)) + \gamma_{\text{apt}} \log(1 + n_{c,a})\right), \quad \mathbf{s}_a(b) = \sum_{c \in \mathcal{C}(a)} \alpha^{\text{apt}}_{c \to a}\, \mathbf{z}_{c,a}(b).$$
2. **Airline Supernodes** $\mathbf{s}_c(b) \in \mathbb{R}^d$ for $c \in \mathcal{C}$:
   $$\alpha^{\text{air}}_{a \to c} = \text{softmax}_{a \in \mathcal{A}(c)}\!\left(\mathbf{q}_{\text{air}}^\top \tanh(\mathbf{W}_{\text{air}} \mathbf{z}_{c,a}(b)) + \gamma_{\text{air}} \log(1 + n_{c,a})\right), \quad \mathbf{s}_c(b) = \sum_{a \in \mathcal{A}(c)} \alpha^{\text{air}}_{a \to c}\, \mathbf{z}_{c,a}(b).$$

In addition, for each cell $(c, a)$ we can compute a **leave-one-out airport peer summary** $\mathbf{s}^{\text{-}c}_a(b)$ (other carriers at the same airport $a$, excluding $c$), matching the spotlight's *"Other carriers, same airport"* signal without self-leakage.

### Stage 3: Dual-Graph Macro Propagation (Level 2)

Both graphs are constructed **strictly from training data (2022) schedules and coordinates** (no delay labels used to build edges) and frozen for 2023/2024:

1. **Graph 1 — Airport Neighbor Graph $\mathcal{G}_{\text{apt}} = (\mathcal{A}, \mathcal{E}_{\text{apt}})$:**
   - Directed edges $(a' \to a)$ exist if $a'$ sends scheduled traffic to $a$ (top-$k_{\text{route}}$ inbound corridors) OR $a'$ is within geographic proximity $R_{\text{geo}}$ km (via Haversine distance on `O_LATITUDE, O_LONGITUDE`).
   - Edge attributes $\mathbf{e}_{a' \to a} = [\log(1 + \text{vol}_{a' \to a}),\; \exp(-d_{\text{geo}}(a', a) / \sigma_d),\; \mathbb{I}(\text{route edge})]$.
   - An edge-aware Graph Attention layer (GATv2-style) updates airport supernodes:
     $$\tilde{\mathbf{s}}_a(b) = \text{LayerNorm}\!\left(\mathbf{s}_a(b) + \text{GAT}_{\text{apt}}\!\left(\mathbf{s}_a(b), \{\mathbf{s}_{a'}(b), \mathbf{e}_{a' \to a}\}_{a' \in \mathcal{N}_{\text{apt}}(a)}\right)\right).$$

2. **Graph 2 — Airline Flow Graph $\mathcal{G}_{\text{flow}} = (\mathcal{V}_{\text{cell}}, \mathcal{E}_{\text{flow}})$:**
   - Directed carrier-specific edges $(c, a') \to (c, a)$ exist whenever airline $c$ operates scheduled flights from $a'$ to $a$ during training (top-$k_{\text{flow}}$ inbound stations per $(c, a)$ cell).
   - Edge attributes $\mathbf{e}^{(c)}_{a' \to a} = [\log(1 + \text{vol}^{(c)}_{a' \to a}),\; p^{(c)}_{a' \to a},\; \overline{\text{elapsed}}^{(c)}_{a' \to a}]$, where $p^{(c)}_{a' \to a}$ is the share of carrier $c$'s arrivals at $a$ coming from $a'$.
   - A directed flow attention layer propagates airline-specific inbound stress along carrier $c$'s network:
     $$\mathbf{m}^{\text{flow}}_{c,a}(b) = \text{GAT}_{\text{flow}}\!\left(\mathbf{z}_{c,a}(b), \{\mathbf{z}_{c,a'}(b), \mathbf{e}^{(c)}_{a' \to a}\}_{a' \in \mathcal{N}^{\text{in}}_{c}(a)}\right).$$

### Stage 4: Top-Down Hierarchical Broadcast & Gated Fusion (Level 2 $\to$ Level 1)

Each cell $(c, a)$ receives:
- **Own local state:** $\mathbf{z}_{c,a}(b)$
- **Airport hierarchical context:** $\mathbf{u}^{\text{apt}}_{c,a}(b) = \text{Proj}_{\text{apt}}([\mathbf{s}^{\text{-}c}_a(b),\; \tilde{\mathbf{s}}_a(b)])$
- **Airline hierarchical context:** $\mathbf{u}^{\text{air}}_{c,a}(b) = \text{Proj}_{\text{air}}([\mathbf{m}^{\text{flow}}_{c,a}(b),\; \mathbf{s}_c(b)])$

A learned **softmax/sigmoid hierarchical gate** fuses these streams so the model can dynamically weight airport congestion vs. airline disruption (e.g., relying more on $\mathbf{u}^{\text{apt}}$ during a local blizzard and more on $\mathbf{u}^{\text{air}}$ during a carrier-wide hub meltdown):
$$\mathbf{h}_{c,a}(b) = \text{LayerNorm}\!\left(\mathbf{z}_{c,a}(b) + \mathbf{g}^{\text{apt}}_{c,a} \odot \mathbf{u}^{\text{apt}}_{c,a}(b) + \mathbf{g}^{\text{air}}_{c,a} \odot \mathbf{u}^{\text{air}}_{c,a}(b)\right).$$

### Stage 5: Flight-Level Readout (Level 1 $\to$ Level 0)

For target flight $f = (c, o, d, t^{\text{dep}}_f)$ in snapshot bin $b$:
$$\hat{y}_f = \text{MLP}_{\text{head}}\!\left(\left[\mathbf{h}_{c,o}(b),\; \mathbf{h}_{c,d}(b),\; \tilde{\mathbf{s}}_o(b),\; \tilde{\mathbf{s}}_d(b),\; \mathbf{s}_c(b),\; \phi(T_f)\right]\right),$$
where $\phi(T_f)$ encodes target flight attributes (carrier embedding, origin/dest embeddings, scheduled departure/arrival cyclical sin/cos time, day-of-week, month, scheduled elapsed time, Haversine route distance, and optional cutoff-safe weather).

---

## 4. Controlled Ablation & Baseline Matrix

To rigorously validate both the spotlight hypothesis (*airport + airline context*) and the advisor's question (*does explicit hierarchy + dual graphs beat flat GNNs?*), every model is evaluated on the **exact same 2022/2023/2024 splits, identical 60-min cutoff, and identical test flights**:

| Model / Variant | Level 1 (Cell) | Level 2 Hierarchy | Graph 1 ($\mathcal{G}_{\text{apt}}$) | Graph 2 ($\mathcal{G}_{\text{flow}}$) | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CatBoost + History** [Prokhorenkova et al., 2018] | Tabular summaries | No | No | No | Strongest non-graph tabular baseline |
| **Tabular MLP + History** | Tabular summaries | No | No | No | Neural non-graph baseline |
| **Airport-Only STPN-style** [Wu et al., 2024] | Airport-only | No | Yes | No | Pure airport spatiotemporal GNN baseline |
| **`no_graph` (Cell TempEnc)** | Yes | No | No | No | Isolates value of temporal cell state alone |
| **`flat_cell` (Spotlight Flat GNN)** | Yes | No (flat cliques) | No | No | Directly tests advisor's critique (flat vs. hierarchical) |
| **`airport_only` (Hier. Airport)** | Yes | Airport only | Yes | No | Spotlight ablation: Airport context only |
| **`airline_only` (Hier. Airline)** | Yes | Airline only | No | Yes | Spotlight ablation: Airline context only |
| **`full` (`HierDualFlightNet`)** | Yes | Airport + Airline | Yes | Yes | Full proposed hierarchical dual-graph model |

---

## 5. References

1. **Xu et al. (2025).** *Aeolus: A Multi-structural Flight Delay Dataset.* NeurIPS 2025 (Datasets and Benchmarks Track). arXiv:2510.26616.
2. **Wu et al. (2024).** *Spatiotemporal Propagation Learning for Network-Wide Flight Delay Prediction (STPN).* IEEE TNNLS.
3. **Sun et al. (2022).** *Flight Delay Prediction with Dynamic Spatio-Temporal Graph Attention Networks (DST-GAT).*
4. **Guo et al. (2020).** *SGDAN: A Spatio-Temporal Graph Dual-Attention Neural Network for Quantified Flight Delay Prediction.* IEEE VTC2020-Spring.
5. **Prokhorenkova et al. (2018).** *CatBoost: unbiased boosting with categorical features.* NeurIPS 2018.
6. **Schlichtkrull et al. (2018).** *Modeling Relational Data with Graph Convolutional Networks (R-GCN).* ESWC 2018.
7. **Hu et al. (2020).** *Heterogeneous Graph Transformer (HGT).* WWW 2020.
8. **Chien et al. (2022).** *You are AllSet: A Multiset Function Framework for Hypergraph Neural Networks.* ICLR 2022.
