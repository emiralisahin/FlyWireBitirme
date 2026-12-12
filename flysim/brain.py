"""FlyWire connectome leaky-integrate-and-fire network (GPU, sparse)."""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from .config import DATA_DIR, RESEARCH, LIFParams


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class LIFBrain:
    def __init__(self, params: LIFParams = LIFParams(), device: str | None = None,
                 conductance_idx=None, e_exc: float = 0.0, e_inh: float = -70.0,
                 syn_tau: tuple[float, float] | None = None, research: bool | None = None):
        """conductance_idx: neurons whose synaptic input is conductance-based
        (I = g (E - v), E_exc / E_inh); None keeps the whole model current-based.
        syn_tau: (tau_E, tau_I) ms for exponentially decaying conductances; each spike
        adds k*W/tau so the charge per spike at rest is unchanged. None = one-step pulse.
        research: apply the research preset (None = config.RESEARCH, i.e. FLYSIM_RESEARCH=1)."""
        self.research = RESEARCH if research is None else research
        if self.research and conductance_idx is None:
            conductance_idx = np.arange(sp.load_npz(DATA_DIR / "W.npz").shape[0])
        self.p = params
        self.dev = device or default_device()

        W = sp.load_npz(DATA_DIR / "W.npz")
        io = np.load(DATA_DIR / "io_idx.npz")
        self.in_left, self.in_right, self.out_idx = io["in_left"], io["in_right"], io["out_idx"]
        self.N = W.shape[0]

        wt = W.T.tocsr()
        self.WT = torch.sparse_csr_tensor(
            torch.from_numpy(wt.indptr).long(), torch.from_numpy(wt.indices).long(),
            torch.from_numpy(wt.data).float(), size=W.shape).to(self.dev)
        self.outT = torch.from_numpy(self.out_idx).long().to(self.dev)
        self.inL = torch.from_numpy(self.in_left).long().to(self.dev)
        self.inR = torch.from_numpy(self.in_right).long().to(self.dev)

        # Side of every descending (output) neuron
        cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
        cls.columns = [c.strip().lower().replace(" ", "_") for c in cls.columns]
        self.classification = cls
        sides = cls.iloc[self.out_idx]["side"].values
        self.out_left = np.where(sides == "left")[0]
        self.out_right = np.where(sides == "right")[0]

        self.v = torch.full((self.N,), self.p.v_rest, device=self.dev)
        self.s = torch.zeros((self.N,), device=self.dev)
        self.cidx = None
        self.syn_tau = syn_tau
        self.thr_vec = None            # per-neuron threshold (set_decision_neurons)
        self.adapt_idx = None
        self.tc_idx = None             # two-compartment neurons (set_decision_neurons)
        self.silence_idx = None        # neurons whose spikes are not propagated (ablation)
        self.rm_idx, self.rm_scale = None, 1.0   # per-neuron membrane resistance (set_intrinsic)
        self.tc_tau = self.tc_vrest = None       # per-neuron leak of two-compartment neurons (set_intrinsic)
        self.slow_tau = None                     # slow synapses on chosen edges (set_slow_synapses)
        self.tau_vec = None                      # per-neuron membrane time constant (set_tau)
        self.loom_drive, self.loom_k, self.loom_idx = 0.0, 0.0, None   # hybrid looming input (set_loom_drive)
        self.i_bias = None                       # per-neuron constant current (apply_fitted_params)
        if conductance_idx is not None and len(conductance_idx):
            self._init_conductance(wt, np.asarray(conductance_idx), e_exc, e_inh)
        if self.research:
            t = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
            ty = pd.Series(t["primary_type"].values, index=t["root_id"]).reindex(cls["root_id"]).fillna("").values
            self.set_decision_neurons(np.where(np.isin(ty, ["DNp01", "DNa01", "DNa02"]))[0],
                                      two_compartment=True, g_c=1.0, soma_frac=0.3)
        self.reset()

    def _init_conductance(self, wt, idx, e_exc, e_inh):
        """Split the incoming rows of `idx` into excitatory / inhibitory conductances.

        Scaled so one spike at v_rest gives exactly the current-based kick:
        g_exc per synapse = w_syn / (E_exc - v_rest), g_inh = w_syn / (v_rest - E_inh).
        """
        p = self.p
        sub = wt[np.sort(idx)].tocsr()
        pos, neg = sub.multiply(sub > 0).tocsr(), (-sub.multiply(sub < 0)).tocsr()
        csr = lambda m: torch.sparse_csr_tensor(
            torch.from_numpy(m.indptr).long(), torch.from_numpy(m.indices).long(),
            torch.from_numpy(m.data).float(), size=m.shape).to(self.dev)
        self.cidx = torch.from_numpy(np.sort(idx)).long().to(self.dev)
        self.Gpos, self.Gneg = csr(pos), csr(neg)
        self.e_exc, self.e_inh = e_exc, e_inh
        self.k_exc = p.w_syn / (e_exc - p.v_rest)
        self.k_inh = p.w_syn / (p.v_rest - e_inh)

    def set_decision_neurons(self, idx, thr_up=0.0, adapt_mv=0.0, tau_adapt=100.0,
                             two_compartment=False, g_c=0.5, soma_frac=0.0):
        """Raise the threshold of `idx` by thr_up mV and add spike-frequency adaptation:
        each spike adds adapt_mv to a hyperpolarising current that decays with tau_adapt.

        two_compartment: `idx` get a soma + dendrite. All synaptic input goes to the
        dendrite, the soma spikes, only the soma resets. g_c is the coupling per ms
        (leak is 1/tau = 0.05 per ms); leak + coupling are integrated exactly.
        soma_frac: share of the synaptic input that lands on the soma instead (W unchanged)."""
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=self.dev)
        self.tc_idx = idx if two_compartment else None
        if two_compartment:
            self.g_c, self.soma_frac = g_c, soma_frac
            self.vd = torch.full((len(idx),), self.p.v_rest, device=self.dev)
            if self.cidx is not None:
                self.tc_pos = torch.searchsorted(self.cidx, idx)
                assert bool((self.cidx[self.tc_pos] == idx).all()), "two-compartment neurons must be conductance-based too"
        self.thr_vec = torch.full((self.N,), self.p.thr, device=self.dev)
        self.thr_vec[idx] += thr_up
        self.adapt_idx, self.adapt_mv = idx, adapt_mv
        self.adapt_decay = float(np.exp(-self.p.dt / tau_adapt))
        self.a = torch.zeros(len(idx), device=self.dev)

    def set_intrinsic(self, idx, thr: float | None = None, rm_scale: float = 1.0,
                      v_rest: float | None = None):
        """Cell-type-specific excitability for `idx` (W unchanged):
        thr sets their firing threshold (mV); rm_scale multiplies the membrane resistance.
        Current-based neurons: the leak is divided by rm_scale and the synaptic + external input
        multiplied by it. Two-compartment neurons (set_decision_neurons): the leak conductance is
        divided by rm_scale (synaptic conductances unchanged) and the leak reverses at v_rest."""
        idx = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=self.dev)
        if self.tc_idx is not None:
            m = torch.isin(self.tc_idx, idx)
            self.tc_tau = torch.full((len(self.tc_idx),), self.p.tau, device=self.dev)
            self.tc_vrest = torch.full((len(self.tc_idx),), self.p.v_rest, device=self.dev)
            self.tc_tau[m] = self.p.tau * rm_scale
            if v_rest is not None:
                self.tc_vrest[m] = v_rest
            idx = idx[~torch.isin(idx, self.tc_idx)]   # the rest follow the current-based rule
        if thr is not None:
            if self.thr_vec is None:
                self.thr_vec = torch.full((self.N,), self.p.thr, device=self.dev)
            self.thr_vec[idx] = thr
        self.rm_idx, self.rm_scale = (idx, rm_scale) if rm_scale != 1.0 and len(idx) else (None, 1.0)

    def set_slow_synapses(self, pairs, tau: float):
        """Route the existing W edges pre -> post, for each (pre_idx, post_idx) in `pairs`, through a
        slow synapse (opt-in; W unchanged). Each presynaptic spike on those edges is delivered as an
        exponential with time constant tau (ms) instead of in one step; the total charge per spike is
        the same as on a fast edge. Returns (number of slow edges, their total |synapse count|)."""
        n = self.N
        wt = sp.load_npz(DATA_DIR / "W.npz").T.tocsr()                          # post x pre
        diag = lambda ix: sp.diags(np.isin(np.arange(n), ix).astype(np.float32))
        S = sum((diag(post) @ wt @ diag(pre)) for pre, post in pairs).tocsr()
        S.eliminate_zeros()
        csr = lambda m: torch.sparse_csr_tensor(
            torch.from_numpy(m.indptr).long(), torch.from_numpy(m.indices).long(),
            torch.from_numpy(m.data).float(), size=m.shape).to(self.dev)
        self.S_all = csr(S)
        if self.cidx is not None:
            sub = S[self.cidx.cpu().numpy()].tocsr()
            self.S_pos = csr(sub.multiply(sub > 0).tocsr())
            self.S_neg = csr((-sub.multiply(sub < 0)).tocsr())
        self.slow_tau = float(tau)
        self.x_slow = torch.zeros(n, device=self.dev)
        return S.nnz, float(np.abs(S).sum())

    def set_tau(self, idx, tau_ms):
        """Per-neuron membrane time constant (ms) for `idx` (opt-in; others keep params.tau).
        Applies to the current-based and conductance updates, not to two-compartment neurons."""
        if self.tau_vec is None:
            self.tau_vec = torch.full((self.N,), self.p.tau, device=self.dev)
        self.tau_vec[torch.as_tensor(np.asarray(idx), dtype=torch.long, device=self.dev)] = \
            torch.as_tensor(np.asarray(tau_ms, dtype=np.float32), device=self.dev)

    def apply_fitted_params(self, path, weights=True, taus=True, bias_mv=None, skip=("LPi12", "LPi14")):
        """Opt-in: per-type-pair strengths and per-type tau / bias from fruit-fly-brain's fitted-params.json
        (graded rate model fitted on MaleCNS; AbijahKaj/fruit-fly-brain, CC BY 4.0). Topology unchanged:
        an existing edge between two mapped types becomes  fitted sign x |synapses| x strength / median
        strength; other edges keep their value. Types match FlyWire by name, R1..R6 -> R1-6 (mean),
        TmY9 -> TmY9q(__perp); `skip` = same name, different naming scheme. tau: s -> ms (set_tau).
        bias_mv: if set, a constant current puts each fitted neuron's leak-only steady state at
        thr + bias_mv x bias (rate unit fires above 0 <-> LIF above threshold).
        Call before set_slow_synapses (that one reads W from disk)."""
        import json
        d = json.loads(Path(path).read_text())
        t = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
        ty = pd.Series(t["primary_type"].values, index=t["root_id"]).reindex(self.classification["root_id"]).fillna("").to_numpy(dtype=str)
        fw = set(ty) - set(skip)
        fw_of = lambda n: (["R1-6"] if n in {f"R{i}" for i in range(1, 7)} else ["TmY9q", "TmY9q__perp"] if n == "TmY9"
                           else [n] if n in fw else [])
        stats = {}
        if weights:
            agg = {}
            for p_ in d["pairs"]:
                for a in fw_of(p_["pre"]):
                    for b in fw_of(p_["post"]):
                        agg.setdefault((a, b), []).append((p_["strength"], p_["sign"]))
            med = float(np.median([p_["strength"] for p_ in d["pairs"]]))
            tid = {n: i for i, n in enumerate(sorted(set(ty)))}
            ti = np.array([tid[n] for n in ty])
            lut = np.full((len(tid), len(tid)), np.nan, np.float32)
            for (a, b), v in agg.items():
                lut[tid[a], tid[b]] = np.mean([s for s, _ in v]) / med * (np.sign(sum(g for _, g in v)) or v[0][1])
            W = sp.load_npz(DATA_DIR / "W.npz").tocoo()
            f = lut[ti[W.row], ti[W.col]]
            hit = ~np.isnan(f)
            data = W.data.astype(np.float32).copy()
            stats.update(pairs=len(agg), edges=int(hit.sum()), synapses=float(np.abs(data[hit]).sum()),
                         sign_flips=int((np.sign(data[hit]) != np.sign(f[hit])).sum()), median_strength=med)
            data[hit] = np.abs(data[hit]) * f[hit]
            wt = sp.csr_matrix((data, (W.row, W.col)), shape=W.shape).T.tocsr()
            self.WT = torch.sparse_csr_tensor(torch.from_numpy(wt.indptr).long(), torch.from_numpy(wt.indices).long(),
                                              torch.from_numpy(wt.data).float(), size=W.shape).to(self.dev)
            if self.cidx is not None:
                self._init_conductance(wt, self.cidx.cpu().numpy(), self.e_exc, self.e_inh)
        tv = {fwn: [] for fwn in fw}
        for n, v in d["types"].items():
            for fwn in fw_of(n):
                tv[fwn].append((1000 * v["tau"], v["bias"]))
        tv = {k: np.mean(v, 0) for k, v in tv.items() if v}
        ix = np.where(np.isin(ty, list(tv)))[0]
        stats.update(types=len(tv), neurons=len(ix))
        tau_ms = np.array([tv[n][0] for n in ty[ix]], np.float32)
        if taus:
            self.set_tau(ix, tau_ms)
        if bias_mv is not None:
            tau_ms = tau_ms if taus else np.full(len(ix), self.p.tau, np.float32)
            v_t = self.p.thr + bias_mv * np.array([tv[n][1] for n in ty[ix]], np.float32)
            self.i_bias = torch.zeros(self.N, device=self.dev)
            self.i_bias[torch.as_tensor(ix, device=self.dev)] = torch.as_tensor(
                (v_t - self.p.v_rest) * (1 - np.exp(-self.p.dt / tau_ms)), dtype=torch.float32, device=self.dev)
        return stats

    def set_loom_drive(self, k: float, types=("LPLC2", "LC4")):
        """Opt-in hybrid looming input: while self.loom_drive (0-1) > 0, every step adds
        k * loom_drive (mV) to all neurons of `types` (default LPLC2 and LC4). W is unchanged."""
        t = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
        ty = pd.Series(t["primary_type"].values, index=t["root_id"]).reindex(self.classification["root_id"]).values
        self.loom_idx = torch.as_tensor(np.where(np.isin(ty, list(types)))[0], device=self.dev)
        self.loom_k = float(k)

    def reset(self):
        self.v.fill_(self.p.v_rest)
        self.s.zero_()
        if self.slow_tau:
            self.x_slow.zero_()
        if self.cidx is not None and self.syn_tau:
            self.ge = torch.zeros(len(self.cidx), device=self.dev)
            self.gi = torch.zeros(len(self.cidx), device=self.dev)
        if self.adapt_idx is not None:
            self.a.zero_()
        if self.tc_idx is not None:
            self.vd.fill_(self.p.v_rest)

    def step(self, i_ext: torch.Tensor) -> torch.Tensor:
        p = self.p
        if self.loom_drive > 0 and self.loom_idx is not None:
            i_ext = i_ext.clone()
            i_ext[self.loom_idx] += self.loom_k * min(float(self.loom_drive), 1.0)
        if self.i_bias is not None:
            i_ext = i_ext + self.i_bias
        v_old = self.v
        syn = p.w_syn * (self.WT @ self.s)
        if self.slow_tau:                    # slow edges: swap their one-step pulse for the filtered trace
            self.x_slow = self.x_slow * np.exp(-p.dt / self.slow_tau) + self.s / self.slow_tau
            d_slow = self.x_slow - self.s
            syn = syn + p.w_syn * (self.S_all @ d_slow)
        tau = p.tau if self.tau_vec is None else self.tau_vec
        self.v = self.v + p.dt / tau * (p.v_rest - self.v) + syn + i_ext
        if self.rm_idx is not None:          # set_intrinsic: k x resistance -> leak / k, input x k
            r, k = self.rm_idx, self.rm_scale
            vr = v_old[r]
            self.v[r] = vr + p.dt / (p.tau * k) * (p.v_rest - vr) + k * (syn[r] + i_ext[r])
        ge = gi = None
        if self.cidx is not None:
            # exact (exponential) step of dv/dt = (v_rest-v)/tau + Ge(E_e-v) + Gi(E_i-v):
            # stays inside [E_inh, E_exc] for any conductance size
            ge = self.k_exc * (self.Gpos @ self.s)
            gi = self.k_inh * (self.Gneg @ self.s)
            if self.slow_tau:
                ge = (ge + self.k_exc * (self.S_pos @ d_slow)).clamp(min=0)
                gi = (gi + self.k_inh * (self.S_neg @ d_slow)).clamp(min=0)
            if self.syn_tau:
                tE, tI = self.syn_tau
                self.ge = self.ge * np.exp(-p.dt / tE) + ge / tE
                self.gi = self.gi * np.exp(-p.dt / tI) + gi / tI
                ge, gi = self.ge, self.gi
            tc = p.tau if self.tau_vec is None else self.tau_vec[self.cidx]
            g = 1.0 / tc + ge + gi
            v_inf = (p.v_rest / tc + ge * self.e_exc + gi * self.e_inh) / g
            vc = v_old[self.cidx]
            self.v[self.cidx] = v_inf + (vc - v_inf) * torch.exp(-g * p.dt) + i_ext[self.cidx]
        if self.tc_idx is not None:
            self._two_compartment_step(v_old, syn, ge, gi, i_ext)
        if self.adapt_idx is not None:
            self.v[self.adapt_idx] -= self.a
        self.s = (self.v >= (p.thr if self.thr_vec is None else self.thr_vec)).float()
        if self.silence_idx is not None:
            self.s[self.silence_idx] = 0.0
        if self.adapt_idx is not None:
            self.a = self.a * self.adapt_decay + self.adapt_mv * self.s[self.adapt_idx]
        self.v = torch.where(self.s > 0, torch.full_like(self.v, p.v_reset), self.v)
        return self.s

    def _two_compartment_step(self, v_old, syn, ge, gi, i_ext):
        p, tc = self.p, self.tc_idx
        vs, vd = v_old[tc], self.vd
        fs = self.soma_frac
        if ge is None:                       # current-based: synaptic kick split soma / dendrite
            vd = vd + (1 - fs) * syn[tc]
            vs = vs + fs * syn[tc]
        else:                                # conductance step on each compartment (exact)
            ge_t, gi_t = ge[self.tc_pos], gi[self.tc_pos]
            gs = ge_t + gi_t
            v_inf = (ge_t * self.e_exc + gi_t * self.e_inh) / gs.clamp(min=1e-12)
            relax = lambda v, f: torch.where(gs > 0, v_inf + (v - v_inf) * torch.exp(-f * gs * p.dt), v)
            vd = relax(vd, 1 - fs)
            vs = relax(vs, fs)
        # exact leak + coupling: the mean relaxes with 1/tau, the difference with 1/tau + 2 g_c
        m = (vs + vd) / 2
        d = vd - vs
        if self.tc_tau is None:
            m = p.v_rest + (m - p.v_rest) * np.exp(-p.dt / p.tau)
            d = d * np.exp(-(1.0 / p.tau + 2 * self.g_c) * p.dt)
        else:                                # set_intrinsic: per-neuron leak and resting potential
            m = self.tc_vrest + (m - self.tc_vrest) * torch.exp(-p.dt / self.tc_tau)
            d = d * torch.exp(-(1.0 / self.tc_tau + 2 * self.g_c) * p.dt)
        self.vd = m + d / 2
        self.v[tc] = m - d / 2 + i_ext[tc]

    def zero_current(self) -> torch.Tensor:
        return torch.zeros(self.N, device=self.dev)

    def snapshot(self, i_ext: torch.Tensor, n_steps: int | None = None,
                 warmup: int = 0) -> torch.Tensor:
        """Reset, optionally warm up, then return mean output firing rates."""
        n_steps = n_steps or self.p.snapshot_steps
        self.reset()
        for _ in range(warmup):
            self.step(i_ext)
        rates = torch.zeros(len(self.out_idx), device=self.dev)
        for _ in range(n_steps):
            rates += self.step(i_ext)[self.outT]
        return rates / n_steps

    def lr_rates(self, rates: torch.Tensor) -> tuple[float, float]:
        """Mean descending-neuron rate on the left and right side."""
        l = float(rates[self.out_left].mean()) if len(self.out_left) else 0.0
        r = float(rates[self.out_right].mean()) if len(self.out_right) else 0.0
        return l, r
