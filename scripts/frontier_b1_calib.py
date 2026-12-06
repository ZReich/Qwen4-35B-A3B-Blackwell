#!/usr/bin/env python3
"""
Deterministic, eval-disjoint calibration corpus (>= 20K tokens) for Batch 1
PLE Zipfian tiering (FR-B1-Q01, FR-B1-S17, ZOMBIE-6).

Strictly disjoint from EVAL_ITEMS (math_mod, math_poly, code_lru, code_topo,
needle_1k) and long_needle prompts.
"""
from __future__ import annotations

from typing import Any

FORBIDDEN_EVAL_SUBSTRINGS = (
    "7^2026",
    "2401 == 1",
    "x^2 + y^2 = 58",
    "LRUCache",
    "OrderedDict",
    "lex_topo",
    "QWEN4-KEY-88412-ZULU",
    "Telemetry #",
    "CRITICAL RECORD:",
)

_PROSE_PARAGRAPHS = [
    (
        "Modern distributed consensus protocols separate leader election from log replication "
        "so that transient network partitions do not corrupt committed state machines. "
        "When a follower misses heartbeats beyond its randomized election timeout, it increments "
        "the current term, votes for itself, and solicits votes from peers that carry at least "
        "as up-to-date a suffix index."
    ),
    (
        "In compiler design, static single assignment form simplifies dead-code elimination, "
        "global value numbering, and register allocation by ensuring every virtual variable "
        "has exactly one definition site. Phi nodes inserted at dominance frontiers reconcile "
        "control-flow merges without introducing mutable stack slots."
    ),
    (
        "Oceanic thermohaline circulation transports heat from equatorial latitudes toward the "
        "polar basins over centuries. Dense cold water sinks in the North Atlantic and spreads "
        "along abyssal plains before gradually upwelling in the Pacific and Indian oceans."
    ),
    (
        "Photolithography at extreme ultraviolet wavelengths relies on multi-layer Bragg mirrors "
        "made of alternating molybdenum and silicon films, because refractive glass lenses absorb "
        "13.5 nanometer photons within micrometers. Vacuum chambers prevent atmospheric attenuation "
        "between the laser-produced tin plasma source and the silicon wafer stage."
    ),
    (
        "Financial clearinghouses net multilateral exposures at the end of each settlement cycle "
        "to reduce collateral requirements while preserving default waterfalls. Initial margin "
        "covers potential future price swings over a close-out horizon, whereas variation margin "
        "settles daily mark-to-market movements in cash."
    ),
    (
        "Acoustic metamaterials achieve negative effective bulk modulus or mass density near local "
        "resonances, enabling sub-wavelength sound attenuation and wavefront steering. By tuning "
        "Helmholtz cavities and elastic membranes, engineers suppress low-frequency cabin noise "
        "without bulky porous foam."
    ),
    (
        "Relational query optimizers estimate intermediate cardinalities using histograms, "
        "HyperLogLog distinct counts, and join selectivity assumptions. When correlated predicates "
        "invalidate independence models, adaptive execution engines re-plan hash joins mid-flight "
        "based on observed partition sizes."
    ),
    (
        "Cellular respiration oxidizes pyruvate inside the mitochondrial matrix via the citric acid "
        "cycle, generating NADH and FADH2 that feed electrons into the inner-membrane respiratory "
        "chain. Proton gradients across the cristae drive rotary ATP synthase turbines."
    ),
    (
        "High-voltage direct current transmission lines connect offshore wind farms to mainland "
        "substations with lower reactive losses than alternating current cables over distances "
        "exceeding eighty kilometers. Modular multilevel converters synthesize smooth waveforms "
        "with minimal harmonic filtering."
    ),
    (
        "Archival bookbinding restores brittle rag paper by washing acidic degradation products in "
        "deionized calcium bicarbonate baths, mending tears with translucent Japanese kozo tissue, "
        "and sewing signatures onto linen tapes using archival wheat starch paste."
    ),
]

_CODE_MODULES = [
    (
        "package ringbuf\n\n"
        "type Ring struct {\n"
        "    buf  []byte\n"
        "    head int\n"
        "    tail int\n"
        "    full bool\n"
        "}\n\n"
        "func New(size int) *Ring { return &Ring{buf: make([]byte, size)} }\n"
        "func (r *Ring) Write(p []byte) int {\n"
        "    written := 0\n"
        "    for _, b := range p {\n"
        "        r.buf[r.head] = b\n"
        "        if r.full { r.tail = (r.tail + 1) % len(r.buf) }\n"
        "        r.head = (r.head + 1) % len(r.buf)\n"
        "        r.full = r.head == r.tail\n"
        "        written++\n"
        "    }\n"
        "    return written\n"
        "}\n"
    ),
    (
        "pub struct TokenBucket {\n"
        "    capacity: f64,\n"
        "    tokens: f64,\n"
        "    refill_per_sec: f64,\n"
        "    last_ns: u64,\n"
        "}\n\n"
        "impl TokenBucket {\n"
        "    pub fn allow(&mut self, now_ns: u64, cost: f64) -> bool {\n"
        "        let dt = now_ns.saturating_sub(self.last_ns) as f64 * 1e-9;\n"
        "        self.tokens = (self.tokens + dt * self.refill_per_sec).min(self.capacity);\n"
        "        self.last_ns = now_ns;\n"
        "        if self.tokens >= cost { self.tokens -= cost; true } else { false }\n"
        "    }\n"
        "}\n"
    ),
    (
        "SELECT d.department_name,\n"
        "       COUNT(e.employee_id) AS headcount,\n"
        "       ROUND(AVG(e.annual_salary), 2) AS mean_salary,\n"
        "       PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY e.annual_salary) AS median_salary\n"
        "FROM departments d\n"
        "LEFT JOIN employees e ON e.department_id = d.department_id AND e.active = TRUE\n"
        "GROUP BY d.department_name\n"
        "HAVING COUNT(e.employee_id) >= 5\n"
        "ORDER BY mean_salary DESC;\n"
    ),
    (
        "export interface RetryPolicy {\n"
        "  readonly maxAttempts: number;\n"
        "  readonly baseDelayMs: number;\n"
        "  readonly jitterFraction: number;\n"
        "}\n\n"
        "export function computeBackoffMs(attempt: number, policy: RetryPolicy, rand: () => number): number {\n"
        "  const exp = Math.min(attempt, 10);\n"
        "  const raw = policy.baseDelayMs * Math.pow(2, exp);\n"
        "  const jitter = raw * policy.jitterFraction * (2 * rand() - 1);\n"
        "  return Math.max(10, Math.round(raw + jitter));\n"
        "}\n"
    ),
    (
        "def trapezoidal_integrate(xs: list[float], ys: list[float]) -> float:\n"
        "    if len(xs) != len(ys) or len(xs) < 2:\n"
        "        raise ValueError('Mismatched or insufficient sample points')\n"
        "    area = 0.0\n"
        "    for idx in range(1, len(xs)):\n"
        "        width = xs[idx] - xs[idx - 1]\n"
        "        area += 0.5 * width * (ys[idx] + ys[idx - 1])\n"
        "    return area\n"
    ),
]

_DOMAINS = [
    ("astronomy", "spectroscopy", "parsec", "nebula", "luminosity"),
    ("metallurgy", "annealing", "austenite", "grain", "ductility"),
    ("botany", "photosynthesis", "stomata", "xylem", "chloroplast"),
    ("acoustics", "reverberation", "decibel", "harmonic", "diffraction"),
    ("cartography", "meridian", "projection", "geodesic", "contour"),
    ("robotics", "kinematics", "actuator", "jacobian", "trajectory"),
    ("hydrology", "aquifer", "watershed", "permeability", "runoff"),
    ("linguistics", "morphology", "phoneme", "syntax", "lexicon"),
    ("optics", "refraction", "birefringence", "aperture", "collimator"),
    ("geology", "sediment", "subduction", "basalt", "stratigraphy"),
    ("cryptography", "elliptic", "nonce", "digest", "handshake"),
    ("thermo", "enthalpy", "entropy", "adiabatic", "carnot"),
]

_VERBS = ["measures", "calibrates", "transforms", "stabilizes", "records", "estimates", "evaluates", "couples"]
_ADJS = ["adaptive", "isotropic", "transient", "stationary", "recursive", "compact", "bounded", "coherent"]
_MODULES = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "gamma", "helix", "ion", "joule"]


def build_disjoint_calib_corpus(tok: Any, min_tokens: int = 20480) -> list[int]:
    """Generate >= min_tokens token IDs from diverse synthetic prose/code/logs."""
    chunks: list[str] = []
    chunks.extend(_PROSE_PARAGRAPHS)
    chunks.extend(_CODE_MODULES)

    # Generate varied multi-domain sentences, dialogues, JSON records, and code blocks
    for step in range(720):
        dom, t1, t2, t3, t4 = _DOMAINS[step % len(_DOMAINS)]
        verb = _VERBS[(step * 3) % len(_VERBS)]
        adj = _ADJS[(step * 5 + 1) % len(_ADJS)]
        mod = _MODULES[(step * 7 + 2) % len(_MODULES)]
        val_a = 17 + (step * 13) % 89
        val_b = round(0.15 + ((step * 29) % 73) / 100.0, 2)
        if step % 4 == 0:
            chunks.append(
                f"Section {step + 1} ({dom}): An {adj} {t1} pipeline {verb} {t2} gradients "
                f"across {val_a} intervals while constraining {t3} drift below {val_b} via {t4} feedback."
            )
        elif step % 4 == 1:
            chunks.append(
                f"User: How does module `{mod}_ctrl` handle {t2} bursts in {dom}?\n"
                f"Assistant: It applies {adj} {t1} damping (threshold={val_a}, gain={val_b}) "
                f"and logs {t3} checkpoints before committing {t4} updates."
            )
        elif step % 4 == 2:
            chunks.append(
                f'{{"service": "{mod}-{dom}", "epoch": {step}, "metric": "{t1}_{t4}", '
                f'"samples": {val_a * 4}, "ratio": {val_b}, "status": "verified"}}'
            )
        else:
            chunks.append(
                f"def eval_{mod}_{step % 19}(vec_len={val_a}, scale={val_b}):\n"
                f"    acc = sum((idx * scale) % 7.0 for idx in range(vec_len))\n"
                f"    return acc / max(1, vec_len)  # {dom} {t2} check"
            )

    text = "\n\n".join(chunks)
    for bad in FORBIDDEN_EVAL_SUBSTRINGS:
        assert bad not in text, f"Leakage detected in calibration corpus: {bad!r}"

    ids = tok.encode(text, add_special_tokens=True)
    if len(ids) < min_tokens:
        raise RuntimeError(f"Calibration corpus too short: {len(ids)} < {min_tokens}")
    return ids[: max(min_tokens, 22000)] if len(ids) > 26000 else ids
