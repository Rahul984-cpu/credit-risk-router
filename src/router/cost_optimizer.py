import numpy as np


def compute_business_loss_per_1k(
    y_true: np.ndarray,
    decisions: np.ndarray,
    used_tier3: np.ndarray,
    sent_to_human: np.ndarray,
    c_fn: float = 2500.0,
    c_fp: float = 350.0,
    c_tier3: float = 0.005,
    c_human: float = 15.0,
) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0

    auto_mask = ~sent_to_human
    n_fn = float(np.sum(auto_mask & (y_true == 1) & (decisions == 0)))
    n_fp = float(np.sum(auto_mask & (y_true == 0) & (decisions == 1)))
    n_tier3 = float(np.sum(used_tier3))
    n_manual = float(np.sum(sent_to_human))

    total_cost = c_fn * n_fn + c_fp * n_fp + c_tier3 * n_tier3 + c_human * n_manual
    return (total_cost / n) * 1000.0


def apply_cascade_routing(
    p_tier1: np.ndarray,
    p_fused: np.ndarray,
    tau_low: float,
    tau_high: float,
    tau_decision: float,
    delta_abstain: float = 0.0,
) -> dict:
    p1 = np.asarray(p_tier1, dtype=np.float64)
    pf = np.asarray(p_fused, dtype=np.float64)

    escalated = (p1 > tau_low) & (p1 < tau_high)
    final_prob = np.where(escalated, pf, p1)

    abstain = escalated & (np.abs(final_prob - tau_decision) < delta_abstain)
    decline = np.where(escalated, final_prob >= tau_decision, p1 >= tau_high)
    decline = decline.astype(int)

    return {
        "final_prob": final_prob,
        "decline": decline,
        "escalated": escalated,
        "abstain": abstain,
    }


def optimize_router_thresholds(
    y_val: np.ndarray,
    p1_val: np.ndarray,
    pfused_val: np.ndarray,
    c_fn: float = 2500.0,
    c_fp: float = 350.0,
    c_tier3: float = 0.005,
    c_human: float = 15.0,
    target_escalation_max: float = 0.25,
) -> dict:
    tau_decision = c_fp / (c_fn + c_fp)
    best_cost = float("inf")
    best_params = {
        "tau_low": 0.08,
        "tau_high": 0.22,
        "tau_decision": round(tau_decision, 4),
        "delta_abstain": 0.015,
    }

    low_grid = np.linspace(0.04, 0.14, 11)
    high_grid = np.linspace(0.16, 0.40, 13)
    delta_grid = [0.0, 0.01, 0.02, 0.03]

    for low in low_grid:
        for high in high_grid:
            if high <= low + 0.03:
                continue
            esc_rate = float(np.mean((p1_val > low) & (p1_val < high)))
            if esc_rate > target_escalation_max or esc_rate < 0.08:
                continue
            for delta in delta_grid:
                routed = apply_cascade_routing(p1_val, pfused_val, float(low), float(high), tau_decision, delta)
                cost = compute_business_loss_per_1k(
                    y_val,
                    routed["decline"],
                    routed["escalated"],
                    routed["abstain"],
                    c_fn=c_fn,
                    c_fp=c_fp,
                    c_tier3=c_tier3,
                    c_human=c_human,
                )
                if cost < best_cost:
                    best_cost = cost
                    best_params = {
                        "tau_low": round(float(low), 4),
                        "tau_high": round(float(high), 4),
                        "tau_decision": round(float(tau_decision), 4),
                        "delta_abstain": round(float(delta), 4),
                        "val_escalation_rate": round(esc_rate, 4),
                        "val_cost_per_1k": round(cost, 2),
                    }

    return best_params
