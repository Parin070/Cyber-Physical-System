"""
Channel module: Gilbert-Elliott two-state burst loss model with configurable
fixed delay and random jitter (in sample steps).

The Gilbert-Elliott model is a two-state Markov chain that models bursty
wireless packet loss. States:
    GOOD (state 0): reliable link, low per-step loss probability
    BAD  (state 1): poor link, high per-step loss probability

The state transition matrix P (row = from state, col = to state) is:
    P = [[p_GG, 1 - p_GG],
         [1 - p_BB, p_BB]]

where:
    p_GG = probability of staying in GOOD given currently GOOD
    p_BB = probability of staying in BAD given currently BAD

Per-step packet loss, given the current state:
    P_LOSS_G = prob(packet lost | state = GOOD)
    P_LOSS_B = prob(packet lost | state = BAD)

The long-run average loss probability is:
    p_avg = π_G * P_LOSS_G + π_B * P_LOSS_B
where π_G and π_B are the stationary distribution of the Markov chain:
    π_G = p_BB / (p_GB + p_BB)
    π_B = p_GB / (p_GB + p_BB)
with p_GB = 1 - p_GG (Good -> Bad transition prob).

To achieve a target average loss p_target, channel.py provides
set_target_average_loss(p_target) which computes the required p_GB
given fixed P_LOSS_G, P_LOSS_B, and a default p_BB.

Fixed delay and jitter:
    - FIXED_DELAY_STEPS: deterministic lag in sample steps added to every
      packet's journey. A packet sent at time t arrives at the controller
      at time t + FIXED_DELAY_STEPS (before jitter).
    - JITTER_SIGMA_STEPS: standard deviation of Gaussian jitter, in sample
      steps. Actual jitter per packet = round(max(0, N(0, JITTER_SIGMA_STEPS))).
      Jitter is added on top of the fixed delay.

Example: FIXED_DELAY_STEPS=2, JITTER_SIGMA_STEPS=1.0
    A packet may arrive after 2+0=2 steps or 2+1=3 steps, depending on
    the jitter draw per packet.
"""

import numpy as np
from typing import Tuple, List, Optional
from config import P_LOSS_G, P_LOSS_B, P_BB, INITIAL_CHANNEL_STATE

# Alias config's P_BB as DEFAULT_P_BB for backward compatibility
DEFAULT_P_BB: float = P_BB


# ---------------------------------------------------------------------------
# Gilbert-Elliott channel class
# ---------------------------------------------------------------------------

class GilbertEllottChannel:
    """
    Gilbert-Elliott two-state burst loss channel.

    Models a wireless link with two states (Good/Bad) and bursty packet loss.
    The channel state evolves as a discrete-time Markov chain each sample step.
    Packet loss is applied per-step, given the current state.

    Attributes:
        state: current channel state (0 = GOOD, 1 = BAD)
        p_GG: probability of staying GOOD given currently GOOD
        p_BB: probability of staying BAD given currently BAD
        p_GB: probability of transitioning GOOD → BAD (1 - p_GG)
        p_BG: probability of transitioning BAD → GOOD (1 - p_BB)
        P_loss_G: per-step loss prob in GOOD state
        P_loss_B: per-step loss prob in BAD state
    """

    def __init__(
        self,
        p_GG: float | None = None,
        p_BB: float | None = None,
        *,
        P_loss_G: float = P_LOSS_G,
        P_loss_B: float = P_LOSS_B,
        initial_state: int = 0,  # 0 = GOOD, 1 = BAD
    ):
        """
        Initialize the Gilbert-Elliott channel.

        Args:
            p_GG: Good→Good transition probability. If None, computed later
                  via set_target_average_loss().
            p_BB: Bad→Bad transition probability. Defaults to DEFAULT_P_BB (0.8).
            P_loss_G: per-step loss prob in GOOD state (overrides module default).
            P_loss_B: per-step loss prob in BAD state (overrides module default).
            initial_state: starting channel state (0=GOOD, 1=BAD).
        """
        # Per-state loss probs
        self.P_loss_G = float(P_loss_G)
        self.P_loss_B = float(P_loss_B)

        # Set p_BB; default if not provided
        self.p_BB = float(p_BB) if p_BB is not None else float(DEFAULT_P_BB)

        # p_GG and p_GB: if p_GG is provided, compute p_GB = 1 - p_GG.
        # If p_GG is None, we leave p_GB uninit and it will be set by
        # set_target_average_loss().
        if p_GG is not None:
            self.p_GG = float(p_GG)
            self.p_GB = 1.0 - self.p_GG
        else:
            self.p_GG = None  # to be computed
            self.p_GB = None

        # Initial state
        self.initial_state = int(initial_state)
        self.state = int(initial_state)  # 0 = GOOD, 1 = BAD

        # In-flight packets for delay/jitter simulation: (arrival_step, gen_step)
        self._in_flight: list[tuple[int, int]] = []
        self._newest_received_step: int = -1

        # For tracking
        self.history_state: list[int] = []
        self.history_lost: list[bool] = []
        self.history_delivered_step: list[int | None] = []

    def reset(self) -> None:
        """Reset channel Markov state, packet buffer, and histories."""
        self.state = self.initial_state
        self._in_flight = []
        self._newest_received_step = -1
        self.history_state = []
        self.history_lost = []
        self.history_delivered_step = []

    # -------------------------------------------------------------------
    # Stationary distribution helpers
    # -------------------------------------------------------------------

    @staticmethod
    def _stationary_pi(p_GB: float, p_BB: float) -> Tuple[float, float]:
        """
        Compute the stationary distribution of the 2-state Markov chain.

        States: 0 = GOOD, 1 = BAD
        Transition matrix:
            [[p_GG, 1-p_GG]] = [[1-p_GB, p_GB]]
            [[1-p_BB, p_BB]]

        Stationary probabilities π = [π_G, π_B] satisfy π @ P = π,
        i.e. π_G = π_G * p_GG + π_B * (1 - p_BB)
                 π_B = π_G * p_GB + π_B * p_BB
        with π_G + π_B = 1.

        Solving:
            π_B * (1 - p_BB) = π_G * p_GB
            π_G + π_B = 1
        => π_B = π_G * p_GB / (1 - p_BB)
        => π_G + π_G * p_GB / (1 - p_BB) = 1
        => π_G * (1 + p_GB / (1 - p_BB)) = 1
        => π_G = (1 - p_BB) / (1 - p_BB + p_GB)
        => π_B = 1 - π_G = p_GB / (1 - p_BB + p_GB)

        Returns:
            (π_G, π_B): stationary probabilities
        """
        denom = 1.0 - p_BB + p_GB
        if abs(denom) < 1e-12:
            # Degenerate: return uniform or handle
            return 0.5, 0.5
        pi_G = (1.0 - p_BB) / denom
        pi_B = p_GB / denom
        return float(pi_G), float(pi_B)

    # ---------------------------------------------------------------------------
    # Target average loss solver
    # ---------------------------------------------------------------------------

    @staticmethod
    def set_target_average_loss(
        p_target: float,
        *,
        P_loss_G: float = P_LOSS_G,
        P_loss_B: float = P_LOSS_B,
        p_BB: float = DEFAULT_P_BB,
    ) -> float:
        """
        Compute the Good→Bad transition probability (p_GB) required to achieve
        a target average packet loss probability p_target.

        The average loss is: p_avg = π_G * P_loss_G + π_B * P_loss_B
        where π_G, π_B are the stationary distribution of the Markov chain
        with transition probs p_GB (Good→Bad) and p_BB (Bad→Bad).

        Rearranging for p_GB given p_target:
            π_B = (p_target - π_G * P_loss_G) / P_loss_B
        and π_B = p_GB / (p_GB + π_G's denominator)...
        Let's derive cleanly:

        π_G = (1 - p_BB) / (1 - p_BB + p_GB)
        π_B = p_GB / (1 - p_BB + p_GB)

        p_target = π_G * P_loss_G + π_B * P_loss_B

        Substitute π_G, π_B:
            p_target = [(1 - p_BB) * P_loss_G + p_GB * P_loss_B] / (1 - p_BB + p_GB)

        Solve for p_GB:
            p_target * (1 - p_BB + p_GB) = (1 - p_BB) * P_loss_G + p_GB * P_loss_B
            p_target * (1 - p_BB) + p_target * p_GB = (1 - p_BB) * P_loss_G + p_GB * P_loss_B
            p_target * p_GB - p_GB * P_loss_B = (1 - p_BB) * P_loss_G - p_target * (1 - p_BB)
            p_GB * (p_target - P_loss_B) = (1 - p_BB) * (P_loss_G - p_target)
            p_GB = (1 - p_BB) * (P_loss_G - p_target) / (p_target - P_loss_B)

        Wait, let me re-derive more carefully.

        p_target = π_G * P_loss_G + π_B * P_loss_B
        with π_G + π_B = 1, π_G = 1 - π_B

        p_target = (1 - π_B) * P_loss_G + π_B * P_loss_B
                = P_loss_G + π_B * (P_loss_B - P_loss_G)

        => π_B = (p_target - P_loss_G) / (P_loss_B - P_loss_G)

        And π_B = p_GB / (1 - p_BB + p_GB)  [from stationary dist derivation]

        So: p_GB / (1 - p_BB + p_GB) = (p_target - P_loss_G) / (P_loss_B - P_loss_G)

        Let q = (p_target - P_loss_G) / (P_loss_B - P_loss_G)  (this is π_B)

        Then: p_GB = q * (1 - p_BB + p_GB)
        => p_GB = q * (1 - p_BB) + q * p_GB
        => p_GB - q * p_GB = q * (1 - p_BB)
        => p_GB * (1 - q) = q * (1 - p_BB)
        => p_GB = q * (1 - p_BB) / (1 - q)

        Provided q ∈ (0, 1). If q ≤ 0, set p_GB = 0 (no Good→Bad transitions needed;
        loss is already low enough). If q ≥ 1, set p_GB very large (effectively always
        switch to Bad; loss exceeds target).

        Args:
            p_target: target average packet loss probability (fraction 0 to 1).
            P_loss_G: per-step loss in GOOD state.
            P_loss_B: per-step loss in BAD state.
            p_BB: Bad→Bad transition probability.

        Returns:
            p_GB: Good→Bad transition probability to achieve p_target.
                  Returns 0 if target is trivially achievable (q <= 0).
                  Returns 1 if target is trivially unachievable (q >= 1).
        """
        # Edge cases
        if p_target <= 0.0:
            return 0.0
        if p_target >= 1.0:
            return 1.0

        # Compute π_B (stationary Bad probability) that would give p_target
        # if it were directly the average: p_target = π_B * P_loss_B + (1-π_B) * P_loss_G
        # => π_B = (p_target - P_loss_G) / (P_loss_B - P_loss_G)
        # But π_B must also equal p_GB / (1 - p_BB + p_GB) from the Markov chain.

        # Avoid division by zero if P_loss_B == P_loss_G
        if abs(P_loss_B - P_loss_G) < 1e-12:
            # Equal per-state losses: average is just that value regardless of state probs
            if abs(p_target - P_loss_G) < 1e-12:
                return p_BB  # any p_GB works; return default
            else:
                return 0.0  # impossible to hit different target

        pi_B_from_target = (p_target - P_loss_G) / (P_loss_B - P_loss_G)

        # Clamp pi_B_from_target to [0, 1] — it may slightly exceed due to float issues
        pi_B_from_target = max(0.0, min(1.0, pi_B_from_target))

        # Now solve p_GB from: pi_B = p_GB / (1 - p_BB + p_GB)
        # => p_GB = pi_B * (1 - p_BB) / (1 - pi_B)
        # But this requires pi_B < 1. If pi_B == 1, then p_GB → ∞ (effectively always Bad).

        if abs(1.0 - pi_B_from_target) < 1e-12:
            # pi_B ≈ 1: the target loss is essentially achieved with the channel
            # stuck in Bad state. Return p_GB = 1 (always switch to Bad).
            return 1.0

        p_GB = pi_B_from_target * (1.0 - p_BB) / (1.0 - pi_B_from_target)

        # Clamp to [0, 1] for valid probability
        p_GB = max(0.0, min(1.0, p_GB))

        return float(p_GB)

    # ---------------------------------------------------------------------------
    # State transition
    # ---------------------------------------------------------------------------

    def update_state(self, rng: np.random.Generator | None = None) -> int:
        """
        Advance the Markov chain one step, updating the channel state.

        The state transition is:
            If current state = GOOD (0):
                stay GOOD with prob p_GG, switch to BAD with prob p_GB = 1 - p_GG
            If current state = BAD (1):
                stay BAD with prob p_BB, switch to GOOD with prob 1 - p_BB = p_BG

        Args:
            rng: optional NumPy Generator for isolated random sampling.

        Returns:
            new channel state (0 = GOOD, 1 = BAD)
        """
        rand_fn = rng.random if rng is not None else np.random.random

        if self.p_GG is not None:
            # p_GG explicitly set; use it directly
            p_stay = self.p_GG  # prob stay GOOD
            p_switch = 1.0 - p_stay  # prob GOOD → BAD
        else:
            # p_GB should have been set by set_target_average_loss()
            # We need p_GG = 1 - p_GB for the GOOD state transition
            if self.p_GB is None:
                raise RuntimeError(
                    "p_GG and p_GB not set. Call set_target_average_loss() first."
                )
            p_switch = self.p_GB  # prob GOOD → BAD
            p_stay = 1.0 - p_switch  # prob stay GOOD

        # Determine next state based on current state
        if self.state == 0:  # currently GOOD
            r = rand_fn()
            if r < p_stay:
                self.state = 0
            else:
                self.state = 1
        elif self.state == 1:  # currently BAD
            r = rand_fn()
            if r < self.p_BB:
                self.state = 1
            else:
                self.state = 0

        # Track history
        self.history_state.append(self.state)

        return self.state

    # ---------------------------------------------------------------------------
    # Packet loss generation
    # ---------------------------------------------------------------------------

    def generate_packet_loss(self, rng: np.random.Generator | None = None) -> bool:
        """
        Determine whether a packet is lost in the current step, given the
        current channel state.

        Loss prob depends on state:
            If state = GOOD: prob(loss) = P_loss_G
            If state = BAD:  prob(loss) = P_loss_B

        Also appends the loss result to history for debugging/analysis.

        Args:
            rng: optional NumPy Generator for isolated random sampling.

        Returns:
            True if packet is lost (dropped), False if packet arrives successfully.
        """
        rand_fn = rng.random if rng is not None else np.random.random
        if self.state == 0:  # GOOD
            lose = rand_fn() < self.P_loss_G
        else:  # BAD
            lose = rand_fn() < self.P_loss_B

        self.history_lost.append(lose)
        return bool(lose)

    # ---------------------------------------------------------------------------
    # Delay and jitter application
    # ---------------------------------------------------------------------------

    def apply_delay_jitter(
        self,
        packet_generation_step: int,
        fixed_delay_steps: int = 0,
        jitter_sigma_steps: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> int:
        """
        Compute the arrival step of a packet, given its generation step,
        fixed delay, and random jitter in whole steps.

        The packet arrives at step:
            arrival = packet_generation_step + fixed_delay_steps + jitter

        where jitter is a non-negative integer drawn from
        max(0, round(N(0, jitter_sigma_steps))).

        Args:
            packet_generation_step: the simulation step number when the
                sensor generated/sent the packet (0-indexed).
            fixed_delay_steps: deterministic delay in sample steps (>0 adds lag).
                Default 0 means no extra delay beyond normal flow.
            jitter_sigma_steps: std dev of Gaussian jitter in sample steps.
                If 0.0, no jitter is added (deterministic delay only).
            rng: optional NumPy Generator for isolated random sampling.

        Returns:
            The simulation step number when the packet arrives at the controller.
        """
        # Sample jitter from Gaussian, truncate at 0, round to whole steps
        if jitter_sigma_steps > 0.0:
            normal_fn = rng.normal if rng is not None else np.random.normal
            jitter_raw = normal_fn(0.0, jitter_sigma_steps)
            jitter = int(max(0.0, round(jitter_raw)))
        else:
            jitter = 0

        arrival_step = packet_generation_step + fixed_delay_steps + jitter
        return int(arrival_step)

    # ---------------------------------------------------------------------------
    # Convenience: full step with loss + state update + delay/jitter delivery
    # ---------------------------------------------------------------------------

    def step(
        self,
        fixed_delay_steps: int = 0,
        jitter_sigma_steps: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> Tuple[bool, int]:
        """
        Advance the channel one simulation step: update Markov state, then
        determine whether the packet transmitted at this step is lost.

        Args:
            fixed_delay_steps: unused here (kept for API compatibility).
            jitter_sigma_steps: unused here (kept for API compatibility).
            rng: optional NumPy Generator for isolated random sampling.

        Returns:
            (lost, current_state) tuple:
                lost: bool, True if packet was lost this step.
                current_state: the channel state after transition (0=GOOD, 1=BAD).
        """
        self.update_state(rng=rng)
        lost = self.generate_packet_loss(rng=rng)
        return lost, self.state

    def transmit(
        self,
        step_index: int,
        fixed_delay_steps: int = 0,
        jitter_sigma_steps: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> tuple[bool, int | None]:
        """
        Simulate sending a packet at step_index and receiving at step_index.

        1. Advances the Gilbert-Elliott state and draws packet loss.
        2. If not lost, schedules packet arrival at
           step_index + fixed_delay_steps + jitter (whole steps).
        3. Delivers the newest packet arriving at or before step_index, while
           discarding any out-of-order packets older than or equal to the
           newest packet already received.

        Args:
            step_index: current simulation step index (0-indexed).
            fixed_delay_steps: deterministic link delay in whole steps.
            jitter_sigma_steps: Gaussian jitter std dev in whole steps.
            rng: optional NumPy Generator for reproducible sampling.

        Returns:
            (arrived, delivered_gen_step):
                arrived: True if a fresh (non-stale) packet arrived this step.
                delivered_gen_step: generation step index of the delivered packet,
                    or None if no fresh packet arrived this step.
        """
        lost, _ = self.step(rng=rng)

        if not lost:
            arrival_step = self.apply_delay_jitter(
                packet_generation_step=step_index,
                fixed_delay_steps=fixed_delay_steps,
                jitter_sigma_steps=jitter_sigma_steps,
                rng=rng,
            )
            self._in_flight.append((arrival_step, step_index))

        # Collect packets whose arrival_step <= step_index
        arriving = [pkt for pkt in self._in_flight if pkt[0] <= step_index]
        self._in_flight = [pkt for pkt in self._in_flight if pkt[0] > step_index]

        # Discard out-of-order packets older than the newest received so far
        valid = [gen_step for (_, gen_step) in arriving if gen_step > self._newest_received_step]
        if valid:
            newest = max(valid)
            self._newest_received_step = newest
            self.history_delivered_step.append(newest)
            return True, newest

        self.history_delivered_step.append(None)
        return False, None

    # ---------------------------------------------------------------------------
    # Full pattern generation for n steps
    # ---------------------------------------------------------------------------

    def generate_loss_pattern(
        self,
        n_steps: int,
        *,
        fixed_delay_steps: int = 0,
        jitter_sigma_steps: float = 0.0,
        record_arrival_steps: bool = False,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """
        Generate a packet loss pattern for a given number of simulation steps.

        For each step i (0 to n_steps-1):
            1. Update channel Markov state
            2. Determine if packet is lost
            3. Optionally compute arrival step of this packet

        Args:
            n_steps: number of simulation steps to generate.
            fixed_delay_steps: deterministic delay in sample steps. Default 0.
            jitter_sigma_steps: Gaussian jitter std dev in sample steps. Default 0.
            record_arrival_steps: if True, record arrival step for each packet.
            rng: optional NumPy Generator.

        Returns:
            dict with keys "states", "lost", and optionally "arrival_steps".
        """
        states = []
        lost_list = []
        arrival_steps = [] if record_arrival_steps else None

        for step_idx in range(n_steps):
            lost, state = self.step(rng=rng)
            states.append(state)
            lost_list.append(lost)

            if record_arrival_steps and arrival_steps is not None:
                arr = self.apply_delay_jitter(
                    packet_generation_step=step_idx,
                    fixed_delay_steps=fixed_delay_steps,
                    jitter_sigma_steps=jitter_sigma_steps,
                    rng=rng,
                )
                arrival_steps.append(arr)

        result: dict = {
            "states": states,
            "lost": lost_list,
        }
        if record_arrival_steps:
            result["arrival_steps"] = arrival_steps

        return result


# ---------------------------------------------------------------------------
# Convenience function: quick loss pattern generation with target average loss
# ---------------------------------------------------------------------------

def generate_pattern_for_loss(
    n_steps: int,
    target_average_loss: float,
    *,
    p_BB: float = DEFAULT_P_BB,
    P_loss_G: float = P_LOSS_G,
    P_loss_B: float = P_LOSS_B,
    initial_state: int = INITIAL_CHANNEL_STATE,
    fixed_delay_steps: int = 0,
    jitter_sigma_steps: float = 0.0,
    seed: int | None = None,
) -> dict:
    """
    Generate a loss pattern for n_steps that approximately achieves a target
    average packet loss probability.

    Args:
        n_steps: number of simulation steps.
        target_average_loss: desired average loss probability (0 to 1).
        p_BB: Bad→Bad transition probability (controls burstiness).
        P_loss_G: per-step loss in GOOD state.
        P_loss_B: per-step loss in BAD state.
        initial_state: starting channel state (0=GOOD, 1=BAD).
        fixed_delay_steps: deterministic delay in sample steps. Default 0.
        jitter_sigma_steps: Gaussian jitter std dev in sample steps. Default 0.
        seed: random seed for reproducibility.

    Returns:
        dict with keys "states" and "lost" as per generate_loss_pattern().
    """
    rng = np.random.default_rng(seed) if seed is not None else None

    # Compute p_GB (Good→Bad) to achieve target average loss
    p_GB = GilbertEllottChannel.set_target_average_loss(
        target_average_loss,
        P_loss_G=P_loss_G,
        P_loss_B=P_loss_B,
        p_BB=p_BB,
    )

    p_GG = 1.0 - p_GB

    chan = GilbertEllottChannel(
        p_GG=p_GG,
        p_BB=p_BB,
        P_loss_G=P_loss_G,
        P_loss_B=P_loss_B,
        initial_state=initial_state,
    )

    pattern = chan.generate_loss_pattern(
        n_steps=n_steps,
        fixed_delay_steps=fixed_delay_steps,
        jitter_sigma_steps=jitter_sigma_steps,
        record_arrival_steps=False,
        rng=rng,
    )

    return pattern


# Alias with standard spelling while preserving GilbertEllottChannel
GilbertElliottChannel = GilbertEllottChannel