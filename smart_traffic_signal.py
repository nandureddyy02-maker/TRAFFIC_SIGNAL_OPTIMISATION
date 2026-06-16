"""
Smart Traffic Signal Optimization System
Using Rule-Based Logic for a Four-Way Intersection
Author  : Smart Systems Project
Version : 1.0
Python  : 3.11+
"""

import random
import time
import csv
import os
import statistics
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")          # non-interactive backend – saves PNGs instead of GUI
import matplotlib.pyplot as plt

try:
    from colorama import init, Fore, Back, Style
    init(autoreset=True)
    COLORAMA = True
except ImportError:
    COLORAMA = False

# ─────────────────────────────────────────────────────────────────────────────
# Helpers for coloured terminal output
# ─────────────────────────────────────────────────────────────────────────────

def c(text: str, color: str = "", bold: bool = False) -> str:
    """Return coloured text when colorama is available."""
    if not COLORAMA:
        return text
    b = Style.BRIGHT if bold else ""
    return f"{b}{color}{text}{Style.RESET_ALL}"


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class SignalState(Enum):
    GREEN  = "GREEN"
    YELLOW = "YELLOW"
    RED    = "RED"


class VehicleType(Enum):
    CAR       = "Car"
    TRUCK     = "Truck"
    BIKE      = "Bike"
    AMBULANCE = "Ambulance"
    FIRE_TRUCK= "Fire Truck"
    POLICE    = "Police"

EMERGENCY_TYPES = {VehicleType.AMBULANCE, VehicleType.FIRE_TRUCK, VehicleType.POLICE}


# ─────────────────────────────────────────────────────────────────────────────
# Dataclass: Vehicle
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Vehicle:
    """Represents a single vehicle in the simulation."""
    vehicle_id   : int
    vehicle_type : VehicleType
    arrival_cycle: int

    def is_emergency(self) -> bool:
        return self.vehicle_type in EMERGENCY_TYPES

    def __str__(self) -> str:
        return f"[{self.vehicle_id}:{self.vehicle_type.value}]"


# ─────────────────────────────────────────────────────────────────────────────
# Class: Lane
# ─────────────────────────────────────────────────────────────────────────────

class Lane:
    """Models one approach of the four-way intersection."""

    def __init__(self, name: str):
        self.name              : str             = name
        self.vehicles          : deque[Vehicle]  = deque()
        self.waiting_cycles    : int             = 0   # cycles since last green
        self.vehicles_served   : int             = 0
        self.emergency_present : bool            = False
        self._vehicle_counter  : int             = 0

    # ── properties ────────────────────────────────────────────────────────────

    @property
    def queue_length(self) -> int:
        return len(self.vehicles)

    @property
    def is_congested(self) -> bool:
        return self.queue_length > 40

    # ── methods ───────────────────────────────────────────────────────────────

    def add_vehicles(self, count: int, cycle: int, mode: str) -> None:
        """Generate and enqueue new vehicles for this cycle."""
        for _ in range(count):
            self._vehicle_counter += 1
            vtype = self._random_vehicle_type(mode)
            v = Vehicle(
                vehicle_id   = self._vehicle_counter,
                vehicle_type = vtype,
                arrival_cycle= cycle,
            )
            self.vehicles.append(v)

        # update emergency flag
        self.emergency_present = any(v.is_emergency() for v in self.vehicles)

    def serve_vehicles(self, green_time: int) -> int:
        """
        Dequeue vehicles proportional to green time.
        Approx: 1 vehicle per 2 seconds of green.
        Returns number served this cycle.
        """
        capacity  = max(1, green_time // 2)
        served    = 0
        for _ in range(capacity):
            if self.vehicles:
                self.vehicles.popleft()
                served += 1
        self.vehicles_served   += served
        self.waiting_cycles     = 0         # reset starvation counter
        self.emergency_present  = any(v.is_emergency() for v in self.vehicles)
        return served

    def update_waiting(self) -> None:
        """Called each cycle this lane does NOT receive green."""
        self.waiting_cycles += 1

    # ── internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _random_vehicle_type(mode: str) -> VehicleType:
        """Return a vehicle type according to simulation mode."""
        if mode == "emergency":
            # 20 % chance of emergency vehicle in emergency mode
            roll = random.random()
            if roll < 0.07:
                return VehicleType.AMBULANCE
            elif roll < 0.13:
                return VehicleType.FIRE_TRUCK
            elif roll < 0.20:
                return VehicleType.POLICE
        normal_pool = [
            VehicleType.CAR,   VehicleType.CAR,   VehicleType.CAR,
            VehicleType.TRUCK, VehicleType.BIKE,
        ]
        return random.choice(normal_pool)


# ─────────────────────────────────────────────────────────────────────────────
# Class: TrafficSignal
# ─────────────────────────────────────────────────────────────────────────────

class TrafficSignal:
    """Manages the physical signal state for the intersection."""

    YELLOW_TIME = 3   # seconds (simulated)

    def __init__(self, initial_lane: Lane):
        self.current_lane  : Lane        = initial_lane
        self.state         : SignalState = SignalState.GREEN
        self.green_time    : int         = 10
        self.yellow_time   : int         = self.YELLOW_TIME

    def switch_lane(self, new_lane: Lane, green_time: int) -> None:
        """Transition to yellow, then switch to new lane with green."""
        self.state         = SignalState.YELLOW   # brief yellow phase
        time.sleep(0.05)                          # simulate 3 s → scaled to 0.05
        self.current_lane  = new_lane
        self.green_time    = green_time
        self.state         = SignalState.GREEN

    def calculate_green_time(self, queue: int) -> int:
        """Rule 4: Dynamic green duration based on queue length."""
        if   queue <= 5:  return 10
        elif queue <= 15: return 20
        elif queue <= 30: return 30
        elif queue <= 50: return 40
        else:             return 50


# ─────────────────────────────────────────────────────────────────────────────
# Class: RuleEngine
# ─────────────────────────────────────────────────────────────────────────────

class RuleEngine:
    """Applies all seven heuristic rules to select the next green lane."""

    STARVATION_THRESHOLD = 4   # cycles

    def __init__(self):
        self.last_green_lane      : Optional[str] = None
        self.starvation_events    : int           = 0
        self.emergency_responses  : int           = 0
        self.congestion_events    : int           = 0

    # ── public interface ──────────────────────────────────────────────────────

    def select_lane(self, lanes: List[Lane], current_lane: Lane) -> Lane:
        """
        Evaluate all rules and return the lane that should receive GREEN next.
        Priority order:
          1. Emergency override
          2. Starvation prevention
          3. Congestion control
          4. Highest queue (with fairness)
        """
        # Rule 3 – Emergency override
        em_lane = self.emergency_override(lanes)
        if em_lane:
            self.emergency_responses += 1
            return em_lane

        # Rule 2 – Starvation prevention
        starved = self.starvation_prevention(lanes)
        if starved:
            self.starvation_events += 1
            return starved

        # Rule 5 – Congestion priority
        congested = self.congestion_priority(lanes)
        if congested:
            self.congestion_events += 1
            return congested

        # Rule 1 + Rule 6 – Highest queue with fairness
        return self.fairness_check(lanes, current_lane)

    def emergency_override(self, lanes: List[Lane]) -> Optional[Lane]:
        """Rule 3: Return lane with emergency vehicle, else None."""
        emergency_lanes = [l for l in lanes if l.emergency_present]
        if emergency_lanes:
            return max(emergency_lanes, key=lambda l: l.queue_length)
        return None

    def starvation_prevention(self, lanes: List[Lane]) -> Optional[Lane]:
        """Rule 2: Return most-starved lane if any exceed threshold."""
        starved = [l for l in lanes if l.waiting_cycles >= self.STARVATION_THRESHOLD]
        if starved:
            return max(starved, key=lambda l: l.waiting_cycles)
        return None

    def congestion_priority(self, lanes: List[Lane]) -> Optional[Lane]:
        """Rule 5: Return most congested lane if any are congested."""
        congested = [l for l in lanes if l.is_congested]
        if congested:
            return max(congested, key=lambda l: l.queue_length)
        return None

    def fairness_check(self, lanes: List[Lane], current_lane: Lane) -> Lane:
        """
        Rule 1 + Rule 6: Highest queue wins, but prevent back-to-back green
        for same lane unless its queue is > 2× all others.
        """
        sorted_lanes = sorted(lanes, key=lambda l: l.queue_length, reverse=True)
        best         = sorted_lanes[0]

        # Allow repeat only if queue > 2× everyone else (Rule 6)
        if best.name == self.last_green_lane:
            others_max = max((l.queue_length for l in sorted_lanes[1:]), default=0)
            if best.queue_length <= 2 * others_max:
                best = sorted_lanes[1] if len(sorted_lanes) > 1 else best

        return best


# ─────────────────────────────────────────────────────────────────────────────
# Class: StatisticsManager
# ─────────────────────────────────────────────────────────────────────────────

class StatisticsManager:
    """Accumulates and analyses simulation statistics."""

    def __init__(self):
        self.wait_times     : List[int]  = []   # per-cycle avg waiting cycles
        self.throughput     : List[int]  = []   # vehicles served per cycle
        self.queue_history  : dict       = {}   # {lane_name: [queue_len per cycle]}
        self.served_history : dict       = {}   # {lane_name: [cumulative served]}
        self.total_generated: int        = 0
        self.max_wait_seen  : int        = 0

    def record_cycle(self, lanes: List[Lane], served_this_cycle: int) -> None:
        avg_wait = self.calculate_average_wait(lanes)
        self.wait_times.append(avg_wait)
        self.throughput.append(served_this_cycle)
        self.max_wait_seen = max(self.max_wait_seen,
                                 max(l.waiting_cycles for l in lanes))
        for l in lanes:
            self.queue_history.setdefault(l.name, []).append(l.queue_length)
            self.served_history.setdefault(l.name, []).append(l.vehicles_served)

    def calculate_average_wait(self, lanes: List[Lane]) -> float:
        waits = [l.waiting_cycles for l in lanes]
        return statistics.mean(waits) if waits else 0.0

    def calculate_throughput(self) -> float:
        return statistics.mean(self.throughput) if self.throughput else 0.0

    def calculate_efficiency(self, lanes: List[Lane]) -> float:
        """Efficiency = served / generated × 100."""
        served = sum(l.vehicles_served for l in lanes)
        if self.total_generated == 0:
            return 0.0
        return round(served / self.total_generated * 100, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Class: TrafficSimulator (orchestrator)
# ─────────────────────────────────────────────────────────────────────────────

class TrafficSimulator:
    """Top-level orchestrator for the entire simulation."""

    TOTAL_CYCLES = 50
    LOG_FILE     = "traffic_log.csv"

    def __init__(self, mode: str):
        self.mode    = mode
        self.cycle   = 0

        # Create the four lanes
        self.lanes : List[Lane] = [
            Lane("North"), Lane("South"), Lane("East"), Lane("West")
        ]

        # Signal starts on North
        self.signal = TrafficSignal(self.lanes[0])

        # Sub-systems
        self.rule_engine = RuleEngine()
        self.stats       = StatisticsManager()

        # History lists for graphing
        self._cycle_nums: List[int] = []

        # Initialise CSV log
        self._init_csv()

    # ── main entry point ──────────────────────────────────────────────────────

    def run(self) -> None:
        """Execute the full simulation."""
        self._print_header()
        for cycle in range(1, self.TOTAL_CYCLES + 1):
            self.cycle = cycle
            self._run_cycle()
            time.sleep(0.08)   # small delay for realism

        self._print_final_stats()
        self.generate_graphs()
        print(c("\n  Graphs saved as PNG files in current directory.", Fore.CYAN))

    # ── per-cycle logic ───────────────────────────────────────────────────────

    def _run_cycle(self) -> None:
        """One full simulation cycle."""
        # 1. Generate new traffic
        total_new = self._generate_traffic()
        self.stats.total_generated += total_new

        # 2. Rule engine selects next green lane
        chosen = self.rule_engine.select_lane(self.lanes, self.signal.current_lane)

        # 3. Switch signal
        green_time = self.signal.calculate_green_time(chosen.queue_length)
        self.signal.switch_lane(chosen, green_time)
        self.rule_engine.last_green_lane = chosen.name

        # 4. Serve vehicles on green lane
        served = chosen.serve_vehicles(green_time)

        # 5. Update waiting counters for non-green lanes
        for l in self.lanes:
            if l.name != chosen.name:
                l.update_waiting()

        # 6. Record stats
        self.stats.record_cycle(self.lanes, served)
        self._cycle_nums.append(self.cycle)

        # 7. Log to CSV
        self._log_csv(chosen, green_time)

        # 8. Display dashboard
        self.display_dashboard(chosen, green_time, served)

    def _generate_traffic(self) -> int:
        """Generate random vehicles per lane based on mode."""
        total = 0
        for lane in self.lanes:
            count = self._vehicle_count()
            lane.add_vehicles(count, self.cycle, self.mode)
            total += count
        return total

    def _vehicle_count(self) -> int:
        """Return random vehicle count for this mode."""
        if self.mode == "normal":
            return random.randint(0, 10)
        elif self.mode == "peak":
            return random.randint(10, 30)
        elif self.mode == "emergency":
            return random.randint(5, 20)
        elif self.mode == "night":
            return random.randint(0, 5)
        return random.randint(0, 10)

    # ── dashboard ─────────────────────────────────────────────────────────────

    def display_dashboard(self, green_lane: Lane, green_time: int, served: int) -> None:
        """Print a colourful dashboard to the terminal."""
        line  = "=" * 56
        eff   = self.stats.calculate_efficiency(self.lanes)
        avg_w = self.stats.calculate_average_wait(self.lanes)
        em    = any(l.emergency_present for l in self.lanes)

        print(c(f"\n{line}", Fore.CYAN, bold=True))
        print(c("   SMART TRAFFIC SIGNAL OPTIMIZATION SYSTEM", Fore.YELLOW, bold=True))
        print(c(f"{line}", Fore.CYAN, bold=True))

        print(c(f"\n  Cycle : {self.cycle} / {self.TOTAL_CYCLES}", Fore.WHITE, bold=True))
        print(c(f"  Mode  : {self.mode.upper()}\n", Fore.MAGENTA))

        # Queue lengths
        for l in self.lanes:
            bar   = "█" * min(l.queue_length, 40)
            cong  = c(" [CONGESTED]", Fore.RED, bold=True) if l.is_congested else ""
            em_s  = c(" 🚨", Fore.RED) if l.emergency_present else ""
            q_col = Fore.RED if l.is_congested else Fore.GREEN
            print(f"  {l.name:<6} : {c(str(l.queue_length).rjust(3), q_col)} vehicles  "
                  f"{c(bar[:30], q_col)}{cong}{em_s}")

        print()
        sig_col = Fore.GREEN if self.signal.state == SignalState.GREEN else Fore.YELLOW
        print(c(f"  Current GREEN  : {green_lane.name}", sig_col, bold=True))
        print(c(f"  Green Time     : {green_time} sec", Fore.GREEN))
        print(c(f"  Vehicles Served This Cycle : {served}", Fore.WHITE))

        # Congestion alert
        cong_lanes = [l.name for l in self.lanes if l.is_congested]
        if cong_lanes:
            print(c(f"\n  ⚠  Congested Lane(s) : {', '.join(cong_lanes)}", Fore.RED, bold=True))

        # Emergency alert
        print(c(f"\n  Emergency Vehicle Present : {'YES 🚨' if em else 'No'}", 
                Fore.RED if em else Fore.WHITE))

        # Vehicles served totals
        print(c("\n  Vehicles Served (Cumulative):", Fore.CYAN))
        for l in self.lanes:
            print(f"    {l.name:<6} : {c(str(l.vehicles_served), Fore.GREEN)}")

        # Stats
        print(c(f"\n  Average Wait Time  : {avg_w:.1f} cycles", Fore.WHITE))
        print(c(f"  System Efficiency  : {eff}%", 
                Fore.GREEN if eff >= 70 else Fore.YELLOW))

        # Rule engine info
        print(c(f"\n  Starvation Events Prevented : {self.rule_engine.starvation_events}", Fore.WHITE))
        print(c(f"  Emergency Responses         : {self.rule_engine.emergency_responses}", Fore.WHITE))
        print(c(f"  Congestion Overrides        : {self.rule_engine.congestion_events}", Fore.WHITE))

        print(c(f"{line}\n", Fore.CYAN, bold=True))

    # ── final statistics ──────────────────────────────────────────────────────

    def _print_final_stats(self) -> None:
        """Print summary statistics at end of simulation."""
        total_served = sum(l.vehicles_served for l in self.lanes)
        eff          = self.stats.calculate_efficiency(self.lanes)
        avg_w        = statistics.mean(self.stats.wait_times) if self.stats.wait_times else 0
        avg_tp       = self.stats.calculate_throughput()

        print(c("\n" + "=" * 56, Fore.YELLOW, bold=True))
        print(c("         FINAL SIMULATION STATISTICS", Fore.YELLOW, bold=True))
        print(c("=" * 56, Fore.YELLOW, bold=True))
        rows = [
            ("Total Cycles Run",             self.TOTAL_CYCLES),
            ("Total Vehicles Generated",     self.stats.total_generated),
            ("Total Vehicles Served",        total_served),
            ("Average Waiting Time (cycles)",f"{avg_w:.2f}"),
            ("Maximum Waiting Cycles Seen",  self.stats.max_wait_seen),
            ("Average Throughput / Cycle",   f"{avg_tp:.1f}"),
            ("Starvation Events Prevented",  self.rule_engine.starvation_events),
            ("Emergency Responses",          self.rule_engine.emergency_responses),
            ("Congestion Events Handled",    self.rule_engine.congestion_events),
            ("System Efficiency",            f"{eff}%"),
        ]
        for label, value in rows:
            lc = Fore.CYAN
            vc = Fore.WHITE
            if label == "System Efficiency":
                vc = Fore.GREEN if eff >= 70 else Fore.YELLOW
            print(f"  {c(label+':', lc):<42} {c(str(value), vc, bold=True)}")

        print(c("=" * 56 + "\n", Fore.YELLOW, bold=True))

    # ── CSV logging ───────────────────────────────────────────────────────────

    def _init_csv(self) -> None:
        """Create / overwrite the log file with headers."""
        with open(self.LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "cycle", "green_lane", "queue_north", "queue_south",
                "queue_east", "queue_west", "waiting_cycles_green",
                "vehicles_served_this_cycle", "signal_status",
                "emergency_present", "congestion_present",
            ])

    def _log_csv(self, green_lane: Lane, green_time: int) -> None:
        """Append one row per cycle."""
        queues = {l.name: l.queue_length for l in self.lanes}
        em     = any(l.emergency_present for l in self.lanes)
        cong   = any(l.is_congested for l in self.lanes)
        served_this = self.stats.throughput[-1] if self.stats.throughput else 0

        with open(self.LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                self.cycle,
                green_lane.name,
                queues.get("North", 0),
                queues.get("South", 0),
                queues.get("East",  0),
                queues.get("West",  0),
                green_lane.waiting_cycles,
                served_this,
                SignalState.GREEN.value,
                em,
                cong,
            ])

    # ── graphs ────────────────────────────────────────────────────────────────

    def generate_graphs(self) -> None:
        """Generate and save four matplotlib graphs."""
        cycles = self._cycle_nums
        colors = {"North": "#2196F3", "South": "#4CAF50",
                  "East":  "#FF9800",  "West":  "#E91E63"}

        # ── 1. Queue Length Over Time ──────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 4))
        for lname, history in self.stats.queue_history.items():
            ax.plot(cycles, history, label=lname, color=colors[lname], linewidth=2)
        ax.set_title("Queue Length Over Time", fontsize=14, fontweight="bold")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Queue Length (vehicles)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("graph_queue_length.png", dpi=120)
        plt.close()

        # ── 2. Vehicles Served Per Lane ────────────────────────────────────
        fig, ax = plt.subplots(figsize=(8, 4))
        lane_names = [l.name for l in self.lanes]
        served     = [l.vehicles_served for l in self.lanes]
        bar_colors = [colors[n] for n in lane_names]
        bars = ax.bar(lane_names, served, color=bar_colors, edgecolor="white", linewidth=1.5)
        for bar, val in zip(bars, served):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                    str(val), ha="center", va="bottom", fontweight="bold")
        ax.set_title("Total Vehicles Served Per Lane", fontsize=14, fontweight="bold")
        ax.set_xlabel("Lane")
        ax.set_ylabel("Vehicles Served")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("graph_vehicles_served.png", dpi=120)
        plt.close()

        # ── 3. Waiting Time Trend ──────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(cycles, self.stats.wait_times, color="#9C27B0", linewidth=2,
                label="Avg Wait (cycles)")
        ax.fill_between(cycles, self.stats.wait_times, alpha=0.15, color="#9C27B0")
        ax.set_title("Average Waiting Time Trend", fontsize=14, fontweight="bold")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Avg Waiting Cycles")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("graph_wait_time.png", dpi=120)
        plt.close()

        # ── 4. Throughput Trend ────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(cycles, self.stats.throughput, color="#00BCD4", alpha=0.8, label="Throughput")
        # rolling average
        window = 5
        if len(self.stats.throughput) >= window:
            rolling = [
                statistics.mean(self.stats.throughput[max(0, i - window):i + 1])
                for i in range(len(self.stats.throughput))
            ]
            ax.plot(cycles, rolling, color="#FF5722", linewidth=2, label=f"{window}-cycle avg")
        ax.set_title("Throughput Trend (Vehicles Served per Cycle)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Vehicles Served")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("graph_throughput.png", dpi=120)
        plt.close()

        print(c("\n  Saved graphs:", Fore.CYAN))
        for gname in ["graph_queue_length.png", "graph_vehicles_served.png",
                      "graph_wait_time.png",    "graph_throughput.png"]:
            print(c(f"    ✔ {gname}", Fore.GREEN))

    # ── header ────────────────────────────────────────────────────────────────

    @staticmethod
    def _print_header() -> None:
        banner = r"""
  ╔══════════════════════════════════════════════════════╗
  ║   SMART TRAFFIC SIGNAL OPTIMIZATION SYSTEM          ║
  ║   Four-Way Intersection | Rule-Based Logic          ║
  ╚══════════════════════════════════════════════════════╝
        """
        print(c(banner, Fore.CYAN, bold=True))


# ─────────────────────────────────────────────────────────────────────────────
# Menu / Entry Point
# ─────────────────────────────────────────────────────────────────────────────

def print_menu() -> None:
    """Display the simulation mode menu."""
    print(c("\n" + "─" * 40, Fore.YELLOW))
    print(c("  SELECT SIMULATION MODE", Fore.YELLOW, bold=True))
    print(c("─" * 40, Fore.YELLOW))
    options = [
        ("1", "Normal Traffic",   "random(0–10 vehicles/lane/cycle)"),
        ("2", "Peak Hour Traffic","random(10–30 vehicles/lane/cycle)"),
        ("3", "Emergency Scenario","random(5–20) + frequent emergency vehicles"),
        ("4", "Night Traffic",    "random(0–5 vehicles/lane/cycle)"),
    ]
    for num, title, desc in options:
        print(f"  {c(num+'.', Fore.CYAN, bold=True)} {c(title, Fore.WHITE, bold=True)}"
              f"  —  {c(desc, Fore.WHITE)}")
    print(c("─" * 40 + "\n", Fore.YELLOW))


def get_mode() -> str:
    """Prompt the user to select a mode; validate input."""
    mode_map = {
        "1": "normal",
        "2": "peak",
        "3": "emergency",
        "4": "night",
    }
    while True:
        choice = input(c("  Enter choice (1-4): ", Fore.CYAN)).strip()
        if choice in mode_map:
            return mode_map[choice]
        print(c("  ⚠  Invalid choice. Please enter 1, 2, 3, or 4.", Fore.RED))


def main() -> None:
    """Main entry point."""
    print_menu()
    mode = get_mode()
    print(c(f"\n  Starting simulation in [{mode.upper()}] mode for "
            f"{TrafficSimulator.TOTAL_CYCLES} cycles …\n", Fore.GREEN, bold=True))
    time.sleep(1)

    simulator = TrafficSimulator(mode)
    simulator.run()


if __name__ == "__main__":
    main()
