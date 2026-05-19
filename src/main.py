import numpy as np


def simulate_lif(
    input_current=1.6,
    tau_m=20.0,
    resistance=1.0,
    threshold=1.0,
    reset_voltage=0.0,
    dt=1.0,
    total_time=200.0,
):
    """Simulate a simple LIF neuron with constant input current."""
    steps = int(total_time / dt)
    voltage = reset_voltage
    voltages = []
    spike_times = []

    for step in range(steps):
        time_ms = step * dt
        dv = (-(voltage - reset_voltage) + resistance * input_current) / tau_m
        voltage = voltage + dv * dt

        if voltage >= threshold:
            spike_times.append(time_ms)
            voltage = reset_voltage

        voltages.append(voltage)

    return {
        "voltages": np.array(voltages),
        "spike_times": np.array(spike_times),
        "spike_count": len(spike_times),
        "mean_firing_rate_hz": len(spike_times) / (total_time / 1000.0),
    }


def main():
    result = simulate_lif()
    print("LIF simulation finished.")
    print(f"spike_count={result['spike_count']}")
    print(f"mean_firing_rate_hz={result['mean_firing_rate_hz']:.2f}")
    print(f"first_spike_times_ms={result['spike_times'][:5].tolist()}")


if __name__ == "__main__":
    main()

