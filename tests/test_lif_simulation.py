from src.main import simulate_lif


def test_simulate_lif_returns_expected_keys():
    result = simulate_lif(total_time=50.0)

    assert "voltages" in result
    assert "spike_times" in result
    assert "spike_count" in result
    assert "mean_firing_rate_hz" in result


def test_spike_count_increases_with_input_current():
    low_current = simulate_lif(input_current=1.1, total_time=100.0)
    high_current = simulate_lif(input_current=2.0, total_time=100.0)

    assert high_current["spike_count"] >= low_current["spike_count"]
