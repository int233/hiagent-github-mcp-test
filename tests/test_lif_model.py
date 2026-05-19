from src.main import simulate_lif


def test_low_current_produces_no_spikes():
    result = simulate_lif(input_current=0.8, total_time=200.0)
    assert result["spike_count"] == 0
    assert result["mean_firing_rate_hz"] == 0


def test_higher_current_increases_spike_count():
    low = simulate_lif(input_current=1.2, total_time=200.0)
    high = simulate_lif(input_current=2.0, total_time=200.0)
    assert high["spike_count"] > low["spike_count"]


def test_invalid_tau_m_raises_error():
    try:
        simulate_lif(tau_m=0)
    except ValueError as exc:
        assert "tau_m" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid tau_m")
