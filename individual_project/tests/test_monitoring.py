from src.monitoring import population_stability_index, retraining_decision


def test_psi_is_zero_for_identical_distributions():
    props = [1 / 6] * 6
    assert population_stability_index(props, props) < 1e-12


def test_psi_is_large_for_shifted_distributions():
    reference = [0.5, 0.4, 0.1, 0.0, 0.0, 0.0]
    actual = [0.0, 0.0, 0.0, 0.1, 0.4, 0.5]
    assert population_stability_index(reference, actual) > 0.2


def test_retraining_after_three_consecutive_alerts():
    history = [{"drift": True}, {"drift": True}, {"drift": True}]
    policy = retraining_decision(history, accuracy_drop=0.0)
    assert policy["retrain"] is True
    assert policy["consecutive_drift_alerts"] == 3


def test_retraining_after_accuracy_drop():
    policy = retraining_decision([{"drift": False}], accuracy_drop=0.06)
    assert policy["retrain"] is True
    assert any("accuracy drop" in reason for reason in policy["reasons"])


def test_no_retraining_when_healthy():
    policy = retraining_decision([{"drift": False}, {"drift": False}], accuracy_drop=0.01)
    assert policy["retrain"] is False
