import pytest

from driver_monitor import NO_DRIVER, DriverMonitor


def feed(monitor, label, frames, conf=0.9):
    return [monitor.update([(label, conf)]) for _ in range(frames)]


def test_picks_most_confident_detection():
    m = DriverMonitor()
    assert m.frame_label([("SafeDriving", 0.4), ("Smartphone", 0.8)]) == "Smartphone"


def test_low_confidence_counts_as_no_driver():
    m = DriverMonitor(conf_threshold=0.5)
    assert m.frame_label([("Drowsy", 0.3)]) == NO_DRIVER
    assert m.frame_label([]) == NO_DRIVER


def test_single_bad_frame_does_not_change_state():
    m = DriverMonitor(fps=10, window=5)
    feed(m, "SafeDriving", 10)
    update = m.update([("Smartphone", 0.9)])
    assert update.frame_label == "Smartphone"
    assert update.state == "SafeDriving"


def test_alert_fires_once_after_time_limit():
    m = DriverMonitor(fps=10, window=5, alert_seconds=1.0)
    updates = feed(m, "Drowsy", 30)
    alerts = [u for u in updates if u.alert]
    assert len(alerts) == 1
    assert alerts[0].alert == "Drowsy"
    assert alerts[0].seconds_in_state >= 1.0


def test_no_alert_for_short_risky_burst():
    m = DriverMonitor(fps=10, window=5, alert_seconds=1.0)
    feed(m, "SafeDriving", 10)
    updates = feed(m, "Smartphone", 7) + feed(m, "SafeDriving", 10)
    assert not any(u.alert for u in updates)


def test_safe_driving_never_alerts():
    m = DriverMonitor(fps=10, window=5, alert_seconds=0.5)
    assert not any(u.alert for u in feed(m, "SafeDriving", 50))


def test_alert_can_fire_again_after_state_changes():
    m = DriverMonitor(fps=10, window=3, alert_seconds=0.5)
    first = feed(m, "Smartphone", 10)
    feed(m, "SafeDriving", 10)
    second = feed(m, "Smartphone", 10)
    assert sum(bool(u.alert) for u in first + second) == 2


def test_invalid_settings_raise():
    with pytest.raises(ValueError):
        DriverMonitor(fps=0)
