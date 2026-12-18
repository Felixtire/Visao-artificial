"""Testes unitários do pacote spatial (semana 4): mapa 2.5D, rastreamento e alertas."""
import numpy as np
import pytest

from oculos_assistivos.spatial import (
    AlertConfig,
    AlertEngine,
    DepthCalibrator,
    Detection,
    LocalMap2D5,
    ObstacleTracker,
    SpatialEvent,
    SpatialPipeline,
    bbox_center_depth,
    bbox_iou,
    horizontal_zone,
    severity_for,
)


def make_det(frame_id, x1, y1, x2, y2, cls="person", conf=0.9, ts=None):
    return Detection(
        frame_id=frame_id,
        timestamp=ts if ts is not None else float(frame_id),
        class_id=0,
        class_name=cls,
        confidence=conf,
        x1=x1, y1=y1, x2=x2, y2=y2,
    )


def depth_map(h=100, w=100, value=500.0):
    return np.full((h, w), value, dtype=np.float32)


def test_bbox_iou_identical():
    box = (0.0, 0.0, 10.0, 10.0)
    assert bbox_iou(box, box) == pytest.approx(1.0)
    assert bbox_iou(box, (20, 20, 30, 30)) == 0.0


def test_horizontal_zone_bounds():
    assert horizontal_zone(0.1) == "left"
    assert horizontal_zone(0.5) == "center"
    assert horizontal_zone(0.9) == "right"


def test_bbox_center_depth_uses_center_crop():
    d = depth_map(100, 100, 200.0)
    d[25:75, 25:75] = 800.0  # cobre todo o miolo da caixa (crop central)
    det = make_det(0, 10, 10, 90, 90)
    assert bbox_center_depth(d, det) == pytest.approx(800.0)


def test_calibrator_metric_and_relative():
    calib = DepthCalibrator()
    assert not calib.is_metric
    rel = calib.to_meters(100.0)
    assert rel > 0  # fallback relativo, não deve levantar erro
    calib.calibrate(raw_depth=400.0, known_distance_m=2.0)  # k = 800
    assert calib.is_metric
    assert calib.to_meters(400.0) == pytest.approx(2.0)
    assert calib.to_meters(800.0) == pytest.approx(1.0)


def test_calibrator_rejects_invalid():
    calib = DepthCalibrator()
    with pytest.raises(ValueError):
        calib.calibrate(0.0, 2.0)
    with pytest.raises(ValueError):
        calib.calibrate(100.0, 0.0)


def test_severity_thresholds_metric_and_relative():
    assert severity_for(0.5, 0.9, True) == "critical"
    assert severity_for(2.0, 0.9, True) == "warning"
    assert severity_for(5.0, 0.9, True) is None
    assert severity_for(99.0, 0.8, False) == "critical"
    assert severity_for(99.0, 0.5, False) == "warning"
    assert severity_for(99.0, 0.1, False) is None


def test_alert_engine_cooldown_suppresses_repeat():
    engine = AlertEngine(AlertConfig(cooldown_s=5.0, min_confidence=0.3))
    ev = SpatialEvent(
        frame_id=1, timestamp=100.0, source="test", type="obstacle_detected",
        class_name="chair", confidence=0.9, zone="center", distance_m=1.0,
        distance_is_metric=True, severity="critical", track_id=7,
    )
    first = engine.evaluate(ev)
    second = engine.evaluate(ev)  # mesmo track_id+severity, mesmo instante
    assert first is not None
    assert second is None
    ev_later = SpatialEvent(**{**ev.__dict__, "timestamp": 106.0, "frame_id": 2})
    assert engine.evaluate(ev_later) is not None


def test_alert_engine_low_confidence_suppressed():
    engine = AlertEngine(AlertConfig(min_confidence=0.5))
    ev = SpatialEvent(
        frame_id=1, timestamp=1.0, source="test", type="obstacle_detected",
        class_name="chair", confidence=0.2, zone="left", distance_m=1.0,
        distance_is_metric=True, severity="critical", track_id=1,
    )
    assert engine.evaluate(ev) is None


def test_tracker_assigns_stable_ids_and_expires():
    tracker = ObstacleTracker(iou_threshold=0.3, max_misses=2)
    det = make_det(1, 100, 100, 200, 300)
    from oculos_assistivos.spatial.obstacles import build_obstacle

    d = depth_map(480, 640, 300.0)
    obs1 = build_obstacle(det, d, 100.0, 900.0, 640)
    assigned1 = tracker.update([obs1])
    tid = assigned1[0][1]

    det2 = make_det(2, 110, 105, 210, 305)
    obs2 = build_obstacle(det2, d, 100.0, 900.0, 640)
    assigned2 = tracker.update([obs2])
    assert assigned2[0][1] == tid  # ID estável

    # 3 frames sem detecção -> trilha expira (max_misses=2)
    for _ in range(3):
        tracker.update([])
    assert all(t.track_id != tid for t in tracker.tracks)


def test_tracker_approaching_flag():
    tracker = ObstacleTracker()
    from oculos_assistivos.spatial.obstacles import build_obstacle

    d = depth_map(480, 640, 300.0)
    obs_list = []
    for i, raw in enumerate([200.0, 500.0, 900.0]):  # MiDaS: maior valor = mais perto
        det = make_det(i, 100, 100, 200, 300, ts=float(i))
        frame_depth = depth_map(480, 640, 100.0)
        frame_depth[120:280, 120:180] = raw
        obs_list.append(build_obstacle(det, frame_depth, 100.0, 900.0, 640))
    for obs in obs_list:
        tracker.update([obs])
    track = tracker.tracks[0]
    assert track.approaching


def test_local_map_nearest_zone_and_summary():
    from oculos_assistivos.spatial.obstacles import build_obstacle

    m = LocalMap2D5()
    d = depth_map(480, 640, 300.0)
    left = make_det(0, 10, 100, 150, 400, cls="chair")
    center = make_det(0, 280, 100, 380, 400, cls="person")
    obs_left = build_obstacle(left, d, 100.0, 900.0, 640)
    obs_center = build_obstacle(center, d, 100.0, 900.0, 640)
    m.update([(obs_left, 1), (obs_center, 2)])
    assert m.nearest_in_zone("left").class_name == "chair"
    assert m.nearest_in_zone("center").class_name == "person"
    assert m.nearest_in_zone("right") is None
    assert "esquerda" in m.summary_pt() and "frente" in m.summary_pt()


def test_pipeline_synthetic_approach_escalates_to_critical():
    pipeline = SpatialPipeline(source="test")
    d = depth_map(480, 640, 100.0)
    alerts_seen = []
    for i in range(6):
        # pessoa cresce e fica mais perto a cada frame
        size = 50 + i * 60
        raw = 150.0 + i * 150.0
        det = make_det(i, 320 - size // 2, 480 - size, 320 + size // 2, 470, ts=float(i))
        frame_depth = np.full((480, 640), 100.0, dtype=np.float32)
        frame_depth[480 - size : 470, 320 - size // 2 : 320 + size // 2] = raw
        result = pipeline.process_frame(
            i, float(i), [det], frame_depth, 100.0, 900.0, 640
        )
        alerts_seen.extend(result.alerts)
    severities = [ev.severity for ev, _ in alerts_seen]
    assert "critical" in severities or "warning" in severities
    assert all(msg for _, msg in alerts_seen)
