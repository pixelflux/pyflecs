"""
End-to-end Multiple Object Tracking (Kalman Filter) integration test
demonstrating zero-copy archetype views, structured arrays, systems,
and vectorized bulk association/pruning operations.
"""
import numpy as np
import flecs


def test_mot_kalman_filter_pipeline():
    rng = np.random.default_rng(123)
    num_tracks = 5000
    dt = 0.1

    F = np.array([
        [1, dt, 0.5 * dt**2, 0, 0, 0],
        [0, 1, dt, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, dt, 0.5 * dt**2],
        [0, 0, 0, 0, 1, dt],
        [0, 0, 0, 0, 0, 1],
    ], dtype=np.float64)[None, :, :]
    Q = (np.eye(6, dtype=np.float64) * 0.1)[None, :, :]
    H = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
    ], dtype=np.float64)[None, :, :]
    R = (np.eye(2, dtype=np.float64) * 2.0)[None, :, :]
    I6 = np.eye(6, dtype=np.float64)[None, :, :]

    world = flecs.World()
    world.dim(num_tracks)

    state_comp = world.component("State", np.float64, (6, 1))
    cov_comp = world.component("Covariance", np.float64, (6, 6))
    meta_dtype = np.dtype([
        ("track_id", np.uint32),
        ("age", np.uint32),
        ("hits", np.uint32),
        ("misses", np.uint32),
    ])
    meta_comp = world.component("TrackMeta", meta_dtype, 1)

    tentative = world.tag("Tentative")
    confirmed = world.tag("Confirmed")

    x0 = rng.normal(size=(num_tracks, 6, 1))
    P0 = np.broadcast_to(np.eye(6, dtype=np.float64), (num_tracks, 6, 6)).copy()
    meta0 = np.zeros((num_tracks, 1), dtype=meta_dtype)
    meta0["track_id"] = np.arange(num_tracks, dtype=np.uint32).reshape(num_tracks, 1)

    # Bulk create all tracks in a single table
    builder = world.bulk_entity_builder(num_tracks)
    builder.add(state_comp, x0)
    builder.add(cov_comp, P0)
    builder.add(meta_comp, meta0)
    builder.add_tag(tentative)
    track_ids = builder.build_ids()

    # Register vectorized Kalman Predict system
    def kf_predict(it: flecs.Iter):
        x = it["State"]
        P = it["Covariance"]
        m = it["TrackMeta"]
        # In-place zero-copy batched prediction
        x[:] = F @ x
        P[:] = F @ P @ F.transpose((0, 2, 1)) + Q
        m["age"] += 1

    world.system_builder(state_comp, cov_comp, meta_comp, name="KFPredict").run(kf_predict)

    # Step 1: Run predict via world.progress()
    world.progress(dt)

    # Verify numerical match against pure-NumPy reference
    x_ref = F @ x0
    P_ref = F @ P0 @ F.transpose((0, 2, 1)) + Q

    q_all = world.query_builder(state_comp, cov_comp, meta_comp).build()
    np.testing.assert_allclose(q_all.to_numpy(state_comp), x_ref)
    np.testing.assert_allclose(q_all.to_numpy(cov_comp), P_ref)
    assert np.all(q_all.to_numpy(meta_comp)["age"] == 1)

    # Step 2: Simulate measurement association on first 1000 tracks
    assoc_ids = track_ids[:1000]
    z = rng.normal(size=(1000, 2, 1))

    x_sub = world.bulk_get(assoc_ids, state_comp)
    P_sub = world.bulk_get(assoc_ids, cov_comp)
    m_sub = world.bulk_get(assoc_ids, meta_comp)

    y = z - H @ x_sub
    S = H @ P_sub @ H.transpose((0, 2, 1)) + R
    K = P_sub @ H.transpose((0, 2, 1)) @ np.linalg.inv(S)
    x_upd = x_sub + K @ y
    P_upd = (I6 - K @ H) @ P_sub
    m_sub["hits"] += 1

    world.bulk_set(assoc_ids, state_comp, x_upd)
    world.bulk_set(assoc_ids, cov_comp, P_upd)
    world.bulk_set(assoc_ids, meta_comp, m_sub)

    # Promote associated tracks from Tentative -> Confirmed
    world.bulk_remove(assoc_ids, tentative)
    world.bulk_add(assoc_ids, confirmed)

    # Prune last 500 unassociated tracks
    stale_ids = track_ids[-500:]
    world.bulk_delete(stale_ids)

    assert world.count(confirmed) == 1000
    assert world.count(tentative) == num_tracks - 1500
    assert q_all.entity_count() == num_tracks - 500

    # Verify confirmed tracks have updated states and hits == 1
    q_conf = world.query_builder(state_comp, meta_comp, confirmed).build()
    assert q_conf.entity_count() == 1000
    assert np.all(q_conf.to_numpy(meta_comp)["hits"] == 1)
    np.testing.assert_allclose(world.bulk_get(assoc_ids, state_comp), x_upd)
