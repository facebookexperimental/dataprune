# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""DuckDB adapter determinism: same seed, isolated RNG, no global random pollution, fingerprint stable across days."""

from __future__ import annotations

from dataprune.adapters.duckdb_adapter import DuckDBAdapter


def test_deterministic_seed_same_columns(frozen_clock):
    """Same seed → identical column list and metadata.

    The clock is pinned because each adapter anchors its creation
    dates to the day it initializes: a midnight between the two
    would shift one adapter's dates by a day.
    """
    a1 = DuckDBAdapter(table_name="t", num_columns=100, seed=123)
    a2 = DuckDBAdapter(table_name="t", num_columns=100, seed=123)
    cols1 = a1.get_all_columns("t")
    cols2 = a2.get_all_columns("t")
    assert cols1 == cols2

    meta1 = a1.get_metadata_map()
    meta2 = a2.get_metadata_map()
    assert set(meta1.keys()) == set(meta2.keys())
    for k in meta1:
        assert meta1[k].query_count == meta2[k].query_count
        assert meta1[k].created_date == meta2[k].created_date
        assert meta1[k].data_type == meta2[k].data_type
        assert meta1[k].owner == meta2[k].owner


def test_deterministic_seed_fingerprint():
    """Fingerprint stable across two adapters with same seed."""
    a1 = DuckDBAdapter(table_name="t", num_columns=200, seed=42)
    a2 = DuckDBAdapter(table_name="t", num_columns=200, seed=42)
    assert a1.get_determinism_fingerprint() == a2.get_determinism_fingerprint()

    a3 = DuckDBAdapter(table_name="t", num_columns=200, seed=43)
    assert a1.get_determinism_fingerprint() != a3.get_determinism_fingerprint()


def test_deterministic_seed_isolated_rng():
    """Two adapters with different seeds in same process don't pollute each other."""
    a_seed1_first = DuckDBAdapter(table_name="t1", num_columns=50, seed=1)
    fp1_first = a_seed1_first.get_determinism_fingerprint()

    a_seed2 = DuckDBAdapter(table_name="t2", num_columns=50, seed=2)
    _ = a_seed2.get_determinism_fingerprint()

    a_seed1_second = DuckDBAdapter(table_name="t1", num_columns=50, seed=1)
    fp1_second = a_seed1_second.get_determinism_fingerprint()

    assert fp1_first == fp1_second


def test_deterministic_no_global_random_pollution():
    """DuckDBAdapter must not call global random.seed() — isolated Random only."""
    import random

    random.seed(999)
    state_before = random.getstate()
    _ = random.random()

    _ = DuckDBAdapter(table_name="t", num_columns=20, seed=42)
    val_after = random.random()

    random.setstate(state_before)
    _ = random.random()
    expected_after = random.random()

    assert val_after == expected_after, "DuckDBAdapter polluted global random state"


def test_determinism_fingerprint_stable_across_mocked_today():
    """Fingerprint stable across two mocked 'today' values.

    The fingerprint is stable across days because it hashes age_days,
    not the ISO date string: hashing a wall-clock date string would
    change it every day. created_date is relative to today by design,
    so RecencyGuard behaves realistically.
    """
    from datetime import date as real_date
    from unittest.mock import patch

    # First mocked today
    with patch("dataprune.adapters.duckdb_adapter.date") as mock_date:
        mock_date.fromisoformat = real_date.fromisoformat
        mock_date.today.return_value = real_date(2024, 6, 1)
        # Allow date() construction if needed — delegate to real_date
        mock_date.side_effect = lambda *a, **k: real_date(*a, **k)
        a1 = DuckDBAdapter(table_name="t", num_columns=100, seed=42)
        fp1 = a1.get_determinism_fingerprint()
        meta1 = a1.get_metadata_map()
        # created_date should be relative to mocked today, not BASE_DATE
        for m in meta1.values():
            d = real_date.fromisoformat(m.created_date)
            # Created <= mocked today, age >=0
            assert d <= real_date(2024, 6, 1)
            age = (real_date(2024, 6, 1) - d).days
            assert age >= 0

    # Second mocked today — different wall-clock day
    with patch("dataprune.adapters.duckdb_adapter.date") as mock_date:
        mock_date.fromisoformat = real_date.fromisoformat
        mock_date.today.return_value = real_date(2025, 1, 15)
        mock_date.side_effect = lambda *a, **k: real_date(*a, **k)
        a2 = DuckDBAdapter(table_name="t", num_columns=100, seed=42)
        fp2 = a2.get_determinism_fingerprint()

    # Fingerprint identical despite different mocked today
    assert fp1 == fp2, f"Fingerprint should be stable across mocked today: {fp1} vs {fp2}"

    # Different seeds still give different fingerprints (keep this invariant)
    with patch("dataprune.adapters.duckdb_adapter.date") as mock_date:
        mock_date.fromisoformat = real_date.fromisoformat
        mock_date.today.return_value = real_date(2024, 6, 1)
        mock_date.side_effect = lambda *a, **k: real_date(*a, **k)
        a3 = DuckDBAdapter(table_name="t", num_columns=100, seed=43)
        fp3 = a3.get_determinism_fingerprint()
    assert fp1 != fp3
