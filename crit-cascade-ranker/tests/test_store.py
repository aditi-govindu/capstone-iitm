from __future__ import annotations

import numpy as np

from crit_ranker.encoders.store import PagedVectorStore


def test_store_round_trip_and_paging(tmp_path):
    dim, page = 8, 4
    store = PagedVectorStore(tmp_path / "s", dim, page_size=page, max_resident_pages=2)
    vecs = np.random.default_rng(0).standard_normal((11, dim)).astype(np.float32)
    keys = [f"k{i}" for i in range(11)]
    present = np.ones(11, dtype=bool)
    present[3] = False
    rows = store.add_many(keys, vecs, present)
    assert rows == list(range(11)) and len(store) == 11
    # duplicate keys are de-duplicated
    assert store.add_many(["k2", "k10"], vecs[[2, 10]]) == [2, 10] and len(store) == 11
    got = store.get_rows([10, 0, 5, 3])
    assert np.allclose(got, vecs[[10, 0, 5, 3]], atol=1e-2)  # float16 storage
    assert store.present_mask([2, 3]).tolist() == [True, False]
    store.flush()
    assert (tmp_path / "s" / "index.json").is_file()
    assert len(list((tmp_path / "s" / "pages").glob("page_*.npy"))) == 3

    # re-open: everything is still addressable and the LRU never exceeds its budget
    store2 = PagedVectorStore(tmp_path / "s", dim, page_size=page, max_resident_pages=1)
    assert len(store2) == 11 and "k7" in store2 and store2.keys["k7"] == 7
    for r in [0, 4, 8, 1, 9, 5]:
        store2.get_rows([r])
        assert len(store2.resident_pages()) <= 1
    assert store2.page_faults >= 4  # pages 0 and 1 alternate through a 1-page budget
    assert np.allclose(store2.get_rows(list(range(11))), vecs, atol=1e-2)
    # appending after re-open continues the partial tail page
    store2.add_many(["new"], np.ones((1, dim), dtype=np.float32))
    store2.flush()
    assert len(store2) == 12 and np.allclose(store2.get_rows([11]), np.ones(dim), atol=1e-2)


def test_store_rejects_incompatible_geometry(tmp_path):
    PagedVectorStore(tmp_path / "s", 4, page_size=4).flush()
    try:
        PagedVectorStore(tmp_path / "s", 5, page_size=4)
    except ValueError:
        return
    raise AssertionError("dim mismatch must be rejected")
